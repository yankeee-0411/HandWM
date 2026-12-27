import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from einops import rearrange, reduce, repeat
from PIL import Image
from tqdm import tqdm

from .wan_video_dit import WanModel, sinusoidal_embedding_1d
from .wan_video_vae import WanVideoVAE
from .flow_match import FlowMatchScheduler
from .lora import GeneralLoRALoader
from .utils import load_state_dict, init_weights_on_device

from .wan_video_dit_twin import TWinWanModel

WAN_DIT_FILENAME = "diffusion_pytorch_model.safetensors"
WAN_VAE_FILENAME = "Wan2.1_VAE.pth"
WAN_MODEL_URL = "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B"


class RealVDeblurPipeline(torch.nn.Module):

    def __init__(
        self,
        wan_model_dir,
        device="cuda",
        torch_dtype=torch.bfloat16,
        enable_twm=False,
        temporal_window_size=21,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)

        wan_model_dir = Path(wan_model_dir).expanduser()
        dit_path = wan_model_dir / WAN_DIT_FILENAME
        vae_path = wan_model_dir / WAN_VAE_FILENAME
        missing_files = [str(path) for path in (dit_path, vae_path) if not path.is_file()]
        if missing_files:
            missing_list = "\n  - ".join(missing_files)
            raise FileNotFoundError(
                "Missing Wan2.1 base-model files:\n"
                f"  - {missing_list}\n"
                f"Download them from {WAN_MODEL_URL} and set --wan_model_dir."
            )

        dit_state_dict = load_state_dict(str(dit_path))
        vae_state_dict = load_state_dict(str(vae_path))
        dit_state_dict, extra_kwargs = WanModel.state_dict_converter().from_civitai(dit_state_dict)

        with init_weights_on_device():
            if enable_twm:
                extra_kwargs["window_config"] = {
                    "temporal_window_size": temporal_window_size,
                    "chunk_threshold_frames": 180,
                    "chunk_frames": 4,
                    }
                self.dit = TWinWanModel(**extra_kwargs)
            else:
                self.dit = WanModel(**extra_kwargs)
        self.dit.load_state_dict(dit_state_dict, assign=True)
        self.dit = self.dit.to(dtype=torch_dtype, device=self.device)

        vae_state_dict = WanVideoVAE().state_dict_converter().from_civitai(vae_state_dict)
        with init_weights_on_device():
            self.vae = WanVideoVAE()
        self.vae.load_state_dict(vae_state_dict, assign=True)
        self.vae = self.vae.to(dtype=torch_dtype, device=self.device)
        self.blurry_patch_embedding = torch.nn.Conv3d(16, 1536, kernel_size=[1,2,2], stride=[1,2,2]).to(dtype=torch_dtype, device=self.device)
        self.register_buffer("prompt_emb", None, persistent=False)
        self.model_fn = model_fn_wan_video


    def load_checkpoint(self, checkpoint, alpha=1):
        checkpoint = Path(checkpoint).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"RealVDeblur checkpoint not found: {checkpoint}")

        all_state_dict = load_state_dict(
            str(checkpoint), torch_dtype=self.torch_dtype, device=self.device
        )
        loader = GeneralLoRALoader(torch_dtype=self.torch_dtype, device=self.device)
        loader.load(self.dit, all_state_dict, alpha=alpha)

        prefix = "pipe.blurry_patch_embedding."
        patch_embedding_state_dict = {
            key[len(prefix):]: value
            for key, value in all_state_dict.items()
            if key.startswith(prefix)
        }
        if patch_embedding_state_dict:
            self.blurry_patch_embedding.load_state_dict(
                patch_embedding_state_dict, strict=True
            )

        if "prompt_emb" in all_state_dict:
            self.prompt_emb = all_state_dict["prompt_emb"]

        return {
            "has_patch_embedding": bool(patch_embedding_state_dict),
            "has_prompt_embedding": self.prompt_emb is not None,
        }


    def preprocess_image(self, image, torch_dtype=None, device=None, pattern="B C H W", min_value=-1, max_value=1):
        # Transform a PIL.Image to torch.Tensor
        image = torch.Tensor(np.array(image, dtype=np.float32))
        image = image.to(dtype=torch_dtype or self.torch_dtype, device=device or self.device)
        image = image * ((max_value - min_value) / 255) + min_value
        image = repeat(image, f"H W C -> {pattern}", **({"B": 1} if "B" in pattern else {}))
        return image


    def preprocess_video(self, video, torch_dtype=None, device=None, pattern="B C T H W", min_value=-1, max_value=1):
        # Transform a list of PIL.Image to torch.Tensor
        if isinstance(video[0], list):
            videos = [self.preprocess_video(v, torch_dtype=torch_dtype, device=device, pattern=pattern, min_value=min_value, max_value=max_value) for v in video]
            return torch.cat(videos, dim=0)
        video = [self.preprocess_image(image, torch_dtype=torch_dtype, device=device, min_value=min_value, max_value=max_value) for image in video]
        video = torch.stack(video, dim=pattern.index("T") // 2)
        return video
    


    def vae_output_to_image(self, vae_output, pattern="B C H W", min_value=-1, max_value=1):
        # Transform a torch.Tensor to PIL.Image
        if pattern != "H W C":
            vae_output = reduce(vae_output, f"{pattern} -> H W C", reduction="mean")
        image = ((vae_output - min_value) * (255 / (max_value - min_value))).clip(0, 255)
        image = image.to(device="cpu", dtype=torch.uint8)
        image = Image.fromarray(image.numpy())
        return image


    def vae_output_to_video(self, vae_output, pattern="B C T H W", min_value=-1, max_value=1):
        # Transform a torch.Tensor to list of PIL.Image
        if pattern != "T H W C":
            vae_output = reduce(vae_output, f"{pattern} -> T H W C", reduction="mean")
        video = [self.vae_output_to_image(image, pattern="H W C", min_value=min_value, max_value=max_value) for image in vae_output]
        return video
    
    def generate_noise(self, shape, seed=None, rand_device="cpu", rand_torch_dtype=torch.float32, device=None, torch_dtype=None):
        generator = None if seed is None else torch.Generator(rand_device).manual_seed(seed)
        noise = torch.randn(shape, generator=generator, device=rand_device, dtype=rand_torch_dtype)
        noise = noise.to(dtype=torch_dtype or self.torch_dtype, device=device or self.device)
        return noise
    
    @torch.no_grad()
    def __call__(
        self,
        blur_video = None,
        denoising_strength: Optional[float] = 1.0,
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        num_frames=81,
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        tiled: Optional[bool] = False,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        progress_bar_cmd=tqdm,
    ):
        # assume the batchsize is 1
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        t1 = time.time()
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)

        if self.prompt_emb is None:
            raise RuntimeError(
                "prompt_emb is not loaded. Use a complete RealVDeblur checkpoint "
                "that contains LoRA, blurry_patch_embedding, and prompt_emb."
            )
        context = self.prompt_emb.to(self.device, dtype=self.torch_dtype)
    
        length = num_frames
        shape = (1, self.vae.model.z_dim, length, height // self.vae.upsampling_factor, width // self.vae.upsampling_factor)
        noise = self.generate_noise(shape, seed=seed, rand_device=rand_device)

        assert not self.scheduler.training
        blur_video = self.preprocess_video(blur_video)
        t2 = time.time()
        
        blur_video = rearrange(blur_video, 'b c t h w -> (b t) c 1 h w')
        blurry_latents_condition = self.vae.encode(blur_video, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=self.torch_dtype, device=self.device)
        blurry_latents_condition = rearrange(blurry_latents_condition, '(b t) c 1 h w -> b c t h w',t=length)
       
        y = None
        blurry_latents_condition = self.blurry_patch_embedding(blurry_latents_condition)
        blurry_latents_condition = rearrange(blurry_latents_condition, 'b c f h w -> b (f h w) c').contiguous()

        latents = noise
        t3 = time.time()
        # self.load_models_to_device('dit')
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            noise_pred_posi = self.model_fn(dit=self.dit, latents=latents, timestep=timestep, context=context,blurry_latents_condition=blurry_latents_condition,y=y)
            noise_pred = noise_pred_posi
            latents = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], latents)
        t4 = time.time()
        # self.load_models_to_device(['vae'])
        latents = rearrange(latents, 'b c t h w -> (b t) c 1 h w')
        video = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video = rearrange(video, '(b t) c 1 h w -> b c t h w',t=length)
        assert video.shape[0] == 1
        video = self.vae_output_to_video(video)
        # self.load_models_to_device([])
        t5 = time.time()
        print(f"shape {length}x{height}x{width}"," preprocess ",t2-t1," encode ",t3-t2," dit ",t4-t3," decode ",t5-t4)
        if self.device.type == "cuda":
            peak_allocated = torch.cuda.max_memory_allocated(self.device) / 1024**3
            peak_reserved = torch.cuda.max_memory_reserved(self.device) / 1024**3
            print(f"Peak allocated GPU memory: {peak_allocated:.2f} GiB")
            print(f"Peak reserved GPU memory: {peak_reserved:.2f} GiB")
        return video

def model_fn_wan_video(
    dit,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    y: Optional[torch.Tensor] = None,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    control_camera_latents_input = None,
    blurry_latents_condition = None,
    **kwargs,
):
    # Timestep
    t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
    t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
    
    context = dit.text_embedding(context)

    x = latents
    ### Merged cfg
    if context.shape[0] != x.shape[0]:
        context = torch.concat([context] * x.shape[0], dim=0)

    if y is not None and dit.require_vae_embedding:
        x = torch.cat([x, y], dim=1)
    if len(t.shape) == 2:
        t = t.unsqueeze(1)
    # Camera control
    x = dit.patchify(x, control_camera_latents_input)
    
    # Patchify
    f, h, w = x.shape[2:]
    x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
    
    
    if blurry_latents_condition is not None:
        x = x + blurry_latents_condition

    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
    

    def create_custom_forward(module):
        def custom_forward(*inputs):
            return module(*inputs)
        return custom_forward
    
    latent_size = (f, h, w)
    for block_id, block in enumerate(dit.blocks):
        # Block
        if use_gradient_checkpointing_offload:
            with torch.autograd.graph.save_on_cpu():
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, context, t_mod, freqs, latent_size,
                    use_reentrant=False,
                )
        elif use_gradient_checkpointing:
            x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, context, t_mod, freqs, latent_size,
                    use_reentrant=False,
                )
        else:
            x = block(x, context, t_mod, freqs, latent_size=latent_size)

            
    x = dit.head(x, t)
    x = dit.unpatchify(x, (f, h, w))
    return x