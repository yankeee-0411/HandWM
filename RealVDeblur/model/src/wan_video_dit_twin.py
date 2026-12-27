import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from einops import rearrange
# from .wan_video_camera_controller import SimpleAdapter
from .wan_video_dit import modulate,precompute_freqs_cis_3d,RMSNorm,GateModule,MLP,Head,WanModelStateDictConverter

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False
    

@torch.no_grad()
def build_temporal_window_indices(num_frames: int, window_size: int, device=None):
    """
    为每帧构建时间滑窗索引。

    对于每帧 i，其可见的帧范围为 [start, start + window_size)，其中
      start = clamp(i - window_size // 2, 0, num_frames - window_size)

    - 开头帧：向后看（窗口贴左边界）
    - 中间帧：以自身为中心
    - 结尾帧：向前看（窗口贴右边界）

    Args:
        num_frames: 帧数 F
        window_size: 时间窗口大小 W（必须 <= F）
        device: 张量设备

    Returns:
        indices: (F, W) 的 long 张量，每行是该帧可见帧的索引
    """
    assert window_size <= num_frames, \
        f"window_size ({window_size}) must be <= num_frames ({num_frames})"
    
    frame_ids = torch.arange(num_frames, device=device)
    # 计算每帧的窗口起始位置
    starts = (frame_ids - window_size // 2).clamp(min=0, max=num_frames - window_size)
    # 为每帧扩展出 W 个索引
    offsets = torch.arange(window_size, device=device)
    indices = starts.unsqueeze(1) + offsets.unsqueeze(0)  # (F, W)
    return indices

def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
    if compatibility_mode:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x,tuple):
            x = x[0]
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    else:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x



def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)



def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)



class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        
    def forward(self, q, k, v):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return x


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6,
                 temporal_window_size=-1, chunk_threshold_frames=200,
                 chunk_frames=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        
        self.attn = AttentionModule(self.num_heads)

        self.temporal_window_size = temporal_window_size
        self.chunk_threshold_frames = chunk_threshold_frames
        self.chunk_frames = chunk_frames
        self._cached_indices = None
        self._cached_num_frames = -1
    def _forward_global(self, x, freqs):
        """全局 attention（无滑窗）"""
        q = rope_apply(self.norm_q(self.q(x)), freqs, self.num_heads)
        k = rope_apply(self.norm_k(self.k(x)), freqs, self.num_heads)
        v = self.v(x)
        return self.o(self.attn(q, k, v))


    def _ensure_indices(self, f, W, device):
        """构建/缓存时间窗口索引"""
        if self._cached_num_frames != f or self._cached_indices is None:
            self._cached_indices = build_temporal_window_indices(f, W, device=device)
            self._cached_num_frames = f
        return self._cached_indices

    def _forward_sliding_window(self, x, freqs, grid_size):
        """短序列：一次性 gather 全部帧的滑窗 KV"""
        f, h, w = grid_size
        B, _, D = x.shape
        hw = h * w
        W = min(self.temporal_window_size, f)
        indices = self._ensure_indices(f, W, x.device)

        q = rope_apply(self.norm_q(self.q(x)), freqs, self.num_heads).view(B, f, hw, D)
        k = rope_apply(self.norm_k(self.k(x)), freqs, self.num_heads).view(B, f, hw, D)
        v = self.v(x).view(B, f, hw, D)

        k_g = k[:, indices].reshape(B * f, W * hw, D)
        v_g = v[:, indices].reshape(B * f, W * hw, D)
        q = q.reshape(B * f, hw, D)
        x = self.attn(q, k_g, v_g).reshape(B, f * hw, D)
        return self.o(x)

    def _forward_chunked_sliding_window(self, x, freqs, grid_size):
        """
        长序列分块滑窗 attention（数学上与非分块版本严格等价）。
        
        核心思路：
        - Q, K, V 均按 chunk 局部计算，不再全序列计算
        - 对每个 Q chunk，只计算其窗口范围内帧的 K, V
        - 峰值显存从 O(F·HW·D) 降到 O((C+W)·HW·D)
        - 代价：重叠帧的 K, V 会被重复计算（约 W/C 倍冗余），
          但 linear+norm+rope 相对 attention 开销很小
        """
        f, h, w = grid_size
        B, S, D = x.shape
        hw = h * w
        W = min(self.temporal_window_size, f)
        C = self.chunk_frames
        indices = self._ensure_indices(f, W, x.device)

        output = torch.empty(B, S, D, dtype=x.dtype, device=x.device)

        for c_start in range(0, f, C):
            c_end = min(c_start + C, f)
            c_len = c_end - c_start
            q_tok_sl = slice(c_start * hw, c_end * hw)

            # --- Q: 只计算当前 chunk 的帧 ---
            q_c = rope_apply(
                self.norm_q(self.q(x[:, q_tok_sl])),
                freqs[q_tok_sl], self.num_heads
            ).reshape(B * c_len, hw, D)

            # --- K, V: 只计算当前 chunk 窗口覆盖的帧范围 ---
            idx_c = indices[c_start:c_end]              # (c_len, W)
            kv_f_start = idx_c.min().item()              # 窗口覆盖的最小帧号
            kv_f_end = idx_c.max().item() + 1            # 窗口覆盖的最大帧号+1
            kv_tok_sl = slice(kv_f_start * hw, kv_f_end * hw)

            k_local = rope_apply(
                self.norm_k(self.k(x[:, kv_tok_sl])),
                freqs[kv_tok_sl], self.num_heads
            ).view(B, kv_f_end - kv_f_start, hw, D)
            v_local = self.v(x[:, kv_tok_sl]).view(B, kv_f_end - kv_f_start, hw, D)

            # 将窗口索引映射到局部偏移
            local_idx = idx_c - kv_f_start               # (c_len, W)
            k_c = k_local[:, local_idx].reshape(B * c_len, W * hw, D)
            v_c = v_local[:, local_idx].reshape(B * c_len, W * hw, D)
            del k_local, v_local

            out_c = self.attn(q_c, k_c, v_c).reshape(B, c_len * hw, D)
            output[:, q_tok_sl] = self.o(out_c)
            del q_c, k_c, v_c, out_c

        return output

    def forward(self, x, freqs, grid_size=None):
        # 无滑窗 → 全局 attention
        if self.temporal_window_size <= 0 or grid_size is None:
            return self._forward_global(x, freqs)

        f = grid_size[0]
        W = min(self.temporal_window_size, f)
        if W >= f:
            return self._forward_global(x, freqs)

        # 根据帧数自动选择：短序列全量 gather，长序列分块 gather
        if f <= self.chunk_threshold_frames:
            return self._forward_sliding_window(x, freqs, grid_size)
        else:
            return self._forward_chunked_sliding_window(x, freqs, grid_size)



class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)
            
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)


class DiTBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6,
                 temporal_window_size=-1, chunk_threshold_frames=200, chunk_frames=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.chunk_threshold_frames = chunk_threshold_frames
        self.chunk_frames = chunk_frames

        self.self_attn = SelfAttention(dim, num_heads, eps, temporal_window_size,
                                       chunk_threshold_frames, chunk_frames)
        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(
            approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()
    
    def _chunked_ffn(self, x, shift_mlp, scale_mlp, gate_mlp, f, hw):
        """分块计算 FFN，节省 ffn_dim 中间激活的显存。"""
        C = self.chunk_frames
        for c_start in range(0, f, C):
            c_end = min(c_start + C, f)
            sl = slice(c_start * hw, c_end * hw)
            chunk_in = modulate(self.norm2(x[:, sl]), shift_mlp, scale_mlp)
            ffn_out = self.ffn(chunk_in)
            x[:, sl] = x[:, sl] + gate_mlp * ffn_out
            del chunk_in, ffn_out
        return x
    
    def forward(self, x, context, t_mod, freqs, latent_size=None):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        # msa: multi-head self-attention  mlp: multi-layer perceptron
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
            )
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x = self.gate(x, gate_msa, self.self_attn(input_x, freqs,grid_size=latent_size))
        del input_x
        x = x + self.cross_attn(self.norm3(x), context)

        # FFN: 长序列分块计算，短序列原始路径
        if latent_size is not None and latent_size[0] > self.chunk_threshold_frames:
            f, h, w = latent_size
            x = self._chunked_ffn(x, shift_mlp, scale_mlp, gate_mlp, f, h * w)
        else:
            input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
            x = self.gate(x, gate_mlp, self.ffn(input_x))
        return x


class TWinWanModel(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool = False,
        has_ref_conv: bool = False,
        add_control_adapter: bool = False,
        in_dim_control_adapter: int = 24,
        seperated_timestep: bool = False,
        require_vae_embedding: bool = True,
        require_clip_embedding: bool = True,
        fuse_vae_embedding_in_latents: bool = False,
        window_config: Optional[dict] = None
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        if window_config is None:
            window_config = {"temporal_window_size": -1,
                             "chunk_threshold_frames":200,
                             "chunk_frames":4}
        self.temporal_window_size = window_config["temporal_window_size"]
        self.chunk_threshold_frames = window_config["chunk_threshold_frames"]
        self.chunk_frames = window_config["chunk_frames"]

        self.blocks = nn.ModuleList([])
        for i in range(num_layers):
            self.blocks.append(DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps, 
                                        temporal_window_size=self.temporal_window_size,
                                        chunk_threshold_frames=self.chunk_threshold_frames,
                                        chunk_frames=self.chunk_frames))
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)

        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        if has_ref_conv:
            self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
        self.has_image_pos_emb = has_image_pos_emb
        self.has_ref_conv = has_ref_conv
        if add_control_adapter:
            self.control_adapter = SimpleAdapter(in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:])
        else:
            self.control_adapter = None

    def patchify(self, x: torch.Tensor, control_camera_latents_input: Optional[torch.Tensor] = None):
        x = self.patch_embedding(x)
        if self.control_adapter is not None and control_camera_latents_input is not None:
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        return x

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2], 
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    @staticmethod
    def state_dict_converter():
        return WanModelStateDictConverter()
    
