"""Textured mesh from one masked object crop with TRELLIS.2.

Needs the TRELLIS.2 repository on sys.path and its environment. The variables
below must be set before cv2 / torch are imported (as in TRELLIS.2's example).
"""
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")  # "auto" can crash on some GPUs

from PIL import Image  # noqa: E402

MODEL = "microsoft/TRELLIS.2-4B"


class _UnusedRembgStub:
    """Replaces TRELLIS.2's background-removal model (a separately gated
    checkpoint). It is only needed for inputs without an alpha channel, and the
    cutouts here always carry one."""

    def __init__(self, *args, **kwargs):
        pass

    def to(self, device):
        pass

    def cuda(self):
        pass

    def cpu(self):
        pass

    def __call__(self, image):
        raise RuntimeError("the background-removal model is stubbed out; the input must be an RGBA cutout")


def load_pipeline(model=MODEL):
    import trellis2.pipelines.rembg as rembg_module
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    rembg_module.BiRefNet = _UnusedRembgStub
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(model)
    pipeline.cuda()
    return pipeline


def generate_mesh(pipeline, image_path, out_path, seed=1, decimation_target=100_000, texture_size=1024):
    """image_path: RGBA cutout with transparent background. Writes a .glb mesh
    in TRELLIS.2's normalised canonical frame (not metric)."""
    import torch
    import o_voxel

    mesh = pipeline.run(Image.open(image_path), seed=seed)[0]
    mesh.simplify(16777216)  # nvdiffrast's vertex-count limit
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
        coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=decimation_target, texture_size=texture_size, remesh=True,
        remesh_band=1, remesh_project=0, verbose=True,
    )
    glb.export(str(out_path), extension_webp=True)
    torch.cuda.empty_cache()
