<h2 align="center">RealVDeblur: One-Step Diffusion for <br> Generalizable Real-World Video Deblurring</h2>

<div align="center">
  <a href="https://rbjin.github.io/">Renbiao Jin</a>,
  <a href="">Mingxin Yang</a>,
  <a href="https://yutian10.github.io">Yutian Chen</a>, 
  <a href="https://zhuang2002.github.io">Junhao Zhuang</a>, 
  <a href="https://caixin98.github.io/">Xin Cai</a>, 
  <a href="https://mulinyu.github.io/">Mulin Yu</a>, 
  <a href="https://eveneveno.github.io/lnxu/">Linning Xu</a>, 
  <a href="">Wenxian Yu</a>, <br>
  <a href="">Danping Zou</a>, 
  <a href="https://guoshi28.github.io">Shi Guo</a>, 
  <a href="https://tianfan.info/">Tianfan Xue</a>
</div>
<br>
<p align="center">
<a href="https://arxiv.org/abs/2607.20628"><img src="https://img.shields.io/static/v1?label=Arxiv&message=RealVDeblur&color=red&logo=arxiv"></a> &nbsp;
<a href="https://rbjin.github.io/RealVDeblur/" target="_blank">
  <img src="https://img.shields.io/badge/Project%20Page-Website-3273dc?logo=googlechrome&logoColor=white">
</a> &nbsp;
<a href='https://huggingface.co/RBJin/RealVDeblur/tree/main'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow'></a> &nbsp;
</p>

<img src="./assert/fig_teaser.png" />

---

## Abstract
Real-world video deblurring remains challenging due to diverse motion patterns, complex degradations, and the scarcity of realistic training data, yet robust restoration is critical for downstream pipelines such as mobile imaging and 3D reconstruction. 
This work presents **RealVDeblur**, an efficient generative framework designed to improve in-the-wild robustness under diverse real capture conditions. 
First, a large-scale, physically grounded blur synthesis pipeline is constructed from scene-level 3D Gaussian Splatting (3DGS) assets and high-frame-rate videos, providing realistic training data covering both camera-induced and object-motion blur. 
Second, a video diffusion prior is leveraged for restoration; to better accommodate frame-dependent blur variations, temporal compression in the VAE is disabled and a frame-wise encoding scheme is adopted. 
For practical deployment on long videos, multi-step diffusion sampling is distilled into an efficient one-step generator, and a training-free Temporal Window Mask stabilizes inference beyond the training horizon with constant memory usage. 
Extensive experiments on diverse real-world benchmarks demonstrate strong perceptual quality, semantic fidelity, and temporal consistency on unseen videos, as well as improved robustness in downstream 3D reconstruction under severe motion blur.
            

## Installation

The code has been tested with Python 3.10, PyTorch 2.4.0, and CUDA 11.8.

```bash
git clone https://github.com/RBJin/RealVDeblur.git
cd RealVDeblur

conda create -n realvdeblur python=3.10 -y
conda activate realvdeblur
pip install -r requirements.txt
```

## Model preparation

RealVDeblur requires both the Wan2.1 base model and the released RealVDeblur checkpoint. Model weights are not included in this repository.

### 1. Download Wan2.1

Download the required files from [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B):

```bash
pip install -U "huggingface_hub[cli]"
hf download Wan-AI/Wan2.1-T2V-1.3B \
  diffusion_pytorch_model.safetensors Wan2.1_VAE.pth \
  --local-dir checkpoints/Wan2.1-T2V-1.3B
```

### 2. Download the RealVDeblur checkpoint

Download the released checkpoint from the [project releases](https://huggingface.co/RBJin/RealVDeblur).

Place the released RealVDeblur checkpoint at:

```text
checkpoints/realvdeblur_dmd.safetensors
```

The expected directory layout is:

```text
checkpoints/
├── Wan2.1-T2V-1.3B/
│   ├── diffusion_pytorch_model.safetensors
│   └── Wan2.1_VAE.pth
└── realvdeblur_dmd.safetensors
```

Custom locations can be supplied with `--wan_model_dir` and `--checkpoint`.

## Inference

The input can be either a video file or a directory containing image frames. Restored frames are written to the output directory.

```bash
python inference.py \
  --input examples/00_motion.mp4 \
  --output outputs/00_motion \
  --wan_model_dir checkpoints/Wan2.1-T2V-1.3B \
  --checkpoint checkpoints/realvdeblur_dmd.safetensors
```

For an image sequence:

```bash
python inference.py \
  --input examples/01_defocus \
  --output outputs/01_defocus
```

If `--height` and `--width` are omitted, frames are center-cropped to dimensions divisible by 16. To use a fixed resolution, provide both values:

```bash
python inference.py \
  --input examples/01_defocus.mp4 \
  --output outputs/01_defocus_720p \
  --height 720 \
  --width 1280
```

Both dimensions must be divisible by 16.

### Long-video inference

Enable the Temporal Window Mask for long sequences:

```bash
python inference.py \
  --input examples/00_motion.mp4 \
  --output outputs/00_motion_twm21 \
  --enable_twm \
  --temporal_window_size 21
```

Use `python inference.py --help` to see all options, including device, precision, stride, seed, and inference steps.


## Acknowledgements

RealVDeblur builds on [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio). We thank the authors and contributors of the open-source projects used in this repository.

## Citation

If you find our work helpful, please cite it:
```
@article{jin2026realvdeblur,
  author    = {Jin, Renbiao and Yang, Mingxin and Chen, Yutian and Zhuang, Junhao and Cai, Xin and Yu, Mulin and Xu, Linning and Yu, Wenxian and Zou, Danping and Guo, Shi and Xue, Tianfan},
  title     = {RealVDeblur: One-Step Diffusion for Generalizable Real-World Video Deblurring},
  booktitle = {arXiv preprint arXiv:2607.20628},
  year      = {2026},
}
```
