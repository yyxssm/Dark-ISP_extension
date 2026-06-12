# Dark-ISP++: Fidelity-Preserving RAW Image Processing for Low-Light Object Detection and Semantic Segmentation

## 📋 Table of Contents

- [Overview](#overview)
- [Model Architecture](#model-architecture)
- [Qualitative Results](#qualitative-results)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Model Zoo](#model-zoo)
- [Training](#training)
- [Inference & Evaluation](#inference--evaluation)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## 🔍 Overview

Dark-ISP++ is a fidelity-preserving, camera-aware RAW image processing method for low-light object detection and semantic segmentation. It targets photon-limited imaging conditions, where Bayer RAW measurements retain high-bit-depth sensor-domain information but are difficult to transform into representations that are both visually faithful and effective for downstream recognition.

Instead of treating RAW adaptation and low-light enhancement as separate stages, Dark-ISP++ formulates low-light RAW processing as a structured ISP parameterization problem. The pipeline decomposes RAW enhancement into a linear module for sensor-domain reliability and a nonlinear module for visibility-oriented rendering. With downstream task objectives and unsupervised visual-fidelity regularization, Dark-ISP++ improves perception performance while preserving rendered-image fidelity.

### Key Features

- **Fidelity-Preserving Camera-Aware RAW Processing**: Jointly optimizes downstream task compatibility and rendered-image fidelity within a unified low-light RAW pipeline
- **Structured Linear-Nonlinear ISP Design**: Decomposes low-light RAW enhancement into a linear module for reliable linear-RGB representation and a nonlinear module for visibility-oriented rendering
- **Camera-Prior-Guided Linear Module**: Stabilizes noisy chromatic responses from low-SNR Bayer measurements and aligns signal magnitudes according to the spatial illumination layout
- **Adaptive Power-Law Rendering**: Predicts spatially and channel-adaptive gamma maps to enhance local visibility while retaining an interpretable tonal form
- **Luminance-Ranking Regularization**: Uses a weak ordinal constraint from default ISP rendering to preserve patch-level brightness relationships during nonlinear enhancement
- **Unified Detection and Segmentation Validation**: Supports low-light RAW object detection and semantic segmentation benchmarks, including NOD, LOD, SynCOCO, AODRaw, ROD, ADE20K, and NightCity

## 🧩 Model Architecture

<p align="center">
  <img src="assets/figures/fig2_architecture.svg" alt="Dark-ISP++ model architecture" width="100%">
</p>
Overview of Dark-ISP++. The linear module converts Bayer RAW observations into a reliable linear-RGB representation. Spatially adaptive chromatic stabilization component first estimates a camera-prior-guided Bayer-to-RGB transform to stabilize chromatic structure, and scene-coherent radiometric alignment component then adapts signal magnitude and inter-channel coupling in the stabilized linear-RGB space. The nonlinear module performs visibility-oriented rendering through adaptive power-law tone mapping, with a training-time luminance-preserving ranking constraint to preserve patch-level brightness ordering. The whole framework is optimized for downstream perception while preserving rendered-image fidelity.

## 🖼️ Qualitative Results

<p align="center">
  <img src="assets/figures/fig4_detection_results.png" alt="Qualitative object detection results" width="100%">
</p>
Qualitative comparisons of enhancement methods on the LOD dataset. The images illustrate intermediate enhancements generated prior to the object detection backbone. Both recovered illumination details and bounding box predictions are presented.



<p align="center">
  <img src="assets/figures/fig5_segmentation_results.png" alt="Qualitative semantic segmentation results" width="100%">
</p>
Qualitative comparisons of enhancement approaches on the ADE20K dataset. The outputs depict intermediate enhanced images extracted before the semantic segmentation backbone. Both visual quality recovery and aligned segmentation masks are demonstrated. Since FRBNet does not produce an enhanced RGB image, we show the original low-light input in its place for visualization.

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.10+
- CUDA 11.0+

### Environment Setup

```bash
# Clone the repository
git clone https://github.com/yyxssm/Dark-ISP_extension.git
cd Dark-ISP_extension

# Create conda environment
conda create -n dark_ispp python=3.11 -y
conda activate dark_ispp

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install mmcv and mmengine
pip install mmengine==0.10.5
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html

# Install mmdetection and mmsegmentation (from local source)
pip install -e mmdetection_github/
pip install -e mmsegmentation_github/

# Install additional dependencies
pip install kornia piq opencv-python
```

## 📁 Dataset Preparation

### Directory Structure

```
Dark-ISP_extension/
├── data/
│   ├── NOD/                    # Night Object Detection dataset
│   │   ├── annotations/
│   │   │   ├── Nikon/
│   │   │   │   ├── npz_new_Nikon750_train.json
│   │   │   │   └── npz_new_Nikon750_val.json
│   │   │   └── Sony/
│   │   │       ├── npz_new_Sony_RX100m7_train.json
│   │   │       └── npz_new_Sony_RX100m7_val.json
│   │   ├── Nikon_npz/
│   │   └── Sony_npz/
│   │
│   ├── LOD/                    # Low-light Object Detection dataset
│   │   ├── trainval/
│   │   │   ├── train.txt
│   │   │   └── val.txt
│   │   ├── RAW_dark_npz/
│   │   └── RGB-dark-Annotations/
│   │
│   ├── coco/                   # Synthetic COCO dataset
│   │   ├── annotations/
│   │   │   ├── instances_train2017_npz_8class.json
│   │   │   └── instances_val2017_npz_8class.json
│   │   ├── train2017_npz_8class/
│   │   └── val2017_npz_8class/
│   │
│   ├── AODRaw/                 # AOD-Raw dataset
│   │   ├── annotations/
│   │   │   ├── low_light_npz_600x400_train.json
│   │   │   └── low_light_npz_600x400_val.json
│   │   ├── low_light_npz_600x400_train/
│   │   └── low_light_npz_600x400_val/
│   │
│   ├── ROD/                    # RAW Object Detection dataset
│   │   ├── annotations/
│   │   │   ├── night_npz_600x400_train.json
│   │   │   └── night_npz_600x400_val.json
│   │   ├── night_npz_600x400_train/
│   │   └── night_npz_600x400_val/
│   │
│   ├── ADE20K/                 # ADE20K segmentation dataset
│   │   └── ADEChallengeData2016/
│   │       ├── images/
│   │       │   ├── training_npz/
│   │       │   └── validation_npz/
│   │       └── annotations/
│   │           ├── training/
│   │           └── validation/
│   │
│   └── nightcity-fine/         # NightCity segmentation dataset
│       ├── train/
│       │   ├── raw_npz_1024x512/
│       │   └── lbl_1024x512/
│       └── val/
│           ├── raw_npz_1024x512/
│           └── lbl_1024x512/
```

### Data Format

All images are stored as `.npz` files containing RAW Bayer pattern data. The preprocessing scripts convert standard RGB images to RAW format for training.

## 🏆 Model Zoo

### Object Detection Results

| Dataset |  Detector | Backbone | mAP@50 | Checkpoint | Config |
|---------|----------|----------|--------|------------|--------|
| NOD-Nikon |RetinaNet | ResNet-50 | 52.3 | [model](https://drive.google.com/file/d/1baDFbnGW4Bm1aBJ5lkwBZv0SQOgoga24/view?usp=sharing) | [config](mmdetection_github/configs/NOD/dark_ispp_nod_nikon_retinanet.py) |
| NOD-Sony | RetinaNet | ResNet-50 | 57.2 | [model](https://drive.google.com/file/d/1lQ0XmJQEK_DZw7RJgwUAkLEVVZlblTXA/view?usp=sharing) | [config](mmdetection_github/configs/NOD/dark_ispp_nod_sony_retinanet.py) |
| LOD | RetinaNet | ResNet-50 | 73.1 | [model](https://drive.google.com/file/d/1dOvsPQhE3e9NRPt3poZhM4nqp4ZjAhMz/view?usp=sharing) | [config](mmdetection_github/configs/LOD/VOCmetric/dark_ispp_lod_retinanet.py) |
| SynCOCO | RetinaNet | ResNet-50 | 41.2 | [model](https://drive.google.com/file/d/1-RnK3_28WiqlSxfHvDopl_9CKZ12BBvt/view?usp=sharing) | [config](mmdetection_github/configs/COCO/dark_ispp_syncoco_retinanet.py) |
| AODRaw | RetinaNet | ResNet-50 | 22.2 | [model](https://drive.google.com/file/d/11pGC4dOiPv4xr53Ex-EA2742YjUcW80O/view?usp=sharing) | [config](mmdetection_github/configs/AODRaw/dark_ispp_aodraw_retinanet.py) |
| ROD | YOLOX | ResNet-50 | 42.9 | [model](https://drive.google.com/file/d/1-l3VYAUc0_-sseezBOX-5A6jkrbd1by4/view?usp=sharing) | [config](mmdetection_github/configs/ROD/dark_ispp_rod_yolox.py) |

### Semantic Segmentation Results

| Dataset | Backbone | Decoder | mIoU | Checkpoint | Config |
|---------|----------|---------|------|------------|--------|
| ADE20K | MiT-B5 | SegFormer | 49.7 | [model](https://drive.google.com/file/d/1Yc71lwlXNnVwbE5c4JyBjtq6ndgXs5PS/view?usp=drive_link) | [config](mmsegmentation_github/configs/ADE20K/dark_ispp_ade20k_segformer.py) |
| NightCity | Swin-B | UperHead | 62.7 | [model](https://drive.google.com/file/d/1nD7oiiBfKKVom7_VuVxRu5IampHm5Vsg/view?usp=sharing) | [config](mmsegmentation_github/configs/NightCity/dark_ispp_nightcity_swin_upernet.py) |

## 🚀 Training

### Single GPU Training

#### Object Detection

```bash
# NOD Nikon
python mmdetection_github/tools/train.py \
    mmdetection_github/configs/NOD/dark_ispp_nod_nikon_retinanet.py

# NOD Sony
python mmdetection_github/tools/train.py \
    mmdetection_github/configs/NOD/dark_ispp_nod_sony_retinanet.py

# LOD
python mmdetection_github/tools/train.py \
    mmdetection_github/configs/LOD/VOCmetric/dark_ispp_lod_retinanet.py

# SynCOCO
python mmdetection_github/tools/train.py \
    mmdetection_github/configs/COCO/dark_ispp_syncoco_retinanet.py

# AODRaw
python mmdetection_github/tools/train.py \
    mmdetection_github/configs/AODRaw/dark_ispp_aodraw_retinanet.py

# ROD (YOLOX)
python mmdetection_github/tools/train.py \
    mmdetection_github/configs/ROD/dark_ispp_rod_yolox.py
```

#### Semantic Segmentation

```bash
# ADE20K
python mmsegmentation_github/tools/train.py \
    mmsegmentation_github/configs/Dark_ISP/dark_ispp_ade20k_segformer.py

# NightCity
python mmsegmentation_github/tools/train.py \
    mmsegmentation_github/configs/NightCity/dark_ispp_nightcity_segformer.py
```

### Multi-GPU Distributed Training

#### Object Detection

```bash
# Example: 4 GPUs for NOD Nikon
bash mmdetection_github/tools/dist_train.sh \
    mmdetection_github/configs/NOD/dark_ispp_nod_nikon_retinanet.py 4
```

#### Semantic Segmentation

```bash
# Example: 4 GPUs for ADE20K
bash mmsegmentation_github/tools/dist_train.sh \
    mmsegmentation_github/configs/Dark_ISP/dark_ispp_ade20k_segformer.py 4
```

## 📊 Inference & Evaluation

### Single GPU Testing

#### Object Detection

```bash
python mmdetection_github/tools/test.py <config> <trained_ckpt>

# Example
python mmdetection_github/tools/test.py \
    mmdetection_github/configs/NOD/dark_ispp_nod_sony_retinanet.py \
    trained_ckpt/Dark-ISP++_NOD_Nikon_RetinaNet.pth


```

#### Semantic Segmentation

```bash
python mmsegmentation_github/tools/test.py <config> <trained_ckpt>

# Example
python mmsegmentation_github/tools/test.py \
    mmsegmentation_github/configs/Dark_ISP/dark_ispp_ade20k_segformer.py \
    Dark-ISP++_ADE20K_SegFormer.pth
```

## 📄 License

This project is released under the Apache 2.0 license.

## 🙏 Acknowledgments

- [MMDetection](https://github.com/open-mmlab/mmdetection)
- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation)
- [Dark-ISP](https://github.com/WildCoder566/Dark-ISP)
- [RAW-Adapter](https://github.com/cuiziteng/ECCV_RAW_Adapter)
