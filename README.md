# Semantic Segmentation with PyTorch

State-of-the-art semantic segmentation pipeline supporting multiple architectures, datasets, and deployment targets.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Lightning](https://img.shields.io/badge/Lightning-2.0%2B-792ee5?logo=pytorchlightning&logoColor=white)](https://lightning.ai)
[![MMSegmentation](https://img.shields.io/badge/MMSegmentation-OpenMMLab-orange)](https://github.com/open-mmlab/mmsegmentation)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## Supported Architectures

| Architecture | Backbone | Cityscapes mIoU | ADE20K mIoU | Params | FPS (1080p, T4) |
|--------------|----------|-----------------|-------------|--------|------------------|
| **DeepLabV3+** | ResNet-101 | 81.3% | 47.2% | 59M | 18 |
| **UPerNet** | Swin-Large | 83.1% | 53.5% | 197M | 8 |
| **SegFormer** | MiT-B5 | 84.0% | 51.8% | 85M | 22 |
| **Mask2Former** | Swin-Large | 84.5% | 55.6% | 216M | 6 |
| **OneFormer** | ConvNeXt-L | 84.8% | 56.1% | 175M | 7 |

## Features

- **Multi-dataset**: Cityscapes, ADE20K, COCO-Stuff, Mapillary, CamVid, Pascal VOC, Custom
- **Training**: Distributed (DDP/FSDP), AMP, gradient checkpointing, EMA, DeepSpeed
- **Augmentation**: Albumentations, RandAugment, AutoAugment, CutMix, ClassMix
- **Losses**: CrossEntropy, Focal, Dice, Lovasz-Softmax, OHEM, Boundary loss
- **Optimization**: ONNX, TensorRT, TorchScript, OpenVINO, NCNN, MNN
- **Deployment**: Triton, TorchServe, FastAPI, TensorRT-LLM style engine

## Quick Start

```bash
# Install
pip install -r requirements.txt
# Or with MMSegmentation
pip install -r requirements-mmseg.txt

# Train SegFormer-B5 on Cityscapes
python train.py --config configs/segformer/segformer_b5_cityscapes.py --gpus 4

# Evaluate
python evaluate.py --config configs/segformer/segformer_b5_cityscapes.py --checkpoint work_dirs/segformer_b5_cityscapes/iter_80000.pth

# Export to ONNX
python export.py --config configs/segformer/segformer_b5_cityscapes.py --checkpoint best.pth --format onnx

# Benchmark TensorRT
python benchmark.py --engine work_dirs/segformer_b5_cityscapes/model.engine --input-shape 1,3,1024,2048
```

## Project Structure

```
semantic-segmentation-pytorch/
├── configs/
│   ├── _base_/              # Base configs (datasets, schedules, runtime)
│   ├── deeplabv3plus/
│   ├── unet/
│   ├── pspnet/
│   ├── segformer/
│   ├── mask2former/
│   └── oneformer/
├── datasets/                # Dataset preparation scripts
│   ├── cityscapes/
│   ├── ade20k/
│   └── custom/
├── models/                  # Model definitions & wrappers
│   ├── backbones/
│   ├── heads/
│   └── losses/
├── tools/
│   ├── train.py
│   ├── test.py
│   ├── export.py
│   ├── benchmark.py
│   └── visualize.py
├── deploy/                  # Deployment configs
│   ├── tensorrt/
│   ├── triton/
│   └── onnxruntime/
├── tests/
├── docker/
└── requirements.txt
```

## Advanced Training Techniques

### Knowledge Distillation

```bash
python tools/train.py --config configs/distill/segformer_b5_b0_cityscapes.py
```

### Test-Time Augmentation (TTA)

```bash
python tools/test.py --config configs/segformer/segformer_b5_cityscapes.py --tta
```

### Semi-Supervised Learning (Mean Teacher)

```bash
python tools/train.py --config configs/semi/segformer_b5_cityscapes_1_16.py
```

## Deployment Performance

| Format | Cityscapes mIoU | Latency (ms) | Throughput (FPS) | Model Size |
|--------|-----------------|--------------|------------------|------------|
| PyTorch FP32 | 84.0% | 45 | 22 | 320 MB |
| PyTorch FP16 | 83.9% | 28 | 35 | 320 MB |
| ONNX FP16 | 83.8% | 25 | 40 | 160 MB |
| **TensorRT FP16** | **83.7%** | **12** | **83** | **158 MB** |
| TensorRT INT8 | 82.9% | 7 | 142 | 40 MB |

*SegFormer-B5, 1024x2048 input, T4 GPU, batch=1*

## Citation

```bibtex
@misc{semantic-seg-pytorch,
  author = {Adhil Qather},
  title = {Semantic Segmentation with PyTorch},
  year = {2024},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/adhilqather/semantic-segmentation-pytorch}}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) by OpenMMLab
- [SegFormer](https://github.com/NVlabs/SegFormer) by NVIDIA
- [Mask2Former](https://github.com/facebookresearch/Mask2Former) by Meta AI