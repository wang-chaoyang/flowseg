# Rethinking Vector Field Learning for Generative Segmentation

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2603.19218-b31b1b.svg)](https://arxiv.org/abs/2603.19218)
[![Project Website](https://img.shields.io/badge/🔗-Project_Website-blue.svg)](https://wang-chaoyang.github.io/project/flowseg)

</div>

<div>
  <p align="center" style="font-size: larger;">
    <strong>NeurIPS 2026</strong>
  </p>
</div>

<p align="center">
<img src="https://wang-chaoyang.github.io/project/flowseg/static/images/paradigms.png" width="95%" alt="FlowSeg and other generative segmentation methods">
</p>

## Requirements

```bash
pip install -r requirements.txt
```

## Preparation

Download the [PixNerd-XL/16](https://huggingface.co/MCG-NJU/PixNerd-XL-P16-C2I/blob/main/res512_ft200k_epoch%3D325-step%3D1800000_emainit.ckpt) and put it under `dataset/pretrain/MCG-NJU/PixNerd-XL-P16-C2I`. Download [DINOv2](https://github.com/facebookresearch/dinov2) via Torch Hub.

```bash
python -c 'import torch; torch.hub.load("facebookresearch/dinov2:main", "dinov2_vitb14", trust_repo=True)'
```

We use [ADE20K](https://sceneparsing.csail.mit.edu/) and [COCO-Stuff](https://github.com/nightrome/cocostuff#downloads). The data should be organized as follows.

```text
dataset
├── ade20k
│   ├── images/{training,validation}
│   ├── annotations/{training,validation}
│   └── metas/{train.txt,val.txt}
├── cocostuff
│   ├── train2017
│   ├── val2017
│   └── annotations/{train2017,val2017}
└── pretrain
    └── MCG-NJU
        └── PixNerd-XL-P16-C2I
            └── res512_ft200k_epoch=325-step=1800000_emainit.ckpt
```

For ADE20K, generate the image lists.

```bash
mkdir -p dataset/ade20k/metas
find dataset/ade20k/images/training -name '*.jpg' -printf '%f\n' | cut -d. -f1 | sort > dataset/ade20k/metas/train.txt
find dataset/ade20k/images/validation -name '*.jpg' -printf '%f\n' | cut -d. -f1 | sort > dataset/ade20k/metas/val.txt
```

## Train

**Stage 1.** Train on ADE20K at 256 × 256.

```bash
accelerate launch --multi_gpu --num_processes 8 scripts/train.py configs/s1.yaml
```

**Stage 2.** Fine-tune at 512 × 512 from the Stage 1 checkpoint.

```bash
accelerate launch --multi_gpu --num_processes 8 scripts/train.py configs/s2.yaml model.ptr=[stage1_ckpt.pt]
```

For other datasets, adjust `func.db` and `func.num_class` accordingly.

## Inference

```bash
accelerate launch --multi_gpu --num_processes 8 scripts/train.py [config.yaml] eval_only=true
```

## Citation

If you find our work useful, please consider citing our paper.

```bibtex
@article{wang2026rethinking,
    title={Rethinking Vector Field Learning for Generative Segmentation},
    author={Wang, Chaoyang and Liang, Yaobo and Peng, Boci and Duan, Fan and Tong, Yunhai},
    journal={arXiv preprint arXiv:2603.19218},
    year={2026}
}
```

## License

[MIT License](LICENSE)
