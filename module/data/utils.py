import torch
from torch import nn
import torch.nn.functional as F
from torchvision import transforms as T
from typing import Callable, Dict, Tuple, Any, Optional,List
from .transform import RandomHorizontalFlip, CropResize, ToTensor


def get_train_transforms(p: Dict[str, Any]) -> Callable:
    size = p.size
    crop_mode = p.crop
    real_size = (size,size)
    print('real size:',real_size)
    transforms = T.Compose([
        RandomHorizontalFlip() if p.flip else nn.Identity(),
        CropResize(real_size, crop_mode=crop_mode),
        ToTensor(),
    ])
    return transforms

def get_val_transforms(p: Dict) -> Callable:
    size = p.size
    real_size = (size,size)
    print('real size:',real_size)
    transforms = T.Compose([
        CropResize(real_size, crop_mode=None),
        ToTensor(),
    ])
    return transforms

def get_dataset(
    split: Any,
    db_name = 'ade',
    transform: Optional[Callable] = None,
    cfg_palette = None,
):

    args_palette = (cfg_palette.k,cfg_palette.s)
    
    if db_name=='ade':
        from .ade import ADE
        dataset = ADE(
            data_root='dataset/ade20k',
            split=split,
            transform=transform,
            args_palette=args_palette
        )
    elif db_name=='cocostuff':
        from .cocostuff import COCOStuff164k
        dataset = COCOStuff164k(
            data_root='dataset/cocostuff',
            split=split,
            transform=transform,
            args_palette=args_palette
        )
    else:
        raise NotImplementedError()

    return dataset


def safe_onehot(gt, num_classes, ignore_index = 255, kplus=False):
    max_label = torch.max(gt).item()
    if max_label >= num_classes and max_label != ignore_index:
        raise ValueError(
            f'Label {max_label} is neither a valid class nor ignore_index={ignore_index}'
        )
    valid_gt = gt.clone()
    loss_mask = torch.ones_like(gt)
    loss_mask[gt == ignore_index] = 0
    loss_mask = loss_mask.unsqueeze(1)
    if kplus:
        valid_gt[gt == ignore_index] = num_classes
        one_hot = F.one_hot(valid_gt, num_classes+1)
    else:
        valid_gt[gt == ignore_index] = 0
        one_hot = F.one_hot(valid_gt, num_classes)
    return one_hot, loss_mask
