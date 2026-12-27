import os
import os.path as osp
import numpy as np
import torch.utils.data as data
import torchvision.transforms as T
from PIL import Image
from typing import Optional, Any, Tuple
import copy

from .builder import build_palette


class Normalize(object):
    def __init__(self, mean=0.5, std=0.5):
        self.mean = mean
        self.std = std

    def __call__(self, sample):

        for k in sample.keys():
            if k in ['image', 'image_panseg','image_semseg']:
                sample[k] = (sample[k]-self.mean)/self.std
        return sample


class ADE(data.Dataset):

    COCO_CATEGORY_NAMES = ['wall', 'building', 'sky', 'floor', 'tree', 'ceiling', 'road',
                 'bed ', 'windowpane', 'grass', 'cabinet', 'sidewalk',
                 'person', 'earth', 'door', 'table', 'mountain', 'plant',
                 'curtain', 'chair', 'car', 'water', 'painting', 'sofa',
                 'shelf', 'house', 'sea', 'mirror', 'rug', 'field', 'armchair',
                 'seat', 'fence', 'desk', 'rock', 'wardrobe', 'lamp',
                 'bathtub', 'railing', 'cushion', 'base', 'box', 'column',
                 'signboard', 'chest of drawers', 'counter', 'sand', 'sink',
                 'skyscraper', 'fireplace', 'refrigerator', 'grandstand',
                 'path', 'stairs', 'runway', 'case', 'pool table', 'pillow',
                 'screen door', 'stairway', 'river', 'bridge', 'bookcase',
                 'blind', 'coffee table', 'toilet', 'flower', 'book', 'hill',
                 'bench', 'countertop', 'stove', 'palm', 'kitchen island',
                 'computer', 'swivel chair', 'boat', 'bar', 'arcade machine',
                 'hovel', 'bus', 'towel', 'light', 'truck', 'tower',
                 'chandelier', 'awning', 'streetlight', 'booth',
                 'television receiver', 'airplane', 'dirt track', 'apparel',
                 'pole', 'land', 'bannister', 'escalator', 'ottoman', 'bottle',
                 'buffet', 'poster', 'stage', 'van', 'ship', 'fountain',
                 'conveyer belt', 'canopy', 'washer', 'plaything',
                 'swimming pool', 'stool', 'barrel', 'basket', 'waterfall',
                 'tent', 'bag', 'minibike', 'cradle', 'oven', 'ball', 'food',
                 'step', 'tank', 'trade name', 'microwave', 'pot', 'animal',
                 'bicycle', 'lake', 'dishwasher', 'screen', 'blanket',
                 'sculpture', 'hood', 'sconce', 'vase', 'traffic light',
                 'tray', 'ashcan', 'fan', 'pier', 'crt screen', 'plate',
                 'monitor', 'bulletin board', 'shower', 'radiator', 'glass',
                 'clock', 'flag']
    

    def __init__(
        self,
        data_root: str,
        split: str = 'val',
        transform: Optional[Any] = None,
        args_palette = None,
    ):
        print('init ADE, semseg')
        self.meta_data = {'category_names':self.COCO_CATEGORY_NAMES}
        self.transform = transform
        self.post_norm = Normalize()
        self.palette = build_palette(args_palette[0],args_palette[1])
        
        if split == 'train':
            _datalist = osp.join(data_root,'metas','train.txt')
            _img_dir = osp.join(data_root,'images/training')
            _seg_dir = osp.join(data_root,'annotations/training')
        elif split == 'val':
            _datalist = osp.join(data_root,'metas','val.txt')
            _img_dir = osp.join(data_root,'images/validation')
            _seg_dir = osp.join(data_root,'annotations/validation')
        
        self.images = []
        self.semsegs = []
        with open(_datalist,'r') as f:
            for line in f:
                self.images.append(osp.join(_img_dir,line.strip()+'.jpg'))
                self.semsegs.append(osp.join(_seg_dir,line.strip()+'.png'))
        print(f'split={split}, processing {len(self.images)} images')

    def prepare_pm(self,x):
        assert len(x.shape)==2
        h,w = x.shape
        pm = np.ones((h,w,3))*255
        clslist = np.unique(x).tolist()
        if 255 in clslist:
            clslist.remove(255)
        for _c in clslist:
            _x,_y = np.where(x==_c)
            pm[_x,_y,:] = self.palette[int(_c)*3:(int(_c)+1)*3]
        return pm

    def reduce_zero(self,x):
        assert len(x.shape)==2
        x[x==0] = 255
        x = x-1
        x[x==254] = 255
        return x.astype(np.uint8)

    def __getitem__(self, index):
        sample = {}
        _img = Image.open(self.images[index]).convert('RGB')
        sample['image'] = _img

        # make sure np.uint8
        gt_semseg = Image.open(self.semsegs[index])
        gt_semseg = self.reduce_zero(np.array(gt_semseg))
        sample['gt_semseg'] = Image.fromarray(gt_semseg)
        sample['mask_semseg'] = copy.deepcopy(sample['gt_semseg']) # 
        sample['image_semseg'] = Image.fromarray(self.prepare_pm(gt_semseg).astype(np.uint8))

        sample['text'] = ""

        # mask with ones for valid pixels
        sample['mask'] = np.ones(_img.size[::-1])
        sample['mask'] = Image.fromarray(sample['mask'])

        # meta data
        sample['meta'] = {
            'im_size': (_img.size[1], _img.size[0]),    # h,w
            'image_file': self.images[index],
            "image_id": os.path.basename(self.images[index]).split(".")[0],
            "num_classes": len(self.COCO_CATEGORY_NAMES)
        }

        if self.transform is not None:
            sample = self.transform(sample)

        sample = self.post_norm(sample)

        return sample


    def __len__(self):
        return len(self.images)



if __name__ == '__main__':
    pass