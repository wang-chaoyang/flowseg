import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from typing import Optional
import numpy as np
import cv2
import numpy as np
from ....data.builder import build_palette
from einops import rearrange
from ....eval.metric import AverageMeter,intersectionAndUnion,printer_miou
from einops import rearrange
import os.path as osp
from module.utils.mathtool import *
from module.data.map_tbl import select_color

def crop_padding(prediction: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    padding_co = padding_mask.nonzero()
    y_min, y_max = padding_co[:, 0].min(), padding_co[:, 0].max()
    x_min, x_max = padding_co[:, 1].min(), padding_co[:, 1].max()
    prediction = prediction[:, y_min:y_max + 1, x_min:x_max + 1]
    return prediction

def vis_segmask(x, name, noprocess=False):

    if noprocess:
        assert x.shape[1]==3
        vis = (x*127.5+127.5).clamp(0,255).permute(0,2,3,1)
    else:
        palette = select_color(name)['palette']  
        x = torch.argmax(x, dim=1, keepdim=True)    
        palette = torch.tensor(
            palette,
            device=x.device,
            dtype=torch.uint8
        )   
        palette_255 = torch.tensor([[255]*3], device=x.device, dtype=torch.uint8)
        palette = torch.concat([palette, palette_255], dim=0) 
        x = x.squeeze(1)    
        vis = palette[x]    

    return vis
    
    

@torch.no_grad()
def val(
    accelerator: Accelerator,
    args,
    model,
    dataloader,
    weight_dtype,
    max_iter: Optional[int] = None,
    gstep=0,
):
    device = accelerator.device
    accelerator.print(args)

    if max_iter is not None:
        accelerator.print('Running eval on subset percentage {}/{} ...'.format(max_iter, len(dataloader)))

    meta_data = dataloader.dataset.meta_data    
    
    assert args.mode=='semantic'
    intersection_meter = AverageMeter()
    union_meter = AverageMeter()
    map_tbl = meta_data['category_names']
    cls_num = len(map_tbl)

    use_kplus = args.func.get('kplus', False)
    num_class = args.func.num_class + 1 if use_kplus else args.func.num_class
    
    cube_save_path = osp.join(args.env.o, 'cube_codebook.pt')
    cube_init_mode = args.cube.get('init', 'quasi')
    cube_seed = args.cube.get('seed', None)
    cube_codebook_path = args.cube.get('codebook', None)
    cube_metadata = dict(func_num_class=int(args.func.num_class), kplus=bool(use_kplus))
    if accelerator.is_main_process:
        FlowCubeEncoder(
            K=num_class,
            noise_mode='hard',
            device=accelerator.device,
            init_mode=cube_init_mode,
            seed=cube_seed,
            save_path=cube_save_path,
            save=True,
            metadata=cube_metadata,
            codebook_path=cube_codebook_path,
        )
    accelerator.wait_for_everyone()
    cube_encoder = FlowCubeEncoder(
        K=num_class,
        noise_mode='hard',
        device=accelerator.device,
        init_mode=cube_init_mode,
        seed=cube_seed,
        save_path=cube_save_path,
        save=False,
        metadata=cube_metadata,
        codebook_path=cube_codebook_path,
    )


    hist = np.zeros((cls_num,cls_num))
    for batch_idx, data in enumerate(dataloader):
        if batch_idx%20==0: accelerator.print('batch:',batch_idx)
        file_names = [x["image_file"] for x in data['meta']]
        image_ids = [x["image_id"] for x in data['meta']]
        h, w = [x["im_size"][0] for x in data['meta']], [x["im_size"][1] for x in data['meta']]
        rgb_images = data['image'].to(device=device, dtype=weight_dtype)
        padding_masks = data['mask'].to(device=device, dtype=weight_dtype)
        gt_semseg = data['gt_semseg']
        
        bsz = rgb_images.shape[0]
        labels = torch.full((bsz,),1000).to(device)

        masks_logits_tmp = model.generate_multi_step_seg(rgb_images, labels)
        masks_logits = cube_encoder.get_logits(masks_logits_tmp.permute(0,2,3,1).contiguous()).permute(0,3,1,2)
        visimg = vis_segmask(masks_logits, args.func.db)

        ##
        if args.env.vis and not args.eval_only and batch_idx==0 and accelerator.is_main_process:
            for i in range(bsz):
                img = visimg[i].detach().float().cpu().numpy().astype(np.uint8)
                name = file_names[i].split('/')[-1].replace('.jpg',f'_seed{args.env.seed}.jpg')
                img = img[:,:,::-1]
                fold=osp.join(args.env.o,'vis')
                cv2.imwrite(f'{fold}/it_{gstep}_{name}',img)

        masks_logits = masks_logits[:,:args.func.num_class]    

        intersection_c = []
        union_c = []
        for image_idx, mask_pred_result in enumerate(masks_logits):

            mask_pred_result = crop_padding(mask_pred_result, padding_masks[image_idx])

            mask_pred_result = F.interpolate(
                mask_pred_result[None, ...].float(),  
                size=(h[image_idx], w[image_idx]),
                mode="bilinear",
                align_corners=False
            )[0]  

            panoptic_pred = torch.argmax(mask_pred_result, dim=0)
            _intersection_c, _union_c, _ = intersectionAndUnion(
                panoptic_pred,
                gt_semseg[image_idx],
                cls_num,
                ignore_index=meta_data.get('ignore_index', 255),
            )
            intersection_c.append(_intersection_c)
            union_c.append(_union_c)

        intersection_c = torch.stack(intersection_c,dim=0)
        union_c = torch.stack(union_c,dim=0)
        intersection = accelerator.gather_for_metrics(intersection_c)   # 
        union = accelerator.gather_for_metrics(union_c)
        intersection_meter.update(intersection.sum(0),intersection.shape[0]), union_meter.update(union.sum(0),union.shape[0])


        if max_iter is not None and batch_idx > max_iter:
            break

    miou = printer_miou(accelerator,intersection_meter,union_meter,map_tbl)
    return [miou.detach().cpu().item()]