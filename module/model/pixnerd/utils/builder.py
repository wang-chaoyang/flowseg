import os
import os.path as osp
import torch
import torch.nn as nn
from accelerate import Accelerator

from ..models.autoencoder.pixel import PixelAE
from ..models.transformer.pixnerd_c2i import PixNerDiT as PixNerDiT_C2I
from ..models.transformer.pixnerd_t2i import PixNerDiT as PixNerDiT_T2I
from ..models.conditioner.class_label import LabelConditioner
from ..models.conditioner.qwen3_text_encoder import Qwen3TextEncoder
from ..diffusion.flow_matching.training_repa import REPATrainer
from ..utils.engine import PixNerdWrapped
from ..models.encoder import DINOv2

from ..diffusion.flow_matching.scheduling import LinearScheduler
from ..diffusion.flow_matching.sampling import EulerSampler
from ..diffusion.flow_matching.adam_sampling import AdamLMSampler


def build_vae(args, accelerator:Accelerator=None, weight_dtype=None):

    vae = PixelAE(**args.init_args)
    return vae


def build_conditioner(args, accelerator:Accelerator=None, weight_dtype=None):

    if 'LabelConditioner' in args.class_path:
        conditioner_type = LabelConditioner
    elif 'Qwen3TextEncoder' in args.class_path:
        conditioner_type = Qwen3TextEncoder
    else:
        raise NotImplementedError()
    
    conditioner = conditioner_type(**args.init_args)
    return conditioner


def build_denoiser(args, accelerator:Accelerator=None, weight_dtype=None):

    if 'pixnerd_t2i' in args.class_path:
        denoiser_type = PixNerDiT_T2I
    elif 'pixnerd_c2i' in args.class_path:
        denoiser_type = PixNerDiT_C2I
    else:
        raise NotImplementedError()

    init_args = dict(args.init_args)    
    init_args.pop("aux_in_channels", None)  
    init_args.pop("flowmode", None)

    denoiser = denoiser_type(**init_args)

    return denoiser


def build_diffusion_trainer(args, accelerator:Accelerator=None, weight_dtype=None):

   
    init_args = dict(args.init_args)    
    init_args.pop("encoder", None)        
    encoder = DINOv2(**args.init_args.encoder.init_args)
    init_args.pop("scheduler", None)
    scheduler = LinearScheduler()
    fm = init_args.pop("flowmode", None).split('+')
    diffusion_trainer = REPATrainer(
        encoder=encoder,
        scheduler=scheduler,
        predtype=fm[1],
        **init_args
    )
    return diffusion_trainer

def build_diffusion_sampler(args, accelerator:Accelerator=None, weight_dtype=None):
    
    if args.class_type == 'euler':
        class_type = EulerSampler
    elif args.class_type == 'adam_lms':
        class_type = AdamLMSampler
    else:
        raise NotImplementedError()
    
    init_args = dict(args.init_args)    
    init_args.pop("scheduler", None)
    scheduler = LinearScheduler()
    fm = init_args.pop("flowmode", None).split('+')

    diffusion_sampler = class_type(scheduler=scheduler, predtype=fm[1], **init_args)
    return diffusion_sampler

def load_weight(model, ckpt, accelerator: Accelerator, skip_substrs=None):

    skip_substrs = skip_substrs or []
    model_sd = model.state_dict()
    filtered_ckpt = {}
    shape_mismatch = []

    for k, v in ckpt.items():
        if k not in model_sd:
            continue
        if any(s in k for s in skip_substrs):
            continue
        if v.shape != model_sd[k].shape:
            shape_mismatch.append(
                (k, tuple(v.shape), tuple(model_sd[k].shape))
            )
            continue
        filtered_ckpt[k] = v

    msg = model.load_state_dict(filtered_ckpt, strict=False)

    accelerator.print("\n===== Checkpoint Load Report =====")

    accelerator.print(f"[Missing keys] ({len(msg.missing_keys)})")
    for k in msg.missing_keys:
        accelerator.print("  ", k)

    accelerator.print(f"[Unexpected keys] ({len(msg.unexpected_keys)})")
    for k in msg.unexpected_keys:
        accelerator.print("  ", k)

    accelerator.print(f"[Shape mismatch skipped] ({len(shape_mismatch)})")
    for k, ckpt_shape, model_shape in shape_mismatch:
        accelerator.print(f"  {k}: ckpt {ckpt_shape} -> model {model_shape}")

    accelerator.print("=================================\n")



def build_model(args, accelerator:Accelerator, weight_dtype):

    vae = build_vae(args.vae)
    denoiser = build_denoiser(args.denoiser)
    conditioner = build_conditioner(args.conditioner)
    diffusion_trainer = build_diffusion_trainer(args.diffusion_trainer)
    diffusion_sampler = build_diffusion_sampler(args.diffusion_sampler)
    model = PixNerdWrapped(
        vae=vae,
        conditioner=conditioner,
        denoiser=denoiser,
        diffusion_trainer=diffusion_trainer,
        diffusion_sampler=diffusion_sampler
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    accelerator.print("Number of trainable parameters: {:.6f}M".format(n_params / 1e6))

    if osp.exists(args.ptr):
        if args.ptr.endswith('_model_states.pt'):  
            ckpt = torch.load(args.ptr, map_location='cpu')["module"]
        else:   
            ckpt = torch.load(args.ptr, map_location='cpu')["state_dict"]
        skip = ['final_layer.'] if args.get('fresh_head', False) else None
        load_weight(model, ckpt, accelerator, skip_substrs=skip)
    
    model.to(accelerator.device, dtype=weight_dtype)

    return model
