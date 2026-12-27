import sys
sys.path.append('.')
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from accelerate.logging import get_logger
from accelerate.utils import gather_object

from tqdm import tqdm
from omegaconf import OmegaConf
from module.data.load_dataset import pr_val_dataloader, pr_train_dataloader
from module.data.hook import resume_state, record_pq, save_normal, loadweight, save_best
from module.utils.builder import build_env, build_optim

from module.model.pixnerd.utils.builder import build_model
from module.model.pixnerd.utils.val_func import val
from module.model.pixnerd.utils.hook import register_hook, set_train_mode, set_eval_mode
from module.utils.mathtool import *
from module.utils.mathtool_utils import prepare_mask_cone

import warnings
warnings.simplefilter(action="ignore", category=FutureWarning)

logger = get_logger(__name__)


def train_func(batch, model, device, weight_dtype, kparams):

    rgb_images = batch['image'].to(dtype=weight_dtype, device=device)
   
    bsz = rgb_images.shape[0]
    p = args.func.mode.split('+')
    labels = torch.full((bsz,),1000).to(device)
    
    _md = p[0]
    batch['image_semseg'] = prepare_mask_cone(
        batch['mask_semseg'], args.func.num_class, kparams[_md], args.get(_md, {}),
        ignore_idx=batch['meta'][0].get('ignore_index', 255), kplus=kparams['kplus'])
    aux = dict(name=_md, spm=kparams[_md])
    loss = model.train_multi_step_seg_proxy(batch, labels, p[2], aux=aux)
    
    return loss



@torch.no_grad()
def update_ema(ema_model, model, decay):
    ema_params = dict(ema_model.named_parameters())
    model_params = dict(model.named_parameters())

    for k, param in model_params.items():
        if not param.requires_grad:
            continue
        ema_params[k].mul_(decay).add_(param, alpha=1.0 - decay)



def main(args):

    train_dataloader = pr_train_dataloader(args)
    val_dataloader = pr_val_dataloader(args)
   
    accelerator, weight_dtype = build_env(args, logger)
    model = build_model(args.model, accelerator, weight_dtype)
    optimizer, lr_scheduler = build_optim(args, model, accelerator)

    model, optimizer, train_dataloader, lr_scheduler, val_dataloader = accelerator.prepare(
            model, optimizer, train_dataloader, lr_scheduler, val_dataloader)
    
    register_hook(accelerator)

    use_kplus = args.func.get('kplus', False)
    num_class = args.func.num_class + 1 if use_kplus else args.func.num_class
    cube_save_path = os.path.join(args.env.o, 'cube_codebook.pt')
    cube_init_mode = args.cube.get('init', 'quasi')
    cube_seed = args.cube.get('seed', None)
    cube_codebook_path = args.cube.get('codebook', None)
    cube_metadata = dict(func_num_class=int(args.func.num_class), kplus=bool(use_kplus))
    if accelerator.is_main_process:
        FlowCubeEncoder(
            K=num_class,
            noise_mode=args.cube.mode,
            temp=args.cube.temp,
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
        noise_mode=args.cube.mode,
        temp=args.cube.temp,
        device=accelerator.device,
        init_mode=cube_init_mode,
        seed=cube_seed,
        save_path=cube_save_path,
        save=False,
        metadata=cube_metadata,
        codebook_path=cube_codebook_path,
    )
    
    init_params = dict(cube=cube_encoder, kplus=use_kplus)

    overrode_max_train_steps = False
    upd_per_ep = math.ceil(len(train_dataloader) / args.env.grad_accu)
    if overrode_max_train_steps:
        args.env.its = args.env.eps * upd_per_ep
    args.env.eps = math.ceil(args.env.its / upd_per_ep)

    
    if accelerator.is_main_process:
        accelerator.init_trackers("model")

    gstep = 0
    f_ep = 0
    resume_step = 0

    # 
    model.conditioner._impl_uncondition_light([0])

    if args.env.onlyw:
        loadweight(model, args)
    else:
        f_ep, resume_step, gstep = resume_state(accelerator,args,upd_per_ep, strict=False)
    torch.cuda.empty_cache()
    progress_bar = tqdm(range(gstep, args.env.its), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")
    device = accelerator.device


    if args.eval_only:
        accelerator.print('only val...')
        set_eval_mode(model)
        val(
            accelerator,
            args,
            model,
            val_dataloader,
            weight_dtype,
            max_iter=args.env.quickval,
            )
    else:
        
        for epoch in range(f_ep, args.env.eps):
            train_loss = 0.0
            for step, batch in enumerate(train_dataloader):
                set_train_mode(model)  
                if args.resume and epoch == f_ep and step < resume_step:
                    if step % args.env.grad_accu == 0:
                        progress_bar.update(1)
                    continue

                with accelerator.accumulate(model):
                    
                    all_loss = train_func(batch, model, device, weight_dtype, init_params)
                    loss = all_loss['loss']
                    avg_loss = accelerator.gather(loss.repeat(args.train.batch_size)).mean()
                    train_loss += avg_loss.item() / args.env.grad_accu

                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        para_norm = accelerator.clip_grad_norm_(model.parameters(), args.env.max_grad_norm)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                if accelerator.sync_gradients:
                    update_ema(
                        accelerator.unwrap_model(model).ema_denoiser,
                        accelerator.unwrap_model(model).denoiser,
                        decay=args.model.ema_tracker.init_args.decay,
                    )


                    progress_bar.update(1)
                    gstep += 1
                    if gstep % args.env.log_its == 0:
                        accelerator.log({"train_loss": train_loss,
                                        "norm": para_norm.item() if isinstance(para_norm,torch.Tensor) else para_norm,
                                        "lr": lr_scheduler.get_last_lr()[0]
                                        }, step=gstep)
                        for k in all_loss.keys():
                            v = all_loss[k]
                            v = v.detach().cpu().item() if isinstance(v,torch.Tensor) else v
                            accelerator.log({k:v}, step=gstep)
                    train_loss = 0.0

                    if gstep % args.env.sv_its == 0:
                        save_normal(accelerator,args,logger,gstep)

                    logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
                    progress_bar.set_postfix(**logs)

                    if args.env.val_iter > 0 and gstep % args.env.val_iter == 0:
                        set_eval_mode(model)
                        accelerator.print(f'val at step: {gstep}')

                        tmpv = val(
                                accelerator,
                                args,
                                model,
                                val_dataloader,
                                weight_dtype,
                                max_iter=args.env.quickval,
                                gstep=gstep
                                )
                        value = gather_object(tmpv)
                        accelerator.wait_for_everyone()
                        value = max(value)
                        save_best(accelerator,args,logger,gstep,value,model)
                        record_pq(accelerator,args,gstep,value)
            
                if gstep >= args.env.its:
                    break


        accelerator.end_training()


if __name__ == "__main__":
    cfg_paths = []
    cli_args = []

    for a in sys.argv[1:]:
        if a.endswith(".yaml"):
            cfg_paths.append(a)
        else:
            cli_args.append(a)

    cfgs = [OmegaConf.load(p) for p in cfg_paths]
    args = OmegaConf.merge(*cfgs, OmegaConf.from_cli(cli_args))
    main(args)

