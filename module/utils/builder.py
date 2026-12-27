import os
import os.path as osp
import torch
import torch.nn as nn
from pathlib import Path
from accelerate.utils import ProjectConfiguration, set_seed, DeepSpeedPlugin, gather_object
from accelerate import Accelerator
import logging
import transformers
import diffusers
from omegaconf import OmegaConf
from diffusers.optimization import get_scheduler
import datetime
from pathlib import Path


def build_env(args, logger):
    logging_dir = Path(args.env.o, args.env.log)
    accelerator_project_config = ProjectConfiguration(project_dir=args.env.o, logging_dir=logging_dir)
    deepspeed_plugin = DeepSpeedPlugin(zero_stage=2, gradient_accumulation_steps=args.env.grad_accu)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.env.grad_accu,
        mixed_precision=args.env.mp,    
        log_with=args.env.report_to if not args.eval_only else None,
        project_config=accelerator_project_config,
        deepspeed_plugin=deepspeed_plugin if args.env.dpsd else None
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if args.env.seed is not None:
        set_seed(args.env.seed)

    args.train.gpus = accelerator.num_processes
    args.train.ttl_batch = accelerator.num_processes*args.train.batch_size*args.env.grad_accu
    if accelerator.is_main_process:
        if args.env.o is not None:
            folder = 'test' if args.eval_only else 'vis'
            mode = 'eval' if args.eval_only else 'train'
            now = datetime.datetime.now().strftime("%m%d-%H%M%S")
            os.makedirs(osp.join(args.env.o,folder), exist_ok=True)
            OmegaConf.save(args,osp.join(args.env.o,f'config-{now}-{mode}.yaml'))
    
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    if args.env.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.env.scale_lr:
        args.optim.lr = (
            args.optim.lr * args.env.grad_accu * args.train.bs * accelerator.num_processes
        )

    return accelerator, weight_dtype



def build_optim(args, model, accelerator):
    assert args.optim.n=='adamw'
    optimizer_class = torch.optim.AdamW  
    optimizer = optimizer_class(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.optim.lr,
        betas=(args.optim.beta1, args.optim.beta2),
        weight_decay=args.optim.wd,
        eps=args.optim.eps,
    )

    assert args.env.its is not None
    lr_ratio = accelerator.num_processes    
    lr_scheduler = get_scheduler(
        args.lr_sch.n,
        optimizer=optimizer,
        num_warmup_steps=args.lr_sch.warm * lr_ratio,
        num_training_steps=args.env.its * lr_ratio,
    )

    return optimizer, lr_scheduler

