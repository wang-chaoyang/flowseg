import os
import os.path as osp
from accelerate import Accelerator,DistributedType
import shutil
import torch
import torch.nn as nn
import warnings
import time
import errno

def safe_rmtree(path, max_retry=5, sleep_sec=1.0, logger=None):

    for i in range(max_retry):
        try:
            shutil.rmtree(path)
            if logger:
                logger.info(f"Successfully removed {path}")
            return True
        except OSError as e:
            if e.errno in (errno.ENOTEMPTY, errno.EBUSY):
                if logger:
                    logger.warning(
                        f"Failed to remove {path} (try {i+1}/{max_retry}), retrying..."
                    )
                time.sleep(sleep_sec)
            else:
                
                raise
    if logger:
        logger.error(f"Giving up removing {path}, skip it.")
    return False


def io_cooldown(sec=1.0):
    time.sleep(sec)



def save_normal(accelerator: Accelerator, args, logger, global_step):
    accelerator.wait_for_everyone()

    save_path = None
    if accelerator.is_main_process or accelerator.distributed_type == DistributedType.DEEPSPEED:
        save_path = os.path.join(args.env.o, f"checkpoint-{global_step}")
        accelerator.save_state(save_path)
        logger.info(f"Saved state to {save_path}")

    accelerator.wait_for_everyone()

    if accelerator.is_main_process and args.env.ckpt_num is not None:
        io_cooldown(1.0)

        checkpoints = [
            d for d in os.listdir(args.env.o)
            if d.startswith("checkpoint-")
        ]
        checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

        if len(checkpoints) > args.env.ckpt_num:
            num_to_remove = len(checkpoints) - args.env.ckpt_num
            removing_checkpoints = checkpoints[:num_to_remove]

            logger.info(
                f"{len(checkpoints)} checkpoints exist, removing {len(removing_checkpoints)}"
            )

            for ckpt in removing_checkpoints:
                ckpt_path = os.path.join(args.env.o, ckpt)
                safe_rmtree(ckpt_path, logger=logger)

    return save_path



def resume_state(accelerator:Accelerator,args,upd_per_ep,strict=True):

    first_epoch = 0
    resume_step = 0
    global_step = 0
    if args.resume:
        if args.resume != "latest":
            path = os.path.basename(args.resume)
        else:
            dirs = os.listdir(args.env.o)
            dirsb = [d for d in dirs if d.startswith("best")]
            assert len(dirsb)<=1
            if len(dirsb)==0:
                dirs = [d for d in dirs if d.startswith("checkpoint")]
                dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            else:
                dirs = dirsb
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume}' does not exist. Starting a new training run."
            )
            args.resume = None
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            global_step = int(path.split("-")[1])
            resume_global_step = global_step * args.env.grad_accu
            first_epoch = global_step // upd_per_ep
            resume_step = resume_global_step % (upd_per_ep * args.env.grad_accu)
            if accelerator.distributed_type == DistributedType.DEEPSPEED:
                load_args = dict(load_module_strict=strict)
            else:
                load_args = dict(strict=strict)
            accelerator.load_state(os.path.join(args.env.o, path), **load_args)
    return first_epoch, resume_step, global_step


def loadweight(transformer:nn.Module, args):
    if isinstance(args.env.onlyw,str) and osp.isdir(args.env.onlyw):
        loaddir = args.env.onlyw
    else:
        loaddir = args.env.o
    print(f'----------------------\nWarning! overwrite pretrained weight from: {loaddir}\n--------------------\n')
    dirs = os.listdir(loaddir)
    dirsb = [d for d in dirs if d.startswith("best")]
    assert len(dirsb)<=1
    if len(dirsb)==0:
        dirs = [d for d in dirs if d.startswith("checkpoint")]
        dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
    else:
        dirs = dirsb
    path = dirs[-1] if len(dirs) > 0 else None

    if path is not None:
        loadpath = osp.join(loaddir,path)
        print(f'load ckpt from {loadpath}')
        state_dict = torch.load(osp.join(loaddir,path,'pytorch_model/mp_rank_00_model_states.pt'))['module']
        if hasattr(transformer,'module'):
            transformer.module.load_state_dict(state_dict,strict=True)
        else:
            transformer.load_state_dict(state_dict['module'],strict=True)
    

def save_best(accelerator: Accelerator, args, logger, global_step, value, model,):

    accelerator.wait_for_everyone()

    save_path = None
    if accelerator.is_main_process or accelerator.distributed_type == DistributedType.DEEPSPEED:
        save_path = os.path.join(args.env.o, f"best-{global_step}-{value}")
        if not args.env.splsave:
            accelerator.save_state(save_path)
        logger.info(f"Saved state to {save_path}")

    accelerator.wait_for_everyone()

    if accelerator.is_main_process and args.env.splsave:
        os.makedirs(save_path, exist_ok=True)
        try:
            state_dict = model.module.state_dict()
        except AttributeError:
            warnings.warn(
                "Cannot detect model.module, saving model.state_dict() instead"
            )
            state_dict = model.state_dict()

        torch.save(state_dict, os.path.join(save_path, "model.pt"))

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        io_cooldown(1.0)

        checkpoints = [
            d for d in os.listdir(args.env.o)
            if d.startswith("best-")
        ]

        if len(checkpoints) > 1:
            checkpoints = sorted(
                checkpoints,
                key=lambda x: float(x.split("-")[2])
            )

            removing_checkpoints = checkpoints[:-1]

            logger.info(
                f"{len(checkpoints)} best checkpoints exist, "
                f"removing {len(removing_checkpoints)}"
            )

            for ckpt in removing_checkpoints:
                ckpt_path = os.path.join(args.env.o, ckpt)
                logger.info(f"Removing checkpoint: {ckpt}")
                safe_rmtree(ckpt_path, logger=logger)

    return save_path




def record_pq(accelerator:Accelerator,args,global_step,value):
    if accelerator.is_main_process:
        save_path = os.path.join(args.env.o, f"recorder.txt")
        with open(save_path,'a') as f:
            f.write(f'step:{global_step}, value:{value}\n')

