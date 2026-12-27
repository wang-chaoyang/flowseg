import os
import torch
from accelerate import Accelerator, DistributedType


def velocity(x, e, z, t, predtype='v'):
    T_EPS = 5e-2    
    t = t.view(-1, *([1] * (x.ndim - 1)))
    if predtype == 'x0':
        v = (x - z) / (1 - t).clamp_min(T_EPS)
    elif predtype == 'v':
        v = x - e
    else:
        raise NotImplementedError()
    return v


def estimate_z0_z1(z_t, out, t, predtype='v'):

    T_EPS = 5e-2    

    t = t.view(-1, *([1] * (z_t.ndim - 1)))
    if predtype == 'v':
        v = out
        z0_est = z_t - t * v
        z1_est = z_t + (1 - t) * v
        
    elif predtype == 'x0':
        z1_est = out
        z0_est = (z_t - t * z1_est) / (1 - t).clamp_min(T_EPS)
        
    else:
        raise NotImplementedError(f"Unknown predtype: {predtype}")

    return z0_est, z1_est


def get_model_save_keys(model):
    model_sv_keys = set()
    for k, v in model.named_parameters():
        prefix = k.split('.')[0]
        if prefix in ['denoiser', 'ema_denoiser']:
            model_sv_keys.add(k)
        elif prefix == 'diffusion_trainer' and v.requires_grad:
            model_sv_keys.add(k)
    return model_sv_keys


def save_model_hook(models, weights, output_dir):

    assert len(models) == 1
    model = models[0]

    model_sv_keys = get_model_save_keys(model)

    state_dict = model.state_dict()
    filtered_state_dict = {
        k: v.cpu()
        for k, v in state_dict.items()
        if k in model_sv_keys
    }

    save_path = os.path.join(output_dir, "model_filtered.pt")
    torch.save(filtered_state_dict, save_path)
    torch.save({},os.path.join(output_dir, "pytorch_model.bin"))

    weights.clear()




def load_model_hook(models, input_dir):
    assert len(models) == 1
    model = models[0]

    ckpt_path = os.path.join(input_dir, "model_filtered.pt")
    if not os.path.exists(ckpt_path):
        print(f"[load hook] No checkpoint found at {ckpt_path}")
        return

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_state = model.state_dict()

    loaded_keys = []
    skipped_keys = []

    loadable_state = {}
    for k, v in ckpt.items():
        if k not in model_state:
            skipped_keys.append((k, "not in model"))
            continue
        if model_state[k].shape != v.shape:
            skipped_keys.append((k, f"shape mismatch {v.shape} vs {model_state[k].shape}"))
            continue
        loadable_state[k] = v
        loaded_keys.append(k)

    msg = model.load_state_dict(loadable_state, strict=False)

    print(
        f"[load hook] loaded {len(loaded_keys)} keys, "
        f"skipped {len(skipped_keys)} keys"
    )

    if skipped_keys:
        print("[load hook] skipped keys:")
        for k, reason in skipped_keys:
            print(f"  - {k}: {reason}")


def register_hook(accelerator: Accelerator):
    if accelerator.distributed_type == DistributedType.DEEPSPEED:
        accelerator.print('As DEEPSPEED is used, you cannot register LOAD MODEL HOOK, because in accelerator.load_state an empty model set is returned to hook func')
    else:
        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)


def set_train_mode(model):
    model.train()
    model.vae.eval()
    model.conditioner.eval()
    model.ema_denoiser.eval()
    model.diffusion_trainer.encoder.eval()






def set_eval_mode(model):
    model.eval()