import os
import os.path as osp
import torch
import torch.nn as nn

from ..models.autoencoder.base import BaseAE, fp2uint8
from ..models.conditioner.base import BaseConditioner
from ..utils.model_loader import ModelLoader
from ..diffusion.base.sampling import BaseSampler
from ..diffusion.base.training import BaseTrainer
from ..utils.no_grad import no_grad, filter_nograd_tensors
from ..utils.copy import copy_params
import copy




class PixNerdWrapped(nn.Module):

    def __init__(self,
                 vae: BaseAE,
                 conditioner: BaseConditioner,
                 denoiser: nn.Module,
                 diffusion_trainer: BaseTrainer,
                 diffusion_sampler: BaseSampler,
                 ema_tracker = None,
                 optimizer = None,
                 lr_scheduler = None,
                 eval_original_model: bool = False,
                 ):
        super().__init__()
        self.vae = vae  # 
        self.conditioner = conditioner  # 
        self.denoiser = denoiser    # 
        self.ema_denoiser = copy.deepcopy(self.denoiser)
        self.diffusion_sampler = diffusion_sampler  # 
        self.diffusion_trainer = diffusion_trainer  # 
        self.ema_tracker = ema_tracker  # 
        #  

        self.eval_original_model = eval_original_model

        self.configure_model()
        # 

    def configure_model(self) -> None:
        # 
        copy_params(src_model=self.denoiser, dst_model=self.ema_denoiser)

        # 
        no_grad(self.conditioner)
        no_grad(self.vae)

        no_grad(self.ema_denoiser)

        # 
        if os.environ.get("TORCH_COMPILE", "0") == "1":
            self.denoiser.compile()
            self.ema_denoiser.compile()


    def on_validation_start(self) -> None:
        self.ema_denoiser.to(torch.float32)

    def on_predict_start(self) -> None:
        self.ema_denoiser.to(torch.float32)

    # 
    def on_train_start(self) -> None:
        self.ema_denoiser.to(torch.float32)
        self.ema_tracker.setup_models(net=self.denoiser, ema_net=self.ema_denoiser)


    def training_step(self, batch):
        x, y, metadata = batch
        with torch.no_grad():
            x = self.vae.encode(x)
            condition, uncondition = self.conditioner(y, metadata)
        loss = self.diffusion_trainer(self.denoiser, self.ema_denoiser, self.diffusion_sampler, x, condition, uncondition, metadata)
        
        return loss

    def predict_step(self, batch, denormalize=True):
        xT, y, metadata = batch
        with torch.no_grad():
            condition, uncondition = self.conditioner(y)

        if self.eval_original_model:
            samples = self.diffusion_sampler(self.denoiser, xT, condition, uncondition)
        else:
            samples = self.diffusion_sampler(self.ema_denoiser, xT, condition, uncondition)

        samples = self.vae.decode(samples)

        if denormalize:
            samples = fp2uint8(samples)
        return samples

    def validation_step(self, batch, batch_idx):
        samples = self.predict_step(batch, batch_idx)
        return samples


    @torch.no_grad()
    def generate_multi_step_seg(self, im, y):

        with torch.no_grad():
            uncondition = self.conditioner._impl_uncondition_light(y)
        if self.eval_original_model:
            samples = self.diffusion_sampler(self.denoiser, im, uncondition, uncondition)
        else:
            samples = self.diffusion_sampler(self.ema_denoiser, im, uncondition, uncondition)
        out = self.vae.decode(samples)
        return out
    
    
    def train_multi_step_seg_proxy(self, batch, y, flowtype=None, aux=None):

        with torch.no_grad():
            uncondition = self.conditioner._impl_uncondition_light(y)

        loss = self.diffusion_trainer.multi_step_forward_proxy(self.denoiser, batch, uncondition, flowtype, aux)
        return loss
    
    
