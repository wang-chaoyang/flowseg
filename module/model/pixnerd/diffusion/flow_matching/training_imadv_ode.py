import random

import torch
import copy
import timm
import torchvision.transforms.v2.functional
from torch.nn import Parameter

from ...utils.no_grad import no_grad
from typing import Callable, Iterator, Tuple
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.transforms import Normalize
from ...diffusion.base.training import *
from ...diffusion.base.scheduling import BaseScheduler
from ...diffusion.base.sampling import BaseSampler

def inverse_sigma(alpha, sigma):
    return 1/sigma**2
def snr(alpha, sigma):
    return alpha/sigma
def minsnr(alpha, sigma, threshold=5):
    return torch.clip(alpha/sigma, min=threshold)
def maxsnr(alpha, sigma, threshold=5):
    return torch.clip(alpha/sigma, max=threshold)
def constant(alpha, sigma):
    return 1

from PIL import Image
import numpy as np

def time_shift_fn(t, timeshift=1.0):
    return t/(t+(1-t)*timeshift)

def random_crop(images, resize, crop_size):
    images = torchvision.transforms.v2.functional.resize(images, size=resize, antialias=True)
    h, w = crop_size
    h0 = random.randint(0, images.shape[2]-h)
    w0 = random.randint(0, images.shape[3]-w)
    return images[:, :, h0:h0+h, w0:w0+w]


import re
import unicodedata
def clean_filename(s):
    s = s.strip().strip('.')
    s = unicodedata.normalize('NFKD', s).encode('ASCII', 'ignore').decode('ASCII')
    illegal_chars = r'[/]'
    reserved_names = set()
    s = re.sub(illegal_chars, '_', s)
    s = re.sub(r'_{2,}', '_', s)
    s = s.lower()
    if s.upper() in reserved_names:
        s = s + '_'
    max_length = 200
    s = s[:max_length]
    if not s:
        return 'untitled'
    return s

class AdvODETrainer(BaseTrainer):
    def __init__(
            self,
            scheduler: BaseScheduler,
            loss_weight_fn:Callable=constant,
            adv_loss_weight: float=0.5,
            gan_loss_weight: float=0.5,
            im_encoder:nn.Module=None,
            adv_head:nn.Module=None,
            random_crop_size=448,
            max_image_size=512,
            *args,
            **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.scheduler = scheduler
        self.loss_weight_fn = loss_weight_fn
        self.adv_loss_weight = adv_loss_weight
        self.gan_loss_weight = gan_loss_weight
        self.im_encoder = im_encoder
        self.adv_head = adv_head

        self.real_buffer = []
        self.fake_buffer = []
        self.random_crop_size = random_crop_size
        self.max_image_size = max_image_size

        no_grad(self.im_encoder)


    def preproprocess(self, x, condition, uncondition, metadata):
        self.uncondition = uncondition
        return super().preproprocess(x, condition, uncondition, metadata)

    def _impl_trainstep(self, net, ema_net, solver, x, y, metadata=None):
        batch_size, c, height, width = x.shape
        noise = torch.randn_like(x)
        _, trajs = solver(net, noise, y, self.uncondition, return_x_trajs=True, return_v_trajs=False)

        fake_x0 = (trajs[-1]+1)/2
        fake_x0 = fake_x0.clamp(0, 1)
        prompt = metadata["prompt"]
        # filename = clean_filename(prompt[0])
        # Image.fromarray((fake_x0[0].permute(1, 2, 0).detach().cpu().float() * 255).to(torch.uint8).numpy()).save(f'{filename}.png')
        real_x0 = metadata["raw_image"]
        fake_x0 = random_crop(fake_x0, resize=self.max_image_size, crop_size=(self.random_crop_size, self.random_crop_size))
        real_x0 = random_crop(real_x0, resize=self.max_image_size, crop_size=(self.random_crop_size, self.random_crop_size))

        fake_im_features = self.im_encoder(fake_x0, resize=False)
        fake_im_features_detach = fake_im_features.detach()

        with torch.no_grad():
            real_im_features = self.im_encoder(real_x0, resize=False)
            self.real_buffer.append(real_im_features)
            self.fake_buffer.append(fake_im_features_detach)
            while len(self.real_buffer) > 10:
                self.real_buffer.pop(0)
            while len(self.fake_buffer) > 10:
                self.fake_buffer.pop(0)

        real_features_gan = torch.cat(self.real_buffer, dim=0)
        fake_features_gan = torch.cat(self.fake_buffer, dim=0)
        real_score_gan = self.adv_head(real_features_gan)
        fake_score_gan = self.adv_head(fake_features_gan)

        fake_score_adv = self.adv_head(fake_im_features)
        fake_score_detach_adv = self.adv_head(fake_im_features_detach)


        loss_gan = -torch.log(1 - fake_score_gan).mean() - torch.log(real_score_gan).mean()
        acc_real = (real_score_gan > 0.5).float()
        acc_fake = (fake_score_gan < 0.5).float()
        loss_adv = -torch.log(fake_score_adv)
        loss_adv_hack = torch.log(fake_score_detach_adv)



        out = dict(
            adv_loss=loss_adv.mean(),
            gan_loss=loss_gan.mean(),
            acc_real=acc_real.mean(),
            acc_fake=acc_fake.mean(),
            loss=self.adv_loss_weight*(loss_adv.mean() + loss_adv_hack.mean())+self.gan_loss_weight*loss_gan.mean(),
        )
        return out

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        self.adv_head.state_dict(
            destination=destination,
            prefix=prefix + "adv_head.",
            keep_vars=keep_vars)

