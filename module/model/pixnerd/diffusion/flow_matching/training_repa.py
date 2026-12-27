import torch
import copy
import timm
from torch.nn import Parameter
import torch.nn.functional as F

from ...utils.no_grad import no_grad
from typing import Callable, Iterator, Tuple
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.transforms import Normalize
from ...diffusion.base.training import *
from ...diffusion.base.scheduling import BaseScheduler
import copy
from module.data.utils import safe_onehot
from ...utils.hook import velocity, estimate_z0_z1
from module.utils.nn import append_dims


EPS = 1e-8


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


def time_shift_fn(t, timeshift=1.0):
    return t/(t+(1-t)*timeshift)




class REPATrainer(BaseTrainer):
    def __init__(
            self,
            scheduler: BaseScheduler,
            loss_weight_fn:Callable=constant,
            feat_loss_weight: float=0.5,
            lognorm_t=False,
            timeshift=1.0,
            encoder:nn.Module=None,
            align_layer=8,
            proj_denoiser_dim=256,
            proj_hidden_dim=256,
            proj_encoder_dim=256,
            predtype='v',

            *args,
            **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.lognorm_t = lognorm_t
        self.scheduler = scheduler
        self.timeshift = timeshift
        self.loss_weight_fn = loss_weight_fn
        self.feat_loss_weight = feat_loss_weight
        self.align_layer = align_layer
        self.encoder = encoder
        self.predtype = predtype

        no_grad(self.encoder)

        self.proj = nn.Sequential(
            nn.Sequential(
                nn.Linear(proj_denoiser_dim, proj_hidden_dim),
                nn.SiLU(),
                nn.Linear(proj_hidden_dim, proj_hidden_dim),
                nn.SiLU(),
                nn.Linear(proj_hidden_dim, proj_encoder_dim),
            )
        )

    def _impl_trainstep(self, net, ema_net, solver, x, y, metadata=None):
        raw_images = metadata["raw_image"]
        batch_size, c, height, width = x.shape
        if self.lognorm_t:
            base_t = torch.randn((batch_size), device=x.device, dtype=torch.float32).sigmoid()
        else:
            base_t = torch.rand((batch_size), device=x.device, dtype=torch.float32)
        t = time_shift_fn(base_t, self.timeshift) #.to(x.dtype)
        noise = torch.randn_like(x)
        alpha = self.scheduler.alpha(t)
        dalpha = self.scheduler.dalpha(t)
        sigma = self.scheduler.sigma(t)
        dsigma = self.scheduler.dsigma(t)

        x_t = alpha * x + noise * sigma
        v_t = dalpha * x + dsigma * noise

        src_feature = []
        def forward_hook(net, input, output):
            feature = output
            if isinstance(feature, tuple):
                feature = feature[0] # mmdit
            src_feature.append(feature)
        if getattr(net, "encoder", None) is not None:
            handle = net.encoder.blocks[self.align_layer - 1].register_forward_hook(forward_hook)
        else:
            handle = net.blocks[self.align_layer - 1].register_forward_hook(forward_hook)

        out = net(x_t, t, y)
        src_feature = self.proj(src_feature[0])
        handle.remove()

        with torch.no_grad():
            dst_feature = self.encoder(raw_images)
        if dst_feature.shape[1] != src_feature.shape[1]:
            src_feature = src_feature[:, :dst_feature.shape[1]]


        cos_sim = torch.nn.functional.cosine_similarity(src_feature, dst_feature, dim=-1)
        cos_loss = 1 - cos_sim

        weight = self.loss_weight_fn(alpha, sigma)
        fm_loss = weight*(out - v_t)**2
        out = dict(
            fm_loss=fm_loss.mean(),
            cos_loss=cos_loss.mean(),
            loss=fm_loss.mean() + self.feat_loss_weight*cos_loss.mean(),
        )

        return out


    def _compose_z0z1(self, x, im, t, alpha, sigma, flowtype):
 
        x_t = alpha * x + im * sigma
        
        return x_t, im, x_t, x - im

    def _preprocess(self, batch, flowtype):

        raw_images = batch['image'].add(1).div(2)
        im = batch['image']
        x = batch['image_semseg']

        batch_size, c, height, width = x.shape
        if self.lognorm_t:
            base_t = torch.randn((batch_size), device=x.device, dtype=torch.float32).sigmoid()  
        else:
            base_t = torch.rand((batch_size), device=x.device, dtype=torch.float32)
        t = time_shift_fn(base_t, self.timeshift) #.to(x.dtype)
        
        alpha = self.scheduler.alpha(t)
        dalpha = self.scheduler.dalpha(t)
        sigma = self.scheduler.sigma(t)
        dsigma = self.scheduler.dsigma(t)

        x_t, z0, z_t, v_t = self._compose_z0z1(x, im, t, alpha, sigma, flowtype)
        
        return x_t, z0, z_t, v_t, t, raw_images, alpha, sigma, dalpha, dsigma


    @torch.no_grad()
    def _estimate_lsnll_grad(self, e, labels, spm_encoder, ignore_index, chunk_size):
        if chunk_size <= 0:
            raise ValueError(f'chunk_size must be positive, got {chunk_size}')
        pixels = e.reshape(-1, 3)
        labels = labels.reshape(-1)
        invalid = (labels < 0) | ((labels >= spm_encoder.K) & (labels != ignore_index))
        if invalid.any():
            raise ValueError(f'Invalid proxy label: {labels[invalid][0].item()}')
        codebook = spm_encoder.codebook
        output = torch.empty(
            pixels.shape, device=pixels.device, dtype=torch.float32, requires_grad=False
        )
        scale = 2.0 / spm_encoder.temp
        for start in range(0, pixels.shape[0], chunk_size):
            stop = min(start + chunk_size, pixels.shape[0])
            chunk = pixels[start:stop].float()
            distances = spm_encoder.get_dist_square(
                chunk.view(1, -1, 1, 3)
            ).view(-1, spm_encoder.K)
            probabilities = F.softmax(
                -torch.log(distances + EPS) / spm_encoder.temp, dim=-1
            )
            
            target = labels[start:stop]
            target = target.masked_fill(target == ignore_index, 0)
            tk = F.one_hot(target, spm_encoder.K).float()

            diff = chunk[:, None, :] - codebook[None, :, :]
            grad = (tk - probabilities)[..., None] * diff / (distances[..., None] + EPS)
            output[start:stop] = scale * grad.sum(dim=1)
            
        return output.reshape_as(e)

    def _estimate_grad(self, e, spm_encoder, v_t, out_v, t, valid, ignore_index, labels=None):

        grad = self._estimate_lsnll_grad(e, labels, spm_encoder, ignore_index, 16384)
        tilde_e = v_t - grad
        fm_loss = 0.5 * ((out_v - tilde_e.detach())**2).sum(dim=-1)
        fm_loss = (fm_loss*valid).sum(dim=(1,2)) / (valid.sum(dim=(1,2))+EPS)

        return fm_loss, grad

    def multi_step_forward_proxy(self, net, batch, y, flowtype, aux=None):
        
        x_t, z0, z_t, v_t, t, raw_images, alpha, sigma, dalpha, dsigma = self._preprocess(batch, flowtype)

        src_feature = []
        def forward_hook(net, input, output):
            feature = output
            if isinstance(feature, tuple):
                feature = feature[0] 
            src_feature.append(feature)

        if self.feat_loss_weight > 0:  
            if getattr(net, "encoder", None) is not None:
                handle = net.encoder.blocks[self.align_layer - 1].register_forward_hook(forward_hook)
            else:
                handle = net.blocks[self.align_layer - 1].register_forward_hook(forward_hook)

        out = net(x_t, t, y)

        out_v = out

        if self.feat_loss_weight == 0:  
            cos_loss = torch.zeros_like(out)    
        else:
            src_feature = self.proj(src_feature[0])
            handle.remove()

            with torch.no_grad():
                dst_feature = self.encoder(raw_images)
            if dst_feature.shape[1] != src_feature.shape[1]:
                src_feature = src_feature[:, :dst_feature.shape[1]]

            cos_sim = torch.nn.functional.cosine_similarity(src_feature, dst_feature, dim=-1)
            cos_loss = 1 - cos_sim
        
        assert aux is not None
        assert isinstance(aux, dict) and aux.get('name', None) in ['cube']  
        
        spm_encoder = aux['spm']
        z0_est, z1_est = estimate_z0_z1(z_t, out, t, self.predtype)

        e = z1_est.permute(0,2,3,1)
        out_v = out_v.permute(0,2,3,1)
        v_t = v_t.permute(0,2,3,1)
        
        ignore_index = batch['meta'][0].get('ignore_index', 255)
        labels = batch['mask_semseg']
        valid = labels != ignore_index

        fm_loss, _, = self._estimate_grad(
            e, spm_encoder, v_t, out_v, t, valid, ignore_index, labels=labels
        )

        out = dict(
            fm_loss=fm_loss.mean(),
            cos_loss=cos_loss.mean(),
            loss=fm_loss.mean() + self.feat_loss_weight*cos_loss.mean(),
        )

        return out
    
    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        self.proj.state_dict(
            destination=destination,
            prefix=prefix + "proj.",
            keep_vars=keep_vars)

