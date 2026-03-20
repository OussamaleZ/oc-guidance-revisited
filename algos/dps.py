# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from utils import register_module
from models.classifier_guidance_model import ClassifierGuidanceModel
from utils.degredations import build_degredation_model
from .ddim import DDIM
import matplotlib.pyplot as plt
import os


@register_module(category="algo", name="dps")
class DPS(DDIM):
    def __init__(self, model: ClassifierGuidanceModel, cfg: DictConfig):
        self.model = model
        self.diffusion = model.diffusion
        self.H = build_degredation_model(cfg)
        self.cfg = cfg
        self.awd = cfg.algo.awd
        self.cond_awd = cfg.algo.cond_awd
        self.mcg = cfg.algo.mcg
        self.grad_term_weight = cfg.algo.grad_term_weight
        self.eta = cfg.algo.eta
        self.original = cfg.algo.original

    def sample(self, x, y, ts, **kwargs):

        y_0 = kwargs["y_0"]
        n = x.size(0)
        H = self.H

        x = self.initialize(x, y, ts, y_0=y_0)
        ss = [-1] + list(ts[:-1])
        xt_s = [x.cpu()]
        x0_s = []

        xt = x
        for ti, si in zip(reversed(ts), reversed(ss)):
            t = torch.ones(n).to(x.device).long() * ti
            s = torch.ones(n).to(x.device).long() * si
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            alpha_s = self.diffusion.alpha(s).view(-1, 1, 1, 1)
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()
            xt = xt.clone().to("cuda").requires_grad_(True)

            if self.cond_awd:
                scale = alpha_s.sqrt() / (
                    alpha_s.sqrt() - c2 * alpha_t.sqrt() / (1 - alpha_t).sqrt()
                )
                scale = scale.view(-1)[0].item()
            else:
                scale = 1.0

            et = self.model(xt, y, t, scale=scale)
            x0_pred = self.diffusion.predict_x_from_eps(xt, et, t)
            mat_norm = (
                ((y_0 - H.H(x0_pred)).reshape(n, -1) ** 2).sum(dim=1).sqrt().detach()
            )
            mat = ((y_0 - H.H(x0_pred)).reshape(n, -1) ** 2).sum()

            grad_term = torch.autograd.grad(mat, xt, retain_graph=True)[0]

            if self.original:
                coeff = self.grad_term_weight / mat_norm.reshape(-1, 1, 1, 1)
            else:
                coeff = (
                    alpha_s.sqrt() * alpha_t.sqrt()
                )  # - c2 * alpha_t.sqrt() / (1 - alpha_t).sqrt()

            grad_term = grad_term.detach()
            xs = (
                alpha_s.sqrt() * x0_pred.detach()
                + c1 * torch.randn_like(xt)
                + c2 * et.detach()
                - grad_term * coeff
            )
            xt = xs

        xt_s.append(xs.detach().cpu())
        x0_s.append(x0_pred.detach().cpu())
        return list(reversed(xt_s)), list(reversed(x0_s))

    def initialize(self, x, y, ts, **kwargs):
        y_0 = kwargs["y_0"]
        H = self.H
        n = x.size(0)
        x_0 = H.H_pinv(y_0).view(*x.size()).detach()
        ti = ts[-1]
        t = torch.ones(n).to(x.device).long() * ti
        alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
        return alpha_t.sqrt() * x_0 + (1 - alpha_t).sqrt() * torch.randn_like(x_0)


@register_module(category="algo", name="dps_latent")
class DPSLatent(DPS):
    """DPS with gradient computed in UNet bottleneck space.

    Standard DPS: grad = d/d(x_t) ||y - A*x0_hat(x_t)||^2
    Latent DPS:   grad_h = d/d(h_t) ||y - A*x0_hat(h_t)||^2

    The encoder runs with no_grad (detached). The gradient flows only
    through the decoder, which is much shorter (~12 blocks vs full UNet).
    The bottleneck gradient is then projected back to pixel space via one
    additional decoder pass with the perturbed h.
    """

    def sample(self, x, y, ts, **kwargs):
        y_0 = kwargs["y_0"]
        n = x.size(0)
        H = self.H

        x = self.initialize(x, y, ts, y_0=y_0)
        ss = [-1] + list(ts[:-1])
        xt_s = [x.cpu()]
        x0_s = []

        xt = x
        for ti, si in zip(reversed(ts), reversed(ss)):
            t = torch.ones(n).to(x.device).long() * ti
            s = torch.ones(n).to(x.device).long() * si
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            alpha_s = self.diffusion.alpha(s).view(-1, 1, 1, 1)
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()

            # Encode x_t to bottleneck (no grad — gradient only through decoder)
            with torch.no_grad():
                h_t, hs, emb = self.model.encode(xt, y, t)
                hs_backup = [h.clone() for h in hs]

            # Make h_t differentiable for gradient computation
            h_t = h_t.detach().requires_grad_(True)

            # Decode to get eps prediction (gradient flows through decoder only)
            et = self.model.decode(h_t, [h.clone() for h in hs_backup], emb, xt.dtype)
            x0_pred = self.diffusion.predict_x_from_eps(xt, et, t)

            # Measurement loss
            mat_norm = (
                ((y_0 - H.H(x0_pred)).reshape(n, -1) ** 2).sum(dim=1).sqrt().detach()
            )
            mat = ((y_0 - H.H(x0_pred)).reshape(n, -1) ** 2).sum()

            # Gradient w.r.t. bottleneck h_t
            grad_h = torch.autograd.grad(mat, h_t)[0]

            if self.original:
                coeff = self.grad_term_weight / mat_norm.reshape(-1, 1, 1, 1)
            else:
                coeff = alpha_s.sqrt() * alpha_t.sqrt()

            # Perturb bottleneck and decode to get corrected eps
            with torch.no_grad():
                h_corrected = h_t.detach() - grad_h.detach() * coeff
                et_corrected = self.model.decode(
                    h_corrected, [h.clone() for h in hs_backup], emb, xt.dtype
                )
                x0_corrected = self.diffusion.predict_x_from_eps(xt, et_corrected, t)
                x0_corrected = torch.clamp(x0_corrected, -1, 1)

                # DDIM step using corrected prediction
                xs = (
                    alpha_s.sqrt() * x0_corrected
                    + c1 * torch.randn_like(xt)
                    + c2 * et_corrected
                )

            if kwargs["dist"].get_rank() == 0:
                print(
                    f"[DPS-Latent] step={ti} "
                    f"mat={mat.item():.1f} "
                    f"|grad_h|={grad_h.view(n,-1).norm(dim=1).mean().item():.4f}"
                )

            xt = xs
            x0_pred = x0_corrected

        xt_s.append(xs.detach().cpu())
        x0_s.append(x0_pred.detach().cpu())
        return list(reversed(xt_s)), list(reversed(x0_s))
