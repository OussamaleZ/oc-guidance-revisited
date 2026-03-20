import json
import os

import torch
from omegaconf import DictConfig

from models.classifier_guidance_model import ClassifierGuidanceModel
from utils import register_module
from utils.combine_fn import *
from utils.degredations import build_degredation_model, get_degreadation_image
from utils.functions import postprocess

from .ddim import DDIM


@register_module(category="algo", name="ndtm_closedform")
class NDTM_ClosedForm(DDIM):
    """
    Closed-form NDTM for linear inverse problems.

    Under the linearization assumption (denoiser insensitive to small input
    perturbations), the optimal control has a closed form:

        u* = (lambda*I + w_T * gamma^2/alpha_t * A^T A)^{-1}
             * w_T * gamma/sqrt(alpha_t) * A^T(y - A * x0_uncond)

    For inpainting (A = diagonal mask), this is elementwise.
    For deblurring (A = convolution), this uses FFT.

    No inner optimization loop needed — replaces M Adam steps with one solve.
    """

    def __init__(self, model: ClassifierGuidanceModel, cfg: DictConfig):
        self.model = model
        self.diffusion = model.diffusion
        self.cfg = cfg
        self.eta = cfg.algo.eta
        self.sdedit = cfg.algo.sdedit

        self.gamma_t = cfg.algo.combine_fn.get("gamma_t", None)
        self.H = build_degredation_model(cfg)
        self.F = self._get_f()

        # Regularization strength for closed-form (replaces kappa^2 / sigma^2)
        self.lam = cfg.algo.get("lam", 0.0)

    def _get_f(self):
        combine_fn = self.cfg.algo.combine_fn
        if combine_fn.name == "additive":
            return Additive(gamma_t=self.gamma_t)

    def _solve_closedform_svd(self, x0_uncond, y_0, alpha_t, w_terminal):
        """
        General closed-form via SVD of the degradation operator.

        H = U Sigma V^T, so A^T A = V Sigma^2 V^T.
        In the SVD basis, the solution is elementwise:

            u*_i = w_T * gamma/sqrt(alpha_t) * sigma_i * r_i
                   / (lambda + w_T * gamma^2/alpha_t * sigma_i^2)

        where r_i = U^T(y - H*x0) are the SVD-space residuals.
        Then u* = V * pad(u*_svd) to go back to image space.
        """
        bs = x0_uncond.size(0)
        gamma = self.gamma_t
        H = self.H

        # Residual in measurement space: y - A*x0
        x0_flat = x0_uncond.view(bs, -1)
        y_flat = y_0.view(bs, -1)
        residual_meas = y_flat - H.H(x0_flat)

        # Transform to SVD space: r = U^T * residual
        r = H.Ut(residual_meas)  # (bs, m) where m = measurement dim
        sigma = H.singulars()    # (m,)

        # Closed-form in SVD space
        alpha = alpha_t.view(bs, 1)  # (bs, 1)
        coeff = w_terminal * gamma / alpha.sqrt()
        denom = self.lam + w_terminal * (gamma ** 2) / alpha * (sigma ** 2).unsqueeze(0)
        denom = denom.clamp(min=1e-10)

        u_svd = coeff * sigma.unsqueeze(0) * r / denom  # (bs, m)

        # Back to image space: u* = V * pad(u_svd)
        u_star = H.V(H.add_zeros(u_svd))  # (bs, d)
        return u_star

    def sample(self, x, y, ts, **kwargs):
        x_orig = x.clone()
        x = self.initialize(x, y, ts, **kwargs)
        y_0 = kwargs["y_0"]
        bs = x.size(0)
        xt = x

        ss = [-1] + list(ts[:-1])
        xt_s = [xt.cpu()]
        x0_s = []
        log_data = []

        w_terminal = self.cfg.algo.w_terminal

        for i, (ti, si) in enumerate(zip(reversed(ts), reversed(ss))):
            t = torch.ones(bs).to(x.device).long() * ti
            s = torch.ones(bs).to(x.device).long() * si
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            alpha_s = self.diffusion.alpha(s).view(-1, 1, 1, 1)
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()

            with torch.no_grad():
                # Unconditional denoising
                et = self.model(xt, y, t)
                x0_uncond = self.diffusion.predict_x_from_eps(xt, et, t)
                x0_uncond = torch.clamp(x0_uncond, -1, 1)

                # Closed-form control via SVD (works for any linear degradation)
                u_star_flat = self._solve_closedform_svd(
                    x0_uncond, y_0, alpha_t.view(bs, 1), w_terminal
                )
                u_t = u_star_flat.view_as(xt)

                # Apply control and do DDIM step
                cxt = self.F(xt, u_t, **kwargs)
                et_control = self.model(cxt, y, t)
                x0_pred = self.diffusion.predict_x_from_eps(cxt, et_control, t)
                x0_pred = torch.clamp(x0_pred, -1, 1)

                # Log diagnostics
                if kwargs["dist"].get_rank() == 0:
                    ut_norm = u_t.view(bs, -1).norm(dim=1).mean().item()
                    terminal = ((y_0 - self.H.H(x0_pred)) ** 2).view(bs, -1).sum(dim=1).mean().item()
                    log_data.append({
                        "timestep": ti,
                        "step_index": i,
                        "ut_norm": ut_norm,
                        "c_terminal": terminal * w_terminal,
                        "alpha_t": alpha_t.view(-1)[0].item(),
                    })

                xt = (
                    alpha_s.sqrt() * x0_pred
                    + c1 * torch.randn_like(xt)
                    + c2 * et_control
                )

            xt_s.append(xt.cpu())
            x0_s.append(x0_pred.cpu())

        # Save logs
        if kwargs["dist"].get_rank() == 0 and len(log_data) > 0:
            log_dir = os.path.join(
                self.cfg.exp.root, self.cfg.exp.samples_root, "ut_logs"
            )
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, "closedform_diagnostics.json"), "w") as f:
                json.dump(log_data, f, indent=2)

        return list(reversed(xt_s)), list(reversed(x0_s))

    def initialize(self, x, y, ts, **kwargs):
        init_scheme = self.cfg.algo.init_xT
        if init_scheme == "random":
            return super().initialize(x, y, ts, **kwargs)
        elif init_scheme == "guided":
            y_0 = kwargs["y_0"]
            H = self.H
            n = x.size(0)
            x_0 = H.H_pinv(y_0).view(*x.size()).detach()
            ti = ts[-1]
            t = torch.ones(n).to(x.device).long() * ti
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            return alpha_t.sqrt() * x_0 + (1 - alpha_t).sqrt() * torch.randn_like(x_0)
