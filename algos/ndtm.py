import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig

import wandb
from models.classifier_guidance_model import ClassifierGuidanceModel
from utils import register_module
from utils.combine_fn import *
from utils.degredations import build_degredation_model, get_degreadation_image
from utils.functions import postprocess

from .ddim import DDIM


@register_module(category="algo", name="ndtm")
class NDTM(DDIM):
    def __init__(self, model: ClassifierGuidanceModel, cfg: DictConfig):

        self.model = model
        self.diffusion = model.diffusion
        self.cfg = cfg
        self.eta = cfg.algo.eta
        self.sdedit = cfg.algo.sdedit
        self.snrs = []

        self.M = self.cfg.algo.M  # Number of optimization steps
        self.gamma_t = self.cfg.algo.combine_fn.get("gamma_t", None)  # u_t weight
        self.u_lr = self.cfg.algo.u_lr  # learning rate for u_t

        self.H = build_degredation_model(cfg)
        self.F = self._get_f()

    def _get_f(self):
        combine_fn = self.cfg.algo.combine_fn
        if combine_fn.name == "additive":
            return Additive(gamma_t=self.gamma_t)
        elif combine_fn.name == "affine":
            return Affine(gamma_t=self.gamma_t)

    def plot_images(self, ut, step, time, save_path, name="u_t"):
        """
        Saves each batch image in its own folder, with images from all timesteps.

        Args:
            ut (torch.Tensor): Tensor of shape (batch_size, C, H, W)
            step (int): Optimization step
            time (int): Diffusion timestep
            save_path (str): Base directory to save images
            name (str): Name of the type of image being saved (default: "u_t")
        """
        batch_size = ut.shape[0]

        for i in range(batch_size):
            image_folder = os.path.join(save_path, f"{name}_image_{i}")
            os.makedirs(image_folder, exist_ok=True)
            img = ut[i].squeeze().cpu().detach().numpy()

            if img.ndim == 3 and img.shape[0] in [1, 3]:  # (C, H, W) -> (H, W, C)
                img = img.transpose(1, 2, 0)

            # Normalize to [0,1]
            img_min, img_max = img.min(), img.max()
            if img_max > img_min:
                img = (img - img_min) / (img_max - img_min)
            else:
                img = np.zeros_like(img)
            file_path = os.path.join(
                image_folder, f"{name}_step_{step}_time_{time}.png"
            )
            plt.imsave(file_path, img, cmap="gray" if img.ndim == 2 else None)

    def _sigma_t_sq(self, t, s):
        """DDIM noise variance: sigma_t^2 = eta^2 * (1 - alpha_s)/(1 - alpha_t) * (1 - alpha_t/alpha_s)"""
        alpha_t = self.diffusion.alpha(t)
        alpha_s = self.diffusion.alpha(s)
        sigma_t_sq = (self.eta ** 2) * (1 - alpha_s) / (1 - alpha_t) * (1 - alpha_t / alpha_s)
        return sigma_t_sq.clamp(min=1e-10)

    def _get_score_weight(self, scheme, t, s, **kwargs):

        allowed_schemes = {
            "ddpm",
            "ddim",
            "ddim_corrected",
            "ddpm_corrected",
            "zero",
            "ones",
        }
        assert scheme in allowed_schemes, f"Unknown scheme: {scheme}"

        alpha_t = self.diffusion.alpha(t)
        alpha_s = self.diffusion.alpha(s)
        beta_t = self.diffusion.beta(t)
        alpha_t_im = 1 - beta_t

        if scheme == "zero":
            return torch.tensor([0.0], device=alpha_s.device)
        elif scheme == "ones":
            return torch.tensor([1.0], device=alpha_s.device)
        elif scheme == "ddpm":
            return (beta_t**2) / (alpha_t_im * (1 - alpha_t))
        elif scheme == "ddim":
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()
            c2_ = ((alpha_s / alpha_t) * (1 - alpha_t)).sqrt()
            return (c2 - c2_) ** 2
        elif scheme == "ddim_corrected":
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()
            c2_ = ((alpha_s / alpha_t) * (1 - alpha_t)).sqrt()
            tau_t_sq = (c2 - c2_) ** 2
            return tau_t_sq / self._sigma_t_sq(t, s)
        elif scheme == "ddpm_corrected":
            sigma_t_sq = self._sigma_t_sq(t, s)
            return (beta_t**2) / (alpha_t_im * (1 - alpha_t)) / sigma_t_sq

        else:
            raise ValueError(f"Unknown scheme: {scheme}")

    def _get_control_weight(self, scheme, t, s):
        assert scheme in ["ddpm", "ddim", "ddim_corrected", "ddpm_corrected", "zero", "ones"]

        alpha_t = self.diffusion.alpha(t)
        alpha_s = self.diffusion.alpha(s)
        beta_t = self.diffusion.beta(t)
        alpha_t_im = 1 - beta_t

        if scheme == "zero":
            return torch.tensor([0.0], device=alpha_s.device)
        elif scheme == "ones":
            return torch.tensor([1.0], device=alpha_s.device)
        elif scheme == "ddpm":
            return 1 / alpha_t_im
        elif scheme == "ddim":
            return alpha_t / alpha_s
        elif scheme == "ddim_corrected":
            return (alpha_t / alpha_s) / self._sigma_t_sq(t, s)
        elif scheme == "ddpm_corrected":
            return (1 / alpha_t_im) / self._sigma_t_sq(t, s)

    def get_learning_rate(self, base_lr, current_step, total_steps):
        if self.cfg.algo.u_lr_scheduler == "linear":
            return base_lr * (1.0 - current_step / total_steps)
        else:  # const
            return base_lr

    def sample(self, x, y, ts, **kwargs):

        x_orig = x.clone()
        x = self.initialize(x, y, ts, **kwargs)
        y_0 = kwargs["y_0"]
        bs = x.size(0)
        xt = x

        ss = [-1] + list(ts[:-1])
        xt_s = [xt.cpu()]
        x0_s = []
        uts = []

        def get_save_folder(name):
            save_path = os.path.join(
                self.cfg.exp.root, self.cfg.exp.samples_root, f"{name}_images"
            )
            os.makedirs(save_path, exist_ok=True)
            return save_path

        is_affine = isinstance(self.F, Affine)
        if is_affine:
            # Affine control needs 2*C channels: first C for scale (a_t), last C for shift (b_t)
            u_t = torch.zeros(bs, 2 * xt.shape[1], *xt.shape[2:], device=xt.device)
        else:
            u_t = torch.zeros_like(xt)
        u_t_prev = None
        t_prev, s_prev = None, None
        log_data = []
        nfe_count = 0  # neural function evaluation counter

        for i, (ti, si) in enumerate(zip(reversed(ts), reversed(ss))):

            t = torch.ones(bs).to(x.device).long() * ti
            s = torch.ones(bs).to(x.device).long() * si
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            alpha_s = self.diffusion.alpha(s).view(-1, 1, 1, 1)
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()

            # Loss weightings
            w_terminal = self.cfg.algo.w_terminal
            w_score = self._get_score_weight(self.cfg.algo.w_score, t, s, **kwargs)
            w_control = self._get_control_weight(self.cfg.algo.w_control, t, s)

            et = self.model(xt, y, t).detach()
            nfe_count += 1

            # Unconditional Tweedie estimate (needed for dps_direction init)
            x0_uncond = self.diffusion.predict_x_from_eps(xt, et, t)
            x0_uncond = torch.clamp(x0_uncond, -1, 1)

            # Compute rescale factor for causal_rescaled init
            rescale_factor = 1.0
            if i > 0 and "rescaled" in self.cfg.algo.init_control:
                w_control_prev = self._get_control_weight(
                    self.cfg.algo.w_control, t_prev, s_prev
                )
                if torch.is_tensor(w_control_prev) and w_control_prev.mean().item() > 1e-10:
                    rescale_factor = (w_control / w_control_prev).mean().item()
                    rescale_factor = min(max(rescale_factor, 0.1), 10.0)  # clamp for safety

            # Initialize control and the optimizer
            init_kwargs = {
                "y_0": y_0,
                "x0_uncond": x0_uncond.detach(),
                "rescale_factor": rescale_factor,
                "alpha_t": alpha_t,
                "w_terminal": w_terminal,
            }
            u_t = self.initialize_ut(u_t, i, **init_kwargs)
            ut_clone = u_t.clone().detach()
            ut_clone.requires_grad = True
            current_lr = self.get_learning_rate(self.u_lr, i, len(ts))
            optimizer = torch.optim.Adam([ut_clone], lr=current_lr)

            ####################################################
            ############## Control Optimization ################
            ####################################################
            loss_type = getattr(self.cfg.algo, "loss_type", "proxy")
            use_gauss_newton = getattr(self.cfg.algo, "gauss_newton", False)
            hybrid_mode = getattr(self.cfg.algo, "hybrid", False)
            hybrid_threshold = getattr(self.cfg.algo, "hybrid_threshold", 0.5)
            reuse_last_forward = getattr(self.cfg.algo, "reuse_forward", False)
            _last_et = None  # for reuse_forward optimization

            # Direction 1: Range-Null Decomposition Control (RNDC)
            use_rndc = getattr(self.cfg.algo, "rndc", False)
            rndc_K = getattr(self.cfg.algo, "rndc_K", 2)

            # Direction 2: Annealed terminal weight
            wt_schedule = getattr(self.cfg.algo, "wt_schedule", "constant")
            if wt_schedule != "constant":
                noise_frac = ti / max(ts[-1], 1)  # 1.0 at high noise, 0.0 at low noise
                if wt_schedule == "linear":
                    w_terminal = w_terminal * (1.0 - noise_frac)
                elif wt_schedule == "cosine":
                    import math
                    w_terminal = w_terminal * (math.cos(math.pi * noise_frac / 2) ** 2)
                elif wt_schedule.startswith("threshold_"):
                    # e.g., "threshold_0.5" means only guide for bottom 50% of noise
                    thresh = float(wt_schedule.split("_")[1])
                    w_terminal = w_terminal if noise_frac < thresh else 0.0

            # Direction 3: Stochastic Control Ensemble
            use_ensemble = getattr(self.cfg.algo, "ensemble", False)
            ensemble_K = getattr(self.cfg.algo, "ensemble_K", 3)

            # Direction 7: Adaptive M with early stopping
            adaptive_M = getattr(self.cfg.algo, "adaptive_M", False)
            adaptive_M_threshold = getattr(self.cfg.algo, "adaptive_M_threshold", 0.01)

            # Direction B: Preconditioned gradient descent
            use_precond = getattr(self.cfg.algo, "preconditioned", False)
            precond_lam_floor = getattr(self.cfg.algo, "precond_lam_floor", 0.01)

            # Direction D: Per-pixel adaptive gamma
            gamma_obs = getattr(self.cfg.algo, "gamma_obs", None)
            gamma_mask = getattr(self.cfg.algo, "gamma_mask", None)

            # Round 2 ideas
            grad_norm_mode = getattr(self.cfg.algo, "grad_norm_mode", "none")
            grad_clip_val = getattr(self.cfg.algo, "grad_clip_val", 1.0)
            diffstategrad = getattr(self.cfg.algo, "diffstategrad", False)
            dsg_var_cutoff = getattr(self.cfg.algo, "dsg_var_cutoff", 0.99)
            multiscale = getattr(self.cfg.algo, "multiscale", False)
            multiscale_res = getattr(self.cfg.algo, "multiscale_res", 64)
            resample_mode = getattr(self.cfg.algo, "resample", "none")
            resample_interval = getattr(self.cfg.algo, "resample_interval", 10)

            # AVG: Anisotropic Variational Guidance
            use_avg = getattr(self.cfg.algo, "avg", False)
            avg_beta = getattr(self.cfg.algo, "avg_beta", 1.0)
            avg_lam = getattr(self.cfg.algo, "avg_lambda", 0.01)
            avg_jvp_mode = getattr(self.cfg.algo, "avg_jvp_mode", "finite_diff")
            avg_fd_delta = getattr(self.cfg.algo, "avg_fd_delta", 1e-4)
            avg_color_weight = getattr(self.cfg.algo, "avg_color_weight", 0.0)

            # Build per-pixel gamma map for Direction D
            _use_gamma_map = False
            if gamma_obs is not None and gamma_mask is not None:
                try:
                    singulars = self.H.singulars()  # shape (bs, d) for Inpainting2
                    if singulars.max() <= 1.0 + 1e-6 and singulars.min() >= -1e-6:
                        # Binary mask degradation (inpainting): singulars are 0/1
                        mask = singulars.view(bs, *xt.shape[1:]).float()  # 1=observed
                        gamma_map = gamma_obs * mask + gamma_mask * (1.0 - mask)
                        _use_gamma_map = True
                except (NotImplementedError, AttributeError):
                    pass

            def apply_control(xt_, ut_):
                if _use_gamma_map:
                    return xt_ + gamma_map * ut_
                return self.F(xt_, ut_, **kwargs)

            # DiffStateGrad: compute low-rank projection basis from x_t
            _dsg_Vk = None
            if diffstategrad:
                with torch.no_grad():
                    # Reshape x_t to (bs, 768, 256) and compute SVD per sample
                    X = xt.reshape(bs, -1, xt.shape[-1])  # (bs, 3*256, 256) = (bs, 768, 256)
                    U_svd, S_svd, Vh_svd = torch.linalg.svd(X, full_matrices=False)
                    # Adaptive rank: find k for var_cutoff
                    var_total = (S_svd ** 2).sum(dim=1, keepdim=True)
                    var_cumsum = (S_svd ** 2).cumsum(dim=1)
                    ratio = var_cumsum / var_total.clamp(min=1e-10)
                    # k = first index where ratio >= cutoff (per sample, take max)
                    k = (ratio < dsg_var_cutoff).sum(dim=1).max().item() + 1
                    k = min(k, S_svd.shape[1])
                    _dsg_Vk = Vh_svd[:, :k, :]  # (bs, k, 256)

            # Multi-scale: use low-res u_t for early timesteps
            _use_multiscale = False
            if multiscale:
                noise_frac = ti / max(ts[-1], 1)
                if noise_frac > 0.5:  # early timesteps (high noise)
                    _use_multiscale = True
                    ms_res = multiscale_res
                    import torch.nn.functional as F_nn
                    ut_low = torch.zeros(bs, xt.shape[1], ms_res, ms_res,
                                        device=xt.device, requires_grad=True)
                    optimizer = torch.optim.Adam([ut_low], lr=current_lr)

            use_gn_this_step = False  # will be set in GN/hybrid branch

            # --- Direction 1: RNDC ---
            if use_rndc:
                with torch.no_grad():
                    # Step 1: Closed-form range-space solution via SVD
                    gamma = self.gamma_t
                    H = self.H
                    x0_flat = x0_uncond.view(bs, -1)
                    y_flat = y_0.view(bs, -1)
                    residual_meas = y_flat - H.H(x0_flat)
                    r = H.Ut(residual_meas)
                    sigma = H.singulars()
                    alpha_val = alpha_t.view(bs, 1)
                    lam_rndc = getattr(self.cfg.algo, "rndc_lam", 0.0)
                    coeff = w_terminal * gamma / alpha_val.sqrt()
                    denom = lam_rndc + w_terminal * (gamma ** 2) / alpha_val * (sigma ** 2).unsqueeze(0)
                    denom = denom.clamp(min=1e-10)
                    u_svd = coeff * sigma.unsqueeze(0) * r / denom
                    u_range = H.V(H.add_zeros(u_svd)).view_as(xt)

                    # Null-space projector: P_N = I - A^T(AA^T)^{-1}A
                    # For inpainting (sigma in {0,1}): P_N zeros out observed pixels
                    # For SR (sigma = 1 in range): P_N zeros out low-freq, keeps high-freq

                    # Initialize u_t with range-space solution
                    ut_clone = u_range.clone().detach()
                    ut_clone.requires_grad = True
                    optimizer = torch.optim.Adam([ut_clone], lr=current_lr)

                    c_score = torch.zeros(bs, device=xt.device)
                    c_control = torch.zeros(bs, device=xt.device)

                    # Log range-space quality
                    cxt_range = self.F(xt, u_range, **kwargs)
                    et_range = self.model(cxt_range, y, t)
                    nfe_count += 1
                    x0_range = self.diffusion.predict_x_from_eps(cxt_range, et_range, t)
                    x0_range = torch.clamp(x0_range, -1, 1)
                    residual_range = y_0 - self.H.H(x0_range)
                    c_terminal = (residual_range ** 2).view(bs, -1).sum(dim=1) * w_terminal

                if kwargs["dist"].get_rank() == 0:
                    print(f"Diffusion step: {ti} [RNDC range-only] Terminal={c_terminal.mean().item():.1f}")

                # Step 2: K steps of null-space projected gradient descent (with backprop)
                for k_step in range(rndc_K):
                    cxt = self.F(xt, ut_clone, **kwargs)
                    et_control = self.model(cxt, y, t)
                    nfe_count += 1
                    x0_pred = self.diffusion.predict_x_from_eps(cxt, et_control, t)
                    x0_pred = torch.clamp(x0_pred, -1, 1)

                    c_terminal = ((y_0 - self.H.H(x0_pred)) ** 2).view(bs, -1).sum(dim=1)
                    c_terminal = w_terminal * c_terminal

                    # Also add score/control if enabled
                    if loss_type == "proxy":
                        score_diff = ((et - et_control) ** 2).view(bs, -1).sum(dim=1)
                        c_score = w_score * score_diff
                        control_loss = ((self.F(xt, ut_clone, **kwargs) - xt) ** 2).view(bs, -1).sum(dim=1)
                        c_control = w_control * control_loss * (self.gamma_t ** 2)
                    else:
                        c_score = torch.zeros_like(c_terminal)
                        c_control = torch.zeros_like(c_terminal)

                    c_t = c_score + c_control + c_terminal

                    optimizer.zero_grad()
                    c_t.sum().backward()

                    # Project gradient into null space: g_N = P_N * g = g - A^T(AA^T)^{-1}A*g
                    with torch.no_grad():
                        g = ut_clone.grad.clone()
                        g_flat = g.view(bs, -1)
                        # Project out range component: g_range = V * Sigma_inv * Sigma * V^T * g
                        # = V * V^T * g (for sigma=1 entries)
                        g_vt = H.Vt(g_flat)  # to V^T basis
                        # Zero out directions with nonzero singular values (range space)
                        s = sigma.unsqueeze(0)
                        range_mask = (s > 1e-6).float()
                        g_null_vt = g_vt * (1.0 - range_mask)  # keep only null-space
                        g_null = H.V(g_null_vt).view_as(g)
                        ut_clone.grad.copy_(g_null)

                    optimizer.step()

                    if kwargs["dist"].get_rank() == 0:
                        print(f"Diffusion step: {ti} [RNDC null k={k_step}] Terminal={c_terminal.mean().item():.1f}")

                _last_et = None

            # --- Direction 3: Stochastic Ensemble ---
            elif use_ensemble:
                best_ut = None
                best_cost = float('inf')
                ensemble_M = getattr(self.cfg.algo, "ensemble_M", 2)

                for k in range(ensemble_K):
                    # Different initializations per particle
                    if k == 0:
                        ut_k = torch.zeros_like(xt)
                    elif k == 1:
                        ut_k = torch.randn_like(xt) * 0.01
                    else:
                        # DPS direction init
                        residual = y_0 - self.H.H(x0_uncond)
                        grad_dir = self.H.Ht(residual).view_as(xt)
                        grad_norm = grad_dir.view(bs, -1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp(min=1e-10)
                        ut_k = grad_dir / grad_norm * 0.1

                    ut_k = ut_k.detach().requires_grad_(True)
                    opt_k = torch.optim.Adam([ut_k], lr=current_lr)

                    for _ in range(ensemble_M):
                        cxt = self.F(xt, ut_k, **kwargs)
                        et_k = self.model(cxt, y, t)
                        nfe_count += 1
                        x0_k = self.diffusion.predict_x_from_eps(cxt, et_k, t)
                        x0_k = torch.clamp(x0_k, -1, 1)
                        c_t_k = w_terminal * ((y_0 - self.H.H(x0_k)) ** 2).view(bs, -1).sum(dim=1)
                        opt_k.zero_grad()
                        c_t_k.sum().backward()
                        opt_k.step()

                    # Evaluate final cost
                    with torch.no_grad():
                        cxt = self.F(xt, ut_k, **kwargs)
                        et_k = self.model(cxt, y, t)
                        nfe_count += 1
                        x0_k = self.diffusion.predict_x_from_eps(cxt, et_k, t)
                        x0_k = torch.clamp(x0_k, -1, 1)
                        cost_k = w_terminal * ((y_0 - self.H.H(x0_k)) ** 2).view(bs, -1).sum(dim=1).mean().item()

                    if cost_k < best_cost:
                        best_cost = cost_k
                        best_ut = ut_k.detach().clone()

                    if kwargs["dist"].get_rank() == 0:
                        print(f"Diffusion step: {ti} [Ensemble k={k}] Cost={cost_k:.1f}")

                ut_clone = best_ut.detach()
                c_terminal = torch.tensor([best_cost], device=xt.device)
                c_score = torch.zeros(bs, device=xt.device)
                c_control = torch.zeros(bs, device=xt.device)
                _last_et = None

            # --- Gauss-Newton / Hybrid ---
            else:
                # Decide whether to use GN for this timestep
                use_gn_this_step = use_gauss_newton
                if hybrid_mode:
                    noise_fraction = ti / max(ts[-1], 1)
                    use_gn_this_step = noise_fraction > hybrid_threshold

                if use_gn_this_step:
                    gn_lr = getattr(self.cfg.algo, "gn_lr", 1.0)
                    lam = getattr(self.cfg.algo, "lam", 0.0)
                    gamma = self.gamma_t
                    coeff = gamma / alpha_t.sqrt()
                    for m_step in range(self.M):
                        with torch.no_grad():
                            cxt = self.F(xt, ut_clone, **kwargs)
                            et_control = self.model(cxt, y, t)
                            nfe_count += 1
                            x0_pred = self.diffusion.predict_x_from_eps(cxt, et_control, t)
                            x0_pred = torch.clamp(x0_pred, -1, 1)

                        x0_proxy = x0_pred.detach().requires_grad_(True)
                        loss_proxy = ((y_0 - self.H.H(x0_proxy)) ** 2).view(bs, -1).sum()
                        grad_x0 = torch.autograd.grad(loss_proxy, x0_proxy)[0]

                        with torch.no_grad():
                            grad_data = w_terminal * coeff * grad_x0.detach()
                            grad_reg = lam * ut_clone
                            ut_clone = ut_clone - gn_lr * current_lr * (grad_data + grad_reg)
                            residual = y_0 - self.H.H(x0_pred)
                            c_terminal = (residual ** 2).view(bs, -1).sum(dim=1) * w_terminal

                        if kwargs["dist"].get_rank() == 0:
                            mode_str = "hybrid-GN" if hybrid_mode else "GN"
                            print(f"Diffusion step: {ti} [{mode_str} m={m_step}] "
                                  f"Terminal={c_terminal.mean().item():.1f}")

                    _last_et = et_control
                    with torch.no_grad():
                        c_score = torch.zeros(bs, device=xt.device)
                        c_control = lam * (ut_clone ** 2).view(bs, -1).sum(dim=1)

            # --- AVG: Anisotropic Variational Guidance ---
            did_avg = False
            if use_avg:
                did_avg = True
                avg_resample_jumps = getattr(self.cfg.algo, "avg_resample_jumps", 0)
                avg_resample_freq = getattr(self.cfg.algo, "avg_resample_freq", 10)

                def _avg_step(xt_in, et_in, x0_in, tag=""):
                    """Single AVG step: range solver + JVP cross-talk. Returns (ut, x0_pred, et_ctrl, nfe)."""
                    nonlocal nfe_count
                    _nfe = 0
                    gamma = self.gamma_t
                    H = self.H
                    alpha_val = alpha_t.view(-1, 1, 1, 1)
                    c_coeff = gamma / alpha_val.sqrt()

                    # Step 1: Range-space closed-form solver
                    x0_flat = x0_in.view(bs, -1)
                    y_flat = y_0.view(bs, -1)
                    residual_meas = y_flat - H.H(x0_flat)

                    try:
                        sigma = H.singulars()
                        r = H.Ut(residual_meas)
                        if sigma.dim() == 1:
                            sigma = sigma.unsqueeze(0)
                        c_val = c_coeff.view(bs, 1)
                        denom = avg_lam + w_terminal * (c_val ** 2) * (sigma ** 2)
                        denom = denom.clamp(min=1e-10)
                        u_svd = w_terminal * c_val * sigma * r / denom
                        u_range = H.V(H.add_zeros(u_svd)).view_as(xt_in)
                    except (NotImplementedError, AttributeError):
                        At_residual = H.Ht(residual_meas).view_as(xt_in)
                        u_range = w_terminal * c_coeff * At_residual / (avg_lam + w_terminal * c_coeff ** 2)

                    # Step 2: Null-space cross-talk via JVP
                    if avg_beta > 0:
                        tangent = gamma * u_range.detach()
                        if avg_jvp_mode == "finite_diff":
                            delta = avg_fd_delta
                            v_norm = tangent.view(bs, -1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp(min=1e-10)
                            v_normalized = tangent / v_norm
                            et_perturbed = self.model(xt_in + delta * v_normalized, y, t)
                            _nfe += 1
                            jvp_raw = (et_perturbed - et_in) / delta * v_norm
                        else:
                            xt_dual = xt_in.detach().requires_grad_(True)
                            et_at_xt = self.model(xt_dual, y, t)
                            _nfe += 1
                            jvp_raw = torch.autograd.grad(
                                et_at_xt, xt_dual, grad_outputs=tangent,
                                create_graph=False
                            )[0]

                        # Project into null space
                        try:
                            _sigma = H.singulars()
                            if _sigma.dim() == 1:
                                _sigma = _sigma.unsqueeze(0)
                            jvp_flat = jvp_raw.view(bs, -1)
                            jvp_svd = H.Vt(jvp_flat)
                            range_mask = (_sigma.abs() > 1e-6).float()
                            jvp_null_svd = jvp_svd * (1.0 - range_mask)
                            u_null = H.V(jvp_null_svd).view_as(xt_in)
                        except (NotImplementedError, AttributeError):
                            u_null = jvp_raw
                    else:
                        u_null = torch.zeros_like(xt_in)

                    # Step 3: Combine — normalize u_null to match u_range scale
                    # so that beta directly controls the relative contribution
                    if avg_beta > 0:
                        ur_norm = u_range.view(bs, -1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp(min=1e-10)
                        un_norm = u_null.view(bs, -1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp(min=1e-10)
                        u_null_scaled = u_null * (ur_norm / un_norm)
                    else:
                        u_null_scaled = u_null

                    # Step 3b: Low-frequency color harmonization
                    if avg_color_weight > 0 and avg_beta > 0:
                        with torch.no_grad():
                            _sig = H.singulars()
                            if _sig.dim() == 1:
                                _sig = _sig.unsqueeze(0)
                            # Reshape flat mask to spatial (B, C, H, W)
                            mask_void = (_sig.abs() < 1e-6).float().view_as(xt_in)
                            mask_obs = 1.0 - mask_void
                            # Boundary: dilate void mask and subtract original
                            import torch.nn.functional as F_nn
                            # Dilate per-channel (pool over spatial dims)
                            mask_dilated = F_nn.max_pool2d(mask_void, kernel_size=9, stride=1, padding=4)
                            mask_boundary = mask_dilated * mask_obs  # ring of observed pixels at edge

                            # Mean color of y at boundary, mean color of x0 in void
                            # Average over spatial dims, per channel: (B, C, 1, 1)
                            boundary_count = mask_boundary.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
                            void_count = mask_void.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
                            mean_y_boundary = (y_0.view_as(xt_in) * mask_boundary).sum(dim=(2, 3), keepdim=True) / boundary_count
                            mean_x0_void = (x0_in * mask_void).sum(dim=(2, 3), keepdim=True) / void_count

                            color_shift = (mean_y_boundary - mean_x0_void).clamp(-0.5, 0.5)
                            u_null_scaled = u_null_scaled + mask_void * color_shift * avg_color_weight

                    ut_out = (u_range + avg_beta * u_null_scaled).detach()

                    # Forward pass for Tweedie estimate
                    cxt_avg = self.F(xt_in, ut_out, **kwargs)
                    et_ctrl = self.model(cxt_avg, y, t).detach()
                    _nfe += 1
                    x0_pred = self.diffusion.predict_x_from_eps(cxt_avg, et_ctrl, t)
                    x0_pred = torch.clamp(x0_pred, -1, 1)

                    if kwargs["dist"].get_rank() == 0:
                        term = w_terminal * ((y_0 - H.H(x0_pred)) ** 2).view(bs, -1).sum(dim=1).mean().item()
                        ur_n = u_range.view(bs, -1).norm(dim=1).mean().item()
                        un_n = (avg_beta * u_null_scaled).view(bs, -1).norm(dim=1).mean().item()
                        print(f"Diffusion step: {ti} [AVG{tag}] Terminal={term:.1f} "
                              f"|u_range|={ur_n:.4f} |beta*u_null|={un_n:.4f}")

                    nfe_count += _nfe
                    return ut_out, x0_pred, et_ctrl

                # Initial AVG step
                with torch.no_grad():
                    ut_clone, x0_pred, et_control = _avg_step(xt, et, x0_uncond)

                    c_terminal = w_terminal * ((y_0 - self.H.H(x0_pred)) ** 2).view(bs, -1).sum(dim=1)
                    c_score = torch.zeros(bs, device=xt.device)
                    c_control = torch.zeros(bs, device=xt.device)

                    # DDIM step
                    xt_next = (
                        alpha_s.sqrt() * x0_pred
                        + c1 * torch.randn_like(xt)
                        + c2 * et_control
                    )

                    # Selective Resampling (time-travel) at high-noise timesteps
                    noise_frac = ti / max(ts[-1], 1)
                    do_tt = (avg_resample_jumps > 0
                             and noise_frac > 0.5
                             and ti % avg_resample_freq == 0
                             and si > 0)

                    if do_tt:
                        for _jump in range(avg_resample_jumps):
                            # Re-noise: travel back from t-1 to t
                            xt_re = alpha_t.sqrt() * x0_pred + (1 - alpha_t).sqrt() * torch.randn_like(xt)
                            # Re-denoise with fresh unconditional estimate
                            et_re = self.model(xt_re, y, t).detach()
                            nfe_count += 1
                            x0_re = self.diffusion.predict_x_from_eps(xt_re, et_re, t)
                            x0_re = torch.clamp(x0_re, -1, 1)
                            # Full AVG step on re-noised state
                            ut_re, x0_pred_re, et_ctrl_re = _avg_step(xt_re, et_re, x0_re, tag=f" TT{_jump+1}")
                            # New DDIM step
                            xt_next = (
                                alpha_s.sqrt() * x0_pred_re
                                + c1 * torch.randn_like(xt)
                                + c2 * et_ctrl_re
                            )
                            x0_pred = x0_pred_re
                            et_control = et_ctrl_re

                            if kwargs["dist"].get_rank() == 0:
                                print(f"Diffusion step: {ti} [AVG Resample jump {_jump+1}/{avg_resample_jumps}]")

            # --- Standard backprop inner loop (also used by Direction 2, 7) ---
            did_special = use_rndc or use_ensemble or did_avg
            did_gn = (not did_special) and (use_gauss_newton or hybrid_mode) and use_gn_this_step
            n_backprop_steps = 0 if (did_special or did_gn) else self.M

            for m_idx in range(n_backprop_steps):
                # Guided state vector
                if _use_multiscale:
                    import torch.nn.functional as F_nn
                    ut_full = F_nn.interpolate(ut_low, size=xt.shape[-1], mode='bilinear', align_corners=False)
                    cxt = apply_control(xt, ut_full)
                else:
                    cxt = apply_control(xt, ut_clone)

                # Guided noise estimate
                et_control = self.model(cxt, y, t)
                nfe_count += 1

                # Tweedie's estimate from the guided state vector
                x0_pred = self.diffusion.predict_x_from_eps(cxt, et_control, t)
                x0_pred = torch.clamp(x0_pred, -1, 1)

                if loss_type in ("direct", "jsd", "w2"):
                    # Compute posterior means: mu = sqrt(alpha_s) * x0_hat + c2 * eps_theta
                    mu_uncond = alpha_s.sqrt() * x0_uncond + c2 * et
                    mu_cond = alpha_s.sqrt() * x0_pred + c2 * et_control
                    mu_diff_sq = ((mu_cond - mu_uncond) ** 2).view(bs, -1).sum(dim=1)

                    if loss_type == "direct":
                        # KL: (1/(2 sigma_t^2)) * ||mu_diff||^2
                        # Requires eta > 0; diverges as sigma_t -> 0
                        sigma_t_sq = self._sigma_t_sq(t, s).view(-1)
                        c_kl = mu_diff_sq / (2 * sigma_t_sq)
                    elif loss_type == "jsd":
                        # JSD approx for same-variance Gaussians: (1/(8 sigma_t^2)) * ||mu_diff||^2
                        # Bounded (unlike KL), better behaved for small eta
                        sigma_t_sq = self._sigma_t_sq(t, s).view(-1)
                        c_kl = mu_diff_sq / (8 * sigma_t_sq)
                    elif loss_type == "w2":
                        # Wasserstein-2: ||mu_diff||^2 (no sigma_t factor)
                        # This is what the paper accidentally computes (eq 16 without 1/sigma^2)
                        # Well-defined even for eta=0 (deterministic DDIM)
                        c_kl = mu_diff_sq

                    c_score = c_kl  # logged as c_score for consistency
                    c_control = torch.zeros_like(c_score)
                else:
                    # Proxy upper bound: tau^2 * ||eps_diff||^2 + kappa^2 * ||gamma*u||^2
                    score_diff = ((et - et_control) ** 2).view(bs, -1).sum(dim=1)
                    c_score = w_score * score_diff
                    control_loss = (
                        ((apply_control(xt, ut_clone) - xt) ** 2).view(bs, -1).sum(dim=1)
                    )
                    c_control = w_control * control_loss * (self.gamma_t**2)

                # Terminal Cost
                c_terminal = ((y_0 - self.H.H(x0_pred)) ** 2).view(bs, -1).sum(dim=1)
                c_terminal = w_terminal * c_terminal

                # Aggregate Cost and optimize
                c_t = c_score + c_control + c_terminal

                if kwargs["dist"].get_rank() == 0:
                    print(
                        f"Diffusion step: {ti} Terminal Loss: {c_terminal.mean().item()} "
                        f"Control loss: {c_control.mean().item()} Score loss: {c_score.mean().item()}"
                    )

                optimizer.zero_grad()
                c_t.sum().backward()

                # Idea 2: Gradient normalization
                _grad_target = ut_low if _use_multiscale else ut_clone
                if grad_norm_mode != "none" and _grad_target.grad is not None:
                    with torch.no_grad():
                        g = _grad_target.grad
                        g_norm = g.view(bs, -1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp(min=1e-10)
                        if grad_norm_mode == "residual":
                            residual_norm = ((y_0 - self.H.H(x0_pred)) ** 2).view(bs, -1).sum(dim=1).view(-1, 1, 1, 1).clamp(min=1e-10)
                            _grad_target.grad.div_(residual_norm)
                        elif grad_norm_mode == "clip":
                            scale = torch.clamp(grad_clip_val / g_norm, max=1.0)
                            _grad_target.grad.mul_(scale)
                        elif grad_norm_mode == "unit":
                            _grad_target.grad.div_(g_norm)

                # Idea 1: DiffStateGrad manifold projection
                if diffstategrad and _dsg_Vk is not None and _grad_target.grad is not None:
                    with torch.no_grad():
                        g = _grad_target.grad
                        G = g.reshape(bs, -1, g.shape[-1])  # (bs, 768, 256) or low-res
                        # Project: G_proj = G @ V_k^T @ V_k
                        G_proj = torch.bmm(torch.bmm(G, _dsg_Vk.transpose(1, 2)), _dsg_Vk)
                        _grad_target.grad.copy_(G_proj.reshape_as(g))

                # Direction B: apply preconditioner H^{-1} to gradient
                if use_precond and ut_clone.grad is not None:
                    with torch.no_grad():
                        g = ut_clone.grad
                        gamma = self.gamma_t
                        c_sq = (gamma ** 2) / alpha_t.view(-1, 1, 1, 1)
                        # H = 2*lam*I + 2*w_T*c^2*A^T*A
                        # For inpainting: A^T*A = diag(mask), so H_inv = 1/(2*lam + 2*w_T*c^2*m_i)
                        # For SR: approximate with diagonal
                        g_flat = g.view(bs, -1)
                        try:
                            sigma = self.H.singulars()
                            # Work in SVD space: H_ii = 2*lam + 2*w_T*c^2*sigma_i^2
                            g_svd = self.H.Vt(g_flat)
                            s2 = (sigma ** 2).unsqueeze(0)
                            h_diag = 2 * precond_lam_floor + 2 * w_terminal * c_sq.view(bs, 1) * s2
                            g_svd_precond = g_svd / h_diag.clamp(min=1e-10)
                            # Also handle null space (sigma=0): H_inv = 1/(2*lam)
                            null_mask = (sigma < 1e-6).unsqueeze(0).float()
                            g_null = self.H.Vt(g_flat) * null_mask / (2 * precond_lam_floor)
                            g_range = g_svd_precond * (1.0 - null_mask)
                            g_precond = self.H.V(g_range + g_null).view_as(g)
                            ut_clone.grad.copy_(g_precond)
                        except (NotImplementedError, AttributeError):
                            # Fallback: no preconditioning if SVD not available
                            pass

                # Direction 7: check gradient norm for early stopping
                grad_norm_val = ut_clone.grad.view(bs, -1).norm(dim=1).mean().item() if ut_clone.grad is not None else 0.0

                optimizer.step()

                # Direction 7: adaptive M early stopping
                if adaptive_M and m_idx > 0:
                    relative_change = grad_norm_val * current_lr / max(ut_clone.view(bs, -1).norm(dim=1).mean().item(), 1e-10)
                    if relative_change < adaptive_M_threshold:
                        if kwargs["dist"].get_rank() == 0:
                            print(f"Diffusion step: {ti} [AdaptiveM] Early stop at m={m_idx}, "
                                  f"rel_change={relative_change:.6f}")
                        break

                if kwargs["dist"].get_rank() == 0:
                    if self.cfg.exp.use_wandb:
                        wandb.log(
                            {
                                "c_score": c_score.mean().item(),
                                "c_control": c_control.mean().item(),
                                "c_terminal": c_terminal.mean().item(),
                            }
                        )

            ###########################################
            ############## DDIM update ################
            ###########################################
            with torch.no_grad():

                # Multi-scale: upsample low-res u_t to full resolution
                if _use_multiscale:
                    import torch.nn.functional as F_nn
                    ut_clone = F_nn.interpolate(ut_low.detach(), size=xt.shape[-1],
                                                mode='bilinear', align_corners=False)

                u_t = ut_clone.detach()

                # Log control diagnostics
                if kwargs["dist"].get_rank() == 0:
                    ut_norm = u_t.view(bs, -1).norm(dim=1).mean().item()
                    gamma_ut_norm = (self.gamma_t * u_t).view(bs, -1).norm(dim=1).mean().item()
                    xt_norm = xt.view(bs, -1).norm(dim=1).mean().item()
                    relative_perturbation = gamma_ut_norm / max(xt_norm, 1e-10)

                    # Controlled state diagnostics ("stay in manifold")
                    cxt_diag = self.F(xt, u_t, **kwargs)
                    cxt_norm = cxt_diag.view(bs, -1).norm(dim=1).mean().item()
                    cxt_min = cxt_diag.min().item()
                    cxt_max = cxt_diag.max().item()

                    step_log = {
                        "timestep": ti,
                        "step_index": i,
                        "ut_norm": ut_norm,
                        "gamma_ut_norm": gamma_ut_norm,
                        "xt_norm": xt_norm,
                        "cxt_norm": cxt_norm,
                        "cxt_min": cxt_min,
                        "cxt_max": cxt_max,
                        "relative_perturbation": relative_perturbation,
                        "c_terminal": c_terminal.mean().item(),
                        "c_score": c_score.mean().item(),
                        "c_control": c_control.mean().item(),
                        "w_score": w_score.mean().item() if torch.is_tensor(w_score) else float(w_score),
                        "w_control": w_control.mean().item() if torch.is_tensor(w_control) else float(w_control),
                        "sigma_t_sq": c1.view(-1)[0].item() ** 2,
                        "alpha_t": alpha_t.view(-1)[0].item(),
                        "alpha_s": alpha_s.view(-1)[0].item(),
                        "learning_rate": current_lr,
                    }
                    if u_t_prev is not None:
                        temporal_diff = (u_t - u_t_prev).view(bs, -1).norm(dim=1).mean().item()
                        step_log["ut_temporal_diff"] = temporal_diff
                        # Cosine similarity between consecutive controls
                        cos_consecutive = torch.nn.functional.cosine_similarity(
                            u_t.view(bs, -1), u_t_prev.view(bs, -1), dim=1
                        ).mean().item()
                        step_log["ut_cos_consecutive"] = cos_consecutive

                    # JVP analysis: is eps_theta locally insensitive to u_t?
                    # If ||d eps / d u_t|| ≈ 0, then NDTM ≈ DPS (just multi-step gradient on terminal loss)
                    if getattr(self.cfg.algo, "log_jvp", True) and ut_norm > 1e-10:
                        cxt_opt = self.F(xt, u_t, **kwargs)
                        et_at_cxt = self.model(cxt_opt, y, t)
                        nfe_count += 1
                        # Finite-difference JVP along u_t direction
                        delta = 1e-4
                        v = u_t / u_t.view(bs, -1).norm(dim=1, keepdim=True).view(bs, 1, 1, 1).clamp(min=1e-10)
                        cxt_perturbed = cxt_opt + delta * v
                        et_perturbed = self.model(cxt_perturbed, y, t)
                        nfe_count += 1
                        jvp = (et_perturbed - et_at_cxt) / delta
                        jvp_norm = jvp.view(bs, -1).norm(dim=1).mean().item()
                        step_log["jvp_norm"] = jvp_norm
                        step_log["jvp_ratio"] = jvp_norm / max(ut_norm, 1e-10)

                        # Cosine similarity: gamma*u_t vs DPS gradient A^T(y - A*x0_uncond)
                        dps_dir = self.H.Ht(
                            (y_0 - self.H.H(x0_uncond)).view(bs, -1)
                        ).view_as(u_t)
                        cos_sim = torch.nn.functional.cosine_similarity(
                            (self.gamma_t * u_t).view(bs, -1),
                            dps_dir.view(bs, -1),
                            dim=1,
                        ).mean().item()
                        step_log["cos_sim_dps"] = cos_sim

                        # Jacobian rank estimation via random probing
                        n_probes = getattr(self.cfg.algo, "n_jacobian_probes", 20)
                        d = u_t.view(bs, -1).shape[1]
                        # Generate random orthogonal-ish directions
                        probes = torch.randn(n_probes, bs, *u_t.shape[1:], device=u_t.device)
                        probes = probes / probes.view(n_probes, bs, -1).norm(dim=2, keepdim=True).view(n_probes, bs, 1, 1, 1).clamp(min=1e-10)
                        # Compute JVPs along each probe direction
                        jvp_vectors = []
                        for pi in range(n_probes):
                            cxt_p = cxt_opt + delta * probes[pi]
                            et_p = self.model(cxt_p, y, t)
                            nfe_count += 1
                            jvp_p = ((et_p - et_at_cxt) / delta).view(bs, -1)
                            jvp_vectors.append(jvp_p)
                        # Stack into matrix (n_probes, d) and compute SVD for first sample
                        J = torch.stack([jv[0] for jv in jvp_vectors], dim=0)  # (n_probes, d)
                        svd_vals = torch.linalg.svdvals(J).cpu().numpy().tolist()
                        step_log["jacobian_svd"] = svd_vals
                        # Effective rank: how many singular values needed for 90% of energy
                        sv = np.array(svd_vals)
                        energy = np.cumsum(sv ** 2) / max(np.sum(sv ** 2), 1e-10)
                        eff_rank_90 = int(np.searchsorted(energy, 0.9)) + 1
                        eff_rank_99 = int(np.searchsorted(energy, 0.99)) + 1
                        step_log["jacobian_eff_rank_90"] = eff_rank_90
                        step_log["jacobian_eff_rank_99"] = eff_rank_99

                    log_data.append(step_log)

                u_t_prev = u_t.clone()
                t_prev, s_prev = t, s

                if did_avg:
                    # AVG already computed xt_next, x0_pred, et_control — use them directly
                    xt = xt_next
                else:
                    cxt = apply_control(xt, u_t)
                    if _last_et is not None and reuse_last_forward:
                        # Reuse the last forward pass from GN inner loop
                        et_control = _last_et
                    else:
                        et_control = self.model(cxt, y, t)
                        nfe_count += 1
                    x0_pred = self.diffusion.predict_x_from_eps(cxt, et_control, t)

                    x0_pred = torch.clamp(x0_pred, -1, 1)
                    xt = (
                        alpha_s.sqrt() * x0_pred
                        + c1 * torch.randn_like(xt)
                        + c2 * et_control
                    )

                # Idea 3: Resampling / time-travel
                noise_frac = ti / max(ts[-1], 1)
                do_resample = (resample_mode != "none" and noise_frac > 0.5
                               and ti % resample_interval == 0 and si > 0)
                if do_resample:
                    # Re-noise: forward diffuse from x0_pred back to noise level t
                    with torch.no_grad():
                        xt_renoised = alpha_t.sqrt() * x0_pred + (1 - alpha_t).sqrt() * torch.randn_like(xt)
                        et_re = self.model(xt_renoised, y, t)
                        nfe_count += 1
                        x0_re = self.diffusion.predict_x_from_eps(xt_renoised, et_re, t)
                        x0_re = torch.clamp(x0_re, -1, 1)
                    u_re = torch.zeros_like(xt).requires_grad_(True)
                    opt_re = torch.optim.Adam([u_re], lr=current_lr)
                    for _ in range(self.M):
                        with torch.enable_grad():
                            cxt_re = self.F(xt_renoised, u_re, **kwargs)
                            et_re2 = self.model(cxt_re, y, t)
                            nfe_count += 1
                            x0_re2 = self.diffusion.predict_x_from_eps(cxt_re, et_re2, t)
                            x0_re2 = torch.clamp(x0_re2, -1, 1)
                            c_re = w_terminal * ((y_0 - self.H.H(x0_re2)) ** 2).view(bs, -1).sum(dim=1)
                            opt_re.zero_grad()
                            c_re.sum().backward()
                        opt_re.step()
                    with torch.no_grad():
                        cxt_re = self.F(xt_renoised, u_re.detach(), **kwargs)
                        et_re_final = self.model(cxt_re, y, t)
                        nfe_count += 1
                        x0_pred = self.diffusion.predict_x_from_eps(cxt_re, et_re_final, t)
                        x0_pred = torch.clamp(x0_pred, -1, 1)
                        xt = alpha_s.sqrt() * x0_pred + c1 * torch.randn_like(xt) + c2 * et_re_final
                    if kwargs["dist"].get_rank() == 0:
                        print(f"Diffusion step: {ti} [Resample] Re-did step")

                uts.append(u_t.cpu())

            xt_s.append(xt.cpu())
            x0_s.append(x0_pred.cpu())

            # Plot to wandb
            if kwargs["dist"].get_rank() == 0:
                if self.cfg.exp.use_wandb:
                    xo = postprocess(x0_pred).cpu()

                    deg_image = postprocess(
                        get_degreadation_image(y_0, self.H, self.cfg)
                    ).cpu()

                    if self.cfg.exp.use_wandb:
                        comparison = torch.cat(
                            [x_orig.cpu()[0], deg_image[0], xo[0]], dim=2
                        )
                        comparison_image = comparison.permute(1, 2, 0).detach().numpy()

                        wandb.log(
                            {
                                f"Comparison": wandb.Image(
                                    comparison_image,
                                    caption=f"Original | {self.cfg.deg.name} | x_0pred",
                                )
                            }
                        )
                # Plot u_t images
                if self.cfg.algo.plot_u:
                    save_path = get_save_folder("u_t")
                    ut_plot_file = self.plot_images(
                        u_t.cpu(), step=i, time=ti, save_path=save_path, name="u_t"
                    )
                    if self.cfg.exp.use_wandb:
                        wandb.log({f"u_t Step {i}": wandb.Image(ut_plot_file)})

        # Save control diagnostics to JSON
        if kwargs["dist"].get_rank() == 0 and len(log_data) > 0:
            log_dir = os.path.join(
                self.cfg.exp.root, self.cfg.exp.samples_root, "ut_logs"
            )
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, f"ut_diagnostics.json")
            summary = {"total_nfe": nfe_count, "steps": log_data}
            with open(log_path, "w") as f:
                json.dump(summary, f, indent=2)

        return list(reversed(xt_s)), list(reversed(x0_s))

    def initialize_ut(self, ut, i, **kwargs):
        init_control = self.cfg.algo.init_control

        if init_control == "zero":
            return torch.zeros_like(ut)
        elif init_control == "random":
            return torch.randn_like(ut)

        elif "causal" in init_control:
            if i == 0:
                if "zero" in init_control:
                    return torch.zeros_like(ut)
                else:  # causal_random
                    return torch.randn_like(ut)

            if "rescaled" in init_control:
                # Rescale by ratio of control weights between steps
                # This accounts for the changing kappa_t across timesteps
                rescale = kwargs.get("rescale_factor", 1.0)
                return ut * rescale
            else:
                return ut

        elif init_control == "closedform":
            # Initialize u_t with the closed-form SVD solution of the linearized problem
            x0_uncond = kwargs.get("x0_uncond", None)
            y_0 = kwargs.get("y_0", None)
            alpha_t = kwargs.get("alpha_t", None)
            w_terminal = kwargs.get("w_terminal", 50.0)
            if x0_uncond is not None and y_0 is not None and alpha_t is not None:
                bs = x0_uncond.size(0)
                gamma = self.gamma_t
                H = self.H
                x0_flat = x0_uncond.view(bs, -1)
                y_flat = y_0.view(bs, -1)
                residual_meas = y_flat - H.H(x0_flat)
                r = H.Ut(residual_meas)
                sigma = H.singulars()
                alpha_val = alpha_t.view(bs, 1)
                lam = getattr(self.cfg.algo, "cf_init_lam", 0.0)
                coeff = w_terminal * gamma / alpha_val.sqrt()
                denom = lam + w_terminal * (gamma ** 2) / alpha_val * (sigma ** 2).unsqueeze(0)
                denom = denom.clamp(min=1e-10)
                u_svd = coeff * sigma.unsqueeze(0) * r / denom
                u_cf = H.V(H.add_zeros(u_svd)).view_as(ut)
                return u_cf.detach()
            return torch.zeros_like(ut)

        elif init_control == "dps_direction":
            # Initialize u_t in the DPS gradient direction: -A^T(y - A x0_hat)
            # This gives the control a head start in the direction DPS would use
            x0_uncond = kwargs.get("x0_uncond", None)
            y_0 = kwargs.get("y_0", None)
            if x0_uncond is not None and y_0 is not None:
                residual = y_0 - self.H.H(x0_uncond)
                grad_dir = self.H.Ht(residual).view_as(ut)
                grad_norm = grad_dir.view(ut.size(0), -1).norm(dim=1, keepdim=True)
                grad_norm = grad_norm.view(-1, 1, 1, 1).clamp(min=1e-10)
                # Scale to have similar magnitude as typical u_t (small)
                return grad_dir / grad_norm * 0.1
            return torch.zeros_like(ut)

    def initialize(self, x, y, ts, **kwargs):
        """
        random: Initialization with x_T ~ N(0, 1)
        guided: Initialization with x_T ~ DDPM(H^(y_0)) - Only for Linear IP
        """
        init_scheme = self.cfg.algo.init_xT
        if self.cfg.deg.name in ["bid"] and init_scheme == "guided":
            raise ValueError(
                f"Guided initialization not supported for degradation {self.cfg.deg.name}"
            )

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

        elif init_scheme == "bridge":
            # Direction 4: Same as guided (A^+ y noised to t=T)
            # For inpainting: observed pixels start at noised true values
            # For SR: starts from noised bicubic upsampling
            y_0 = kwargs["y_0"]
            H = self.H
            n = x.size(0)
            x_0 = H.H_pinv(y_0).view(*x.size()).detach()
            ti = ts[-1]
            t = torch.ones(n).to(x.device).long() * ti
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            return alpha_t.sqrt() * x_0 + (1 - alpha_t).sqrt() * torch.randn_like(x_0)


@register_module(category="algo", name="ndtm_latent")
class NDTMLatent(NDTM):
    """NDTM with control in UNet bottleneck space instead of pixel space.

    Instead of u_t in R^{3x256x256} added to x_t before the UNet,
    we optimize u_t in R^{512x8x8} added to the UNet bottleneck h_t.
    The decoder maps it back to pixel space, keeping the perturbation on-manifold.

    The encoder runs once per timestep; only the decoder runs per inner step.
    """

    def sample(self, x, y, ts, **kwargs):
        x_orig = x.clone()
        x = self.initialize(x, y, ts, **kwargs)
        y_0 = kwargs["y_0"]
        bs = x.size(0)
        xt = x

        ss = [-1] + list(ts[:-1])
        xt_s = [xt.cpu()]
        x0_s = []

        u_t = None  # Will be initialized on first encode
        u_t_prev = None
        log_data = []
        nfe_count = 0

        for i, (ti, si) in enumerate(zip(reversed(ts), reversed(ss))):
            t = torch.ones(bs).to(x.device).long() * ti
            s = torch.ones(bs).to(x.device).long() * si
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            alpha_s = self.diffusion.alpha(s).view(-1, 1, 1, 1)
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()

            w_terminal = self.cfg.algo.w_terminal
            w_score = self._get_score_weight(self.cfg.algo.w_score, t, s, **kwargs)
            w_control = self._get_control_weight(self.cfg.algo.w_control, t, s)

            # Encode x_t to bottleneck (once per timestep)
            with torch.no_grad():
                h_t, hs, emb = self.model.encode(xt, y, t)
                # Save skip connections (they get popped during decode, so we need copies)
                hs_backup = [h.clone() for h in hs]

            # Unconditional decode for reference
            with torch.no_grad():
                et = self.model.decode(h_t, [h.clone() for h in hs_backup], emb, xt.dtype)
            nfe_count += 1
            x0_uncond = self.diffusion.predict_x_from_eps(xt, et, t)
            x0_uncond = torch.clamp(x0_uncond, -1, 1)

            # Multi-level control: bottleneck + top skip connections
            n_skip_levels = getattr(self.cfg.algo, "n_skip_levels", 0)
            current_lr = self.get_learning_rate(self.u_lr, i, len(ts))
            loss_type = getattr(self.cfg.algo, "loss_type", "proxy")
            h_t_detached = h_t.detach()

            # Initialize bottleneck control
            if u_t is None or self.cfg.algo.init_control == "zero":
                u_t = torch.zeros_like(h_t)
            elif "causal" in self.cfg.algo.init_control and i == 0:
                u_t = torch.zeros_like(h_t)

            ut_clone = u_t.clone().detach().requires_grad_(True)
            opt_params = [ut_clone]

            # Initialize skip connection controls (top n_skip_levels)
            skip_controls = []
            if n_skip_levels > 0:
                for si_idx in range(n_skip_levels):
                    # hs_backup is ordered encoder-first; decoder pops from end
                    skip_shape = hs_backup[-(si_idx + 1)].shape
                    sc = torch.zeros(skip_shape, device=xt.device, requires_grad=True)
                    skip_controls.append(sc)
                    opt_params.append(sc)

            latent_opt = getattr(self.cfg.algo, "latent_optimizer", "adam")
            if latent_opt == "sgd":
                optimizer = torch.optim.SGD(opt_params, lr=current_lr, momentum=0.9)
            else:
                optimizer = torch.optim.Adam(opt_params, lr=current_lr)

            # Auxiliary losses at intermediate decoder layers
            aux_blocks = getattr(self.cfg.algo, "aux_loss_blocks", [])
            aux_weight = getattr(self.cfg.algo, "aux_loss_weight", 1.0)

            # Initialize projection heads (frozen random 1×1 convs) on first use
            if aux_blocks and not hasattr(self, "_aux_projections"):
                self._aux_projections = {}
                # Block shapes: {1: 512×16, 3: 512×32, 5: 256×64, ...}
                block_channels = {1: 512, 3: 512, 5: 256, 7: 256, 9: 128}
                for blk in aux_blocks:
                    ch = block_channels.get(blk, 256)
                    proj = torch.nn.Conv2d(ch, 3, 1, bias=False).to(xt.device)
                    proj.requires_grad_(False)
                    # Xavier init for reasonable scale
                    torch.nn.init.xavier_uniform_(proj.weight)
                    self._aux_projections[blk] = proj

            use_fixed_point = latent_opt == "fixed_point"

            if use_fixed_point:
                # Gradient-free fixed-point iteration:
                # 1. Decode h+u -> eps -> x0_pred via Tweedie
                # 2. DPS correction on x0: x0_corr = x0 + lr * A^T(y - A*x0)
                # 3. Convert to noisy: x_t_corr = sqrt(a)*x0_corr + sqrt(1-a)*eps
                # 4. Re-encode x_t_corr to get FULL new representation (h + skips)
                # 5. Use corrected h and skips for next iteration
                # No backpropagation through the decoder needed.
                fp_hs = [h.clone() for h in hs_backup]  # mutable skip connections
                for m_step in range(self.M):
                    with torch.no_grad():
                        h_controlled = self.F(h_t_detached, ut_clone)
                        et_control = self.model.decode(
                            h_controlled, [h.clone() for h in fp_hs], emb, xt.dtype
                        )
                        nfe_count += 1

                        x0_pred = self.diffusion.predict_x_from_eps(xt, et_control, t)
                        x0_pred = torch.clamp(x0_pred, -1, 1)

                        # DPS correction on x0 (clean estimate)
                        residual = y_0 - self.H.H(x0_pred)
                        grad_x0 = self.H.Ht(residual.view(bs, -1)).view_as(xt)
                        x0_corrected = x0_pred + current_lr * grad_x0
                        x0_corrected = torch.clamp(x0_corrected, -1, 1)

                        # Convert corrected x0 back to noisy x_t
                        xt_corrected = (
                            alpha_t.sqrt() * x0_corrected
                            + (1 - alpha_t).sqrt() * et_control
                        )

                        # Re-encode: get FULL representation (h + all skip connections)
                        h_corrected, fp_hs, _ = self.model.encode(xt_corrected, y, t)
                        nfe_count += 1

                        # Update bottleneck perturbation
                        ut_clone = (h_corrected - h_t_detached).detach()

                        c_terminal = ((y_0 - self.H.H(x0_pred)) ** 2).view(bs, -1).sum(dim=1)
                        c_terminal = w_terminal * c_terminal
                        c_score = torch.zeros_like(c_terminal)
                        c_control = torch.zeros_like(c_terminal)

                    if kwargs["dist"].get_rank() == 0:
                        print(
                            f"[Latent-FP] step={ti} m={m_step} "
                            f"Term={c_terminal.mean().item():.1f} "
                            f"|residual|={residual.view(bs,-1).norm(dim=1).mean().item():.2f}"
                        )
                # Store corrected skip connections for the DDIM update
                hs_backup = fp_hs
            else:
                # Gradient-based optimization (Adam/SGD)
                for _ in range(self.M):
                    h_controlled = self.F(h_t_detached, ut_clone)

                    et_control = self.model.decode(
                        h_controlled, [h.clone() for h in hs_backup], emb, xt.dtype
                    )
                    nfe_count += 1

                    x0_pred = self.diffusion.predict_x_from_eps(xt, et_control, t)
                    x0_pred = torch.clamp(x0_pred, -1, 1)

                    if loss_type in ("direct", "jsd", "w2"):
                        mu_uncond = alpha_s.sqrt() * x0_uncond + c2 * et
                        mu_cond = alpha_s.sqrt() * x0_pred + c2 * et_control
                        mu_diff_sq = ((mu_cond - mu_uncond) ** 2).view(bs, -1).sum(dim=1)
                        if loss_type == "direct":
                            sigma_t_sq = self._sigma_t_sq(t, s).view(-1)
                            c_kl = mu_diff_sq / (2 * sigma_t_sq)
                        elif loss_type == "jsd":
                            sigma_t_sq = self._sigma_t_sq(t, s).view(-1)
                            c_kl = mu_diff_sq / (8 * sigma_t_sq)
                        elif loss_type == "w2":
                            c_kl = mu_diff_sq
                        c_score = c_kl
                        c_control = torch.zeros_like(c_score)
                    else:
                        score_diff = ((et - et_control) ** 2).view(bs, -1).sum(dim=1)
                        c_score = w_score * score_diff
                        control_loss = (ut_clone ** 2).view(bs, -1).sum(dim=1)
                        c_control = w_control * control_loss * (self.gamma_t ** 2)

                    # Main terminal loss at full resolution
                    c_terminal = ((y_0 - self.H.H(x0_pred)) ** 2).view(bs, -1).sum(dim=1)
                    c_terminal = w_terminal * c_terminal

                    c_t = c_score + c_control + c_terminal

                    if kwargs["dist"].get_rank() == 0:
                        print(
                            f"[Latent] step={ti} Term={c_terminal.mean().item():.1f} "
                            f"Ctrl={c_control.mean().item():.4f} Score={c_score.mean().item():.4f}"
                        )

                    optimizer.zero_grad()
                    c_t.sum().backward()
                    optimizer.step()

            # DDIM update
            with torch.no_grad():
                u_t = ut_clone.detach()

                if kwargs["dist"].get_rank() == 0:
                    ut_norm = u_t.view(bs, -1).norm(dim=1).mean().item()
                    h_norm = h_t.view(bs, -1).norm(dim=1).mean().item()
                    step_log = {
                        "timestep": ti,
                        "step_index": i,
                        "ut_norm": ut_norm,
                        "h_norm": h_norm,
                        "relative_perturbation": (self.gamma_t * ut_norm) / max(h_norm, 1e-10),
                        "learning_rate": current_lr,
                    }
                    if u_t_prev is not None:
                        temporal_diff = (u_t - u_t_prev).view(bs, -1).norm(dim=1).mean().item()
                        step_log["ut_temporal_diff"] = temporal_diff
                        cos_consecutive = torch.nn.functional.cosine_similarity(
                            u_t.view(bs, -1), u_t_prev.view(bs, -1), dim=1
                        ).mean().item()
                        step_log["ut_cos_consecutive"] = cos_consecutive
                    log_data.append(step_log)

                u_t_prev = u_t.clone()

                # Final decode with optimized control
                h_final = self.F(h_t.detach(), u_t)
                if n_skip_levels > 0:
                    final_skip_ctrls = [sc.detach() for sc in skip_controls] + [None] * (len(hs_backup) - n_skip_levels)
                    et_control = self.model.decode_with_skip_control(
                        h_final, [h.clone() for h in hs_backup], emb,
                        skip_controls=final_skip_ctrls, x_dtype=xt.dtype
                    )
                else:
                    et_control = self.model.decode(
                        h_final, [h.clone() for h in hs_backup], emb, xt.dtype
                    )
                nfe_count += 1
                x0_pred = self.diffusion.predict_x_from_eps(xt, et_control, t)
                x0_pred = torch.clamp(x0_pred, -1, 1)

                xt = (
                    alpha_s.sqrt() * x0_pred
                    + c1 * torch.randn_like(xt)
                    + c2 * et_control
                )

            xt_s.append(xt.cpu())
            x0_s.append(x0_pred.cpu())

        # Save diagnostics
        if kwargs["dist"].get_rank() == 0 and len(log_data) > 0:
            log_dir = os.path.join(
                self.cfg.exp.root, self.cfg.exp.samples_root, "ut_logs"
            )
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "ut_diagnostics.json")
            summary = {"total_nfe": nfe_count, "steps": log_data, "parametrization": "latent"}
            with open(log_path, "w") as f:
                json.dump(summary, f, indent=2)

        return list(reversed(xt_s)), list(reversed(x0_s))
