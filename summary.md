# Variational Control for Guidance in Diffusion Models (OC-Guidance)

**Paper:** [arXiv 2502.03686](https://arxiv.org/abs/2502.03686) — ICML 2025
**Authors:** Kushagra Pandey\*, Farrin Marouf Sofian\*, Felix Draxler, Theofanis Karaletsos, Stephan Mandt

---

## Core Idea

Standard guided diffusion methods modify the score function at each denoising step using gradients from a likelihood/measurement term. This works well for linear inverse problems but struggles with **non-linear degradations** (e.g., motion blur, JPEG compression) because the gradient signal through the non-linear operator becomes unreliable or expensive.

This paper reframes guidance as an **optimal control problem**: instead of perturbing the score function, they introduce an explicit *control signal* $u_t$ at each diffusion step that additively shifts the noisy state $x_t$ before passing it through the denoising network. The control is found by solving a small optimization problem per step, minimizing a cost that balances three terms:

| Term | Meaning |
|---|---|
| **Terminal cost** $c_\text{terminal}$ | How well the denoised prediction $\hat{x}_0$ satisfies the measurement $y$, i.e., $\|y - H(\hat{x}_0)\|^2$ |
| **Score regularization** $c_\text{score}$ | Keeps the controlled state close to the uncontrolled diffusion trajectory (KL-type penalty) |
| **Control regularization** $c_\text{control}$ | Penalizes the magnitude of the control itself, $\|\gamma_t u_t\|^2$ |

---

## Algorithm: NDTM (Non-linear Diffusion Trajectory Modification)

At each diffusion timestep $t \to s$:

1. **Compute uncontrolled noise estimate** $\epsilon_\theta(x_t)$ (detached, used for score regularization).

2. **Optimize the control** $u_t$ for $M$ steps (Adam optimizer):
   - Form controlled state: $\tilde{x}_t = x_t + \gamma_t u_t$
   - Compute controlled noise estimate: $\epsilon_\theta(\tilde{x}_t)$
   - Tweedie denoised estimate: $\hat{x}_0 = \frac{\tilde{x}_t - \sqrt{1-\alpha_t}\,\epsilon_\theta(\tilde{x}_t)}{\sqrt{\alpha_t}}$
   - Aggregate cost: $c_t = w_\text{terminal}\|y - H(\hat{x}_0)\|^2 + w_\text{score}\|\epsilon_\theta(x_t) - \epsilon_\theta(\tilde{x}_t)\|^2 + w_\text{control}\|\gamma_t u_t\|^2$
   - Backpropagate through the UNet to update $u_t$.

3. **DDIM/DDPM update**: use the final optimized $u_t$ to compute the next state $x_s$ via the standard DDIM formula (no further gradient computation).

**Key design choices:**
- `combine_fn`: how $u_t$ enters (currently only `additive`: $\tilde{x}_t = x_t + \gamma_t u_t$).
- `w_score` / `w_control`: weighting schemes — `ddim`, `ddpm`, `zero`, or `ones` — derived from the diffusion schedule coefficients.
- `init_xT`: initialize from noise (`random`) or from the pseudo-inverse of the degradation (`guided`, for linear tasks).
- `init_control`: `zero`, `random`, or `causal-*` (warm-start from previous step's control).
- Linear learning rate decay for $u_t$ over the diffusion trajectory.

---

## Supported Tasks & Baselines

**Inverse problems tackled:**
- Super-resolution (×4)
- Random inpainting
- Non-linear deblurring (motion/Gaussian)
- Blind image deblurring (BID) — kernel unknown

**Baselines included:**
- DDIM (unconditional)
- DDRM (linear, SVD-based)
- DPS (gradient through measurement)
- RED-Diff (regularization by denoising)
- MCG, PGDM (projection-based)
- DMPlug (for blind deblurring)

---

## Codebase Structure

```
oc-guidance/
├── main.py                     # Entry point (Hydra config)
├── algos/
│   ├── ndtm.py                 # Main method (NDTM)
│   ├── ndtm_blind.py           # Variant for blind deblurring
│   ├── ddim.py                 # Base DDIM sampler (NDTM inherits from this)
│   ├── dps.py, reddiff.py, ...  # Baselines
├── utils/
│   ├── combine_fn.py           # Additive control: x̃_t = x_t + γ_t * u_t
│   ├── degredations.py         # All degradation operators (H, H_pinv, SVD)
│   └── ...
├── models/
│   ├── classifier_guidance_model.py
│   └── guided_diffusion/       # ADM UNet (OpenAI)
├── _configs/
│   ├── algo/ndtm.yaml          # Default NDTM hyperparameters
│   ├── deg/                    # Degradation configs
│   └── ...                     # Model/dataset/diffusion configs
├── scripts/
│   ├── method_scripts/         # Exact scripts used in paper experiments
│   └── baseline_scripts/       # Matching baseline scripts
├── datasets/                   # ImageNet, FFHQ, CelebA-HQ loaders
└── eval/                       # PSNR, FID, Inception Score
```

---

## Setup

```bash
git clone git@github.com:czi-ai/oc-guidance.git
cd oc-guidance

# Option A: Conda
conda env create -f environment.yml
conda activate oc-guidance

# Option B: pip
conda create -n oc-guidance python=3.11 && conda activate oc-guidance
pip install -r requirements.txt
```

---

## Running Experiments

### 1. Generate metadata

```bash
python generate_meta.py   # update meta_path in config accordingly
```

### 2. Download checkpoints

| Dataset | Source |
|---|---|
| ImageNet 256×256 (unconditional) | [ADM](https://github.com/openai/guided-diffusion) |
| FFHQ 256×256 (unconditional) | [DPS](https://github.com/DPS2022/diffusion-posterior-sampling) |

Place checkpoints under `ckpts/imagenet/model.pt` and `ckpts/ffhq/model.pt` (or update `exp.ckpt_root`).

### 3. Download data

```bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli download --repo-type dataset ILSVRC/imagenet-1k \
    ILSVRC2012_img_val.tar --local-dir <your_data_path>
```

Image lists used in the paper are in `misc/`:
- `sr3_top1k.txt` — 1000 ImageNet images (all tasks except BID)
- `sr3_top100.txt` — 100 ImageNet images (BID only)

### 4. Run inference

Using a pre-made script (recommended):
```bash
sh scripts/method_scripts/non_linear_deblur/imagenet/ndtm.sh
```

Or manually (example: non-linear deblurring on ImageNet):
```bash
python main.py \
    --config-name=imagenet256_uncond \
    diffusion=ddpm algo=ndtm deg=non-linear_deblur \
    loader=imagenet256_ddrm \
    algo.M=2 algo.u_lr=0.01 algo.u_lr_scheduler=linear \
    algo.eta=0.1 algo.w_terminal=50.0 \
    algo.w_score=ddim algo.w_control=ddim \
    algo.init_xT=guided algo.init_control=zero \
    algo.combine_fn.name=additive algo.combine_fn.gamma_t=4.0 \
    exp.t_start=0 exp.t_end=600 exp.num_steps=50 \
    exp.root=/path/to/root exp.ckpt_root=/path/to/ckpts \
    exp.samples_root=/path/to/save
```

All hyperparameters used in the paper are encoded directly in the shell scripts under `scripts/`.

---

## Key Hyperparameters

| Parameter | Role |
|---|---|
| `M` | Number of Adam steps per diffusion timestep (typically 2–3) |
| `u_lr` | Learning rate for control optimization |
| `u_lr_scheduler` | `linear` (decays to 0) or `const` |
| `w_terminal` | Weight on measurement fidelity loss |
| `w_score` / `w_control` | Weighting scheme for regularization terms (`ddim`, `ddpm`, `zero`, `ones`) |
| `gamma_t` | Scale of control injection ($\tilde{x}_t = x_t + \gamma_t u_t$) |
| `init_xT` | `random` (Gaussian noise) or `guided` (from $H^\dagger y$) |
| `init_control` | `zero`, `random`, `causal_zero`, `causal_random` |
| `eta` | DDIM stochasticity (0 = deterministic, 1 = DDPM) |
| `t_start/t_end` | Diffusion timestep range |
| `num_steps` | Number of denoising steps |

---

## Citation

```bibtex
@misc{pandey2025variationalcontrolguidancediffusion,
  title     = {Variational Control for Guidance in Diffusion Models},
  author    = {Kushagra Pandey and Farrin Marouf Sofian and Felix Draxler and Theofanis Karaletsos and Stephan Mandt},
  year      = {2025},
  eprint    = {2502.03686},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url       = {https://arxiv.org/abs/2502.03686},
}
```
