from abc import ABC, abstractmethod


class Combine_fn(ABC):
    def __init__(self, gamma_t=None):
        self.gamma_t = gamma_t

    @abstractmethod
    def forward(self, xt, ut, t=None, **kwargs):
        pass

    def __call__(self, xt, ut, t=None, **kwargs):
        return self.forward(xt, ut, t=t, **kwargs)


class Additive(Combine_fn):
    def forward(self, xt, ut, t=None, **kwargs):
        gamma_t = self.gamma_t(t) if callable(self.gamma_t) else self.gamma_t
        return xt + (gamma_t * ut if gamma_t is not None else ut)


class LatentAdditive(Combine_fn):
    """Additive control in UNet bottleneck space.

    Instead of perturbing x_t in pixel space, we perturb the bottleneck
    features h_t. The control u_t has shape (B, 512, 8, 8) matching the
    UNet bottleneck. This keeps the controlled state on-manifold since
    the decoder maps it back to valid pixel space.

    Usage: the NDTM algorithm calls self.F(xt, u_t, ...) which returns
    the controlled input. For latent mode, we store the bottleneck features
    and skip connections, perturb h, and return them for the decoder.
    """
    def forward(self, h, ut, t=None, **kwargs):
        gamma_t = self.gamma_t(t) if callable(self.gamma_t) else self.gamma_t
        return h + (gamma_t * ut if gamma_t is not None else ut)


class Affine(Combine_fn):
    """Affine control: x_controlled = (1 + gamma * a_t) * x_t + gamma * b_t.

    The control ut has double the channels of x_t: first half is a_t (scale),
    second half is b_t (shift). This is strictly richer than additive (which
    is the special case a_t=0).
    """
    def forward(self, xt, ut, t=None, **kwargs):
        gamma_t = self.gamma_t(t) if callable(self.gamma_t) else self.gamma_t
        C = xt.shape[1]
        a_t = ut[:, :C]  # scale component
        b_t = ut[:, C:]   # shift component
        if gamma_t is not None:
            return (1 + gamma_t * a_t) * xt + gamma_t * b_t
        return (1 + a_t) * xt + b_t
