"""
Simulated return panels for the Week 4 (Deep Factor Models) notebooks.

`simulate_gkx_panel` follows the design of Gu, Kelly & Xiu (2021), Section 4,
which the lecture uses as its running example (slides 46-48):

    r_{i,t} = beta(c_{i,t-1})' f_t + eps_{i,t},     f_t = lambda + W x_t + eta_t

* N stocks, T months, P characteristics, 3 true factors.
* Characteristics are persistent AR(1) series, rank-normalised to [-1, 1]
  across stocks every month.
* Only the first three characteristics enter the true betas; the other P - 3
  are noise inputs.
* Idiosyncratic noise is Student-t with 5 degrees of freedom.

Timing convention used everywhere in this package
-------------------------------------------------
``C`` has shape (T + 1, N, P). ``C[t]`` is known at the end of month t, so the
return of month t (``R[t - 1]`` with zero-based return index) is explained by
``C[t - 1]``. To keep indexing simple the simulator returns ``Z = C[:-1]``,
already aligned so that ``Z[t]`` is the characteristic matrix that predicts
``R[t]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Panel:
    """A simulated panel, aligned so that Z[t] predicts R[t]."""

    Z: np.ndarray            # (T, N, P) characteristics known before month t
    R: np.ndarray            # (T, N) excess returns of month t (NaN = missing)
    F: np.ndarray            # (T, K) true factor returns
    X: np.ndarray            # (T, Kx) true factor inputs x_t
    B: np.ndarray            # (T, N, K) true conditional betas
    lam: np.ndarray          # (K,) true factor risk premia E[f_t]
    alpha: np.ndarray        # (T, N) true intercepts (zero unless requested)
    case: str
    splits: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return self.R.shape[0]

    @property
    def N(self) -> int:
        return self.R.shape[1]

    @property
    def P(self) -> int:
        return self.Z.shape[2]

    def block(self, name: str) -> slice:
        """Slice of months for 'train', 'valid' or 'test'."""
        return self.splits[name]


def cs_rank(a: np.ndarray, axis: int = 0) -> np.ndarray:
    """Cross-sectional rank mapped to [-1, 1]: 2 * rank / (N + 1) - 1."""
    n = a.shape[axis]
    ranks = a.argsort(axis=axis).argsort(axis=axis) + 1
    return 2.0 * ranks / (n + 1) - 1.0


def simulate_characteristics(T: int, N: int, P: int, rng: np.random.Generator,
                             rho_range=(0.9, 1.0)) -> np.ndarray:
    """Persistent AR(1) characteristics, rank-normalised each month.

    Returns an array of shape (T + 1, N, P): one extra month so that the
    first return has a lagged characteristic.
    """
    rho = rng.uniform(*rho_range, size=P)
    raw = np.empty((T + 1, N, P))
    raw[0] = rng.standard_normal((N, P))
    innov_sd = np.sqrt(1.0 - rho ** 2)
    for t in range(1, T + 1):
        raw[t] = rho * raw[t - 1] + innov_sd * rng.standard_normal((N, P))
    return cs_rank(raw, axis=1)


def true_betas(C: np.ndarray, case: str) -> np.ndarray:
    """True exposure map beta(c) of the GKX simulation (slide 46).

    (a) linear:     (1.2 c1,  c2,       0.8 c3)
    (b) nonlinear:  (c1^2,    2 c1 c2,  0.6 sign(c3))
    """
    c1, c2, c3 = C[..., 0], C[..., 1], C[..., 2]
    if case == "linear":
        return np.stack([1.2 * c1, c2, 0.8 * c3], axis=-1)
    if case == "nonlinear":
        return np.stack([c1 ** 2, 2.0 * c1 * c2, 0.6 * np.sign(c3)], axis=-1)
    raise ValueError(f"unknown case {case!r}")


def simulate_gkx_panel(case: str = "linear", N: int = 200, T: int = 180,
                       P: int = 50, seed: int = 0,
                       factor_vol: float = 0.10,
                       lam=(0.04, 0.04, 0.04),
                       eta_vol: float = 0.01,
                       noise_scale: float = 0.1, noise_df: float = 5.0,
                       alpha_strength: float = 0.0,
                       p_missing: float = 0.0) -> Panel:
    """Simulate the GKX (2021) Section-4 panel.

    Parameters
    ----------
    case : 'linear' or 'nonlinear' true beta map.
    factor_vol : std of the factor inputs' contribution W x_t.
    lam : factor risk premia, E[f_t].
    eta_vol : std of the part of f_t not spanned by x_t.
    noise_scale, noise_df : scale and dof of the Student-t idiosyncratic noise.
    alpha_strength : if > 0, adds a characteristic-driven intercept
        alpha_{i,t} = alpha_strength * c_{4,i,t-1}, i.e. an "anomaly" on the
        fourth characteristic (which carries no beta). Used for the alpha test.
    p_missing : fraction of stock-months set to NaN (unbalanced panel).
    """
    rng = np.random.default_rng(seed)
    C = simulate_characteristics(T, N, P, rng)
    Z = C[:-1]                                     # Z[t] predicts R[t]
    B = true_betas(Z, case)                        # (T, N, 3)
    K = B.shape[-1]

    lam = np.asarray(lam, dtype=float)
    X = rng.standard_normal((T, K))                # true factor inputs
    W = factor_vol * np.eye(K)
    F = lam + X @ W.T + eta_vol * rng.standard_normal((T, K))

    eps = noise_scale * rng.standard_t(noise_df, size=(T, N))
    alpha = alpha_strength * Z[..., 3] if alpha_strength > 0 else np.zeros((T, N))
    R = alpha + np.einsum("tnk,tk->tn", B, F) + eps

    if p_missing > 0:
        R = R.copy()
        R[rng.uniform(size=R.shape) < p_missing] = np.nan

    third = T // 3
    splits = {"train": slice(0, third),
              "valid": slice(third, 2 * third),
              "test": slice(2 * third, T)}
    return Panel(Z=Z, R=R, F=F, X=X, B=B, lam=lam, alpha=alpha,
                 case=case, splits=splits)
