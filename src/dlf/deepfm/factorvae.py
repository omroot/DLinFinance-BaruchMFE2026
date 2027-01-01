"""
FactorVAE (Duan, Wang, Zhang & Li, AAAI 2022), slides 57-69, at notebook scale.

Modules (paper equation numbers in brackets):

* FeatureExtractor  [4]      Linear + LeakyReLU, then a GRU over the last T days
                             -> one embedding e_i per stock.
* FactorEncoder     [6-8]    softmax portfolio weights from e, portfolio returns
                             from the realised y, mapping -> posterior (mu, sigma).
                             Training only: the one module that sees the future.
* FactorDecoder     [10-12]  alpha layer (mu_alpha, sigma_alpha), linear beta
                             layer, return distribution
                             mu_y = mu_alpha + beta mu_z,
                             sigma_y^2 = sigma_alpha^2 + beta^2 sigma_z^2.
* FactorPredictor   [14-16]  K attention heads with learned queries and
                             ReLU-of-cosine weights -> prior (mu, sigma).

Loss [17]: -1/N sum_i log p(y_i | x, z_post) + gamma KL(q(z|x,y) || p(z|x)).

A matching simulator (`simulate_daily_panel`) produces a daily panel whose
factor means are partly predictable from history, so a forecasting prior has
something to learn.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn


# ---------------------------------------------------------------------------
# Simulated daily panel
# ---------------------------------------------------------------------------

@dataclass
class DailyPanel:
    feats: np.ndarray        # (S, N, C) features observed at the close of day s
    y: np.ndarray            # (S, N) return of day s (percent)
    mu_true: np.ndarray      # (S, N) E[y_s | info at s-1]
    sd_true: np.ndarray      # (S, N) sd[y_s | info at s-1]
    Z: np.ndarray            # (S, K) factor returns
    beta: np.ndarray         # (S, N, K) true exposures
    window: int

    def samples(self, days: np.ndarray):
        """History windows ending at day s and the target y_{s+1}.

        Returns x: (len(days), N, T, C) and y: (len(days), N).
        """
        T = self.window
        x = np.stack([self.feats[s - T + 1: s + 1].transpose(1, 0, 2) for s in days])
        return x, self.y[days + 1]


def simulate_daily_panel(N: int = 100, S: int = 1600, window: int = 20,
                         seed: int = 0, phi=(0.0, 0.3, 0.3),
                         z_vol=(1.0, 1.0, 1.0), alpha_strength: float = 0.05,
                         idio_vol: float = 2.0, char_noise: float = 0.5) -> DailyPanel:
    """A daily factor panel with K = 3 factors, in percent.

        y_{i,s} = alpha_i + beta_i' z_s + sigma_i eps_{i,s}
        z_{k,s} = phi_k z_{k,s-1} + z_vol_k u_{k,s}            (factor momentum)
        beta_i  = (1 + 0.25 c1,  tanh(1.5 c2),  0.8 tanh(2 c3))
        alpha_i = alpha_strength * c4                          (an anomaly)
        sigma_i = idio_vol * exp(0.35 c1)                      (heteroskedastic)

    c_i are four slowly moving latent characteristics. The model sees the
    stock's own daily return and a noisy copy of c (C = 5 features).
    """
    rng = np.random.default_rng(seed)
    phi, z_vol = np.asarray(phi), np.asarray(z_vol)
    K = len(phi)
    rho = 0.995
    c = np.empty((S, N, 4))
    c[0] = rng.standard_normal((N, 4))
    for s in range(1, S):
        c[s] = rho * c[s - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal((N, 4))

    # exposures, intercepts and idiosyncratic vol use characteristics known at s-1
    c_lag = np.vstack([c[:1], c[:-1]])
    beta = np.stack([1 + 0.25 * c_lag[..., 0],
                     np.tanh(1.5 * c_lag[..., 1]),
                     0.8 * np.tanh(2 * c_lag[..., 2])], axis=-1)
    alpha = alpha_strength * c_lag[..., 3]
    sig = idio_vol * np.exp(0.35 * c_lag[..., 0])

    Z = np.zeros((S, K))
    for s in range(1, S):
        Z[s] = phi * Z[s - 1] + z_vol * rng.standard_normal(K)
    z_mean = np.vstack([np.zeros((1, K)), phi * Z[:-1]])     # E[z_s | s-1]

    eps = rng.standard_t(5, size=(S, N)) / np.sqrt(5 / 3)    # unit variance
    y = alpha + np.einsum("snk,sk->sn", beta, Z) + sig * eps
    mu_true = alpha + np.einsum("snk,sk->sn", beta, z_mean)
    sd_true = np.sqrt(sig ** 2 + np.einsum("snk,k->sn", beta ** 2, z_vol ** 2))

    feats = np.concatenate([y[..., None],
                            c + char_noise * rng.standard_normal(c.shape)], axis=-1)
    return DailyPanel(feats=feats.astype(np.float32), y=y.astype(np.float32),
                      mu_true=mu_true, sd_true=sd_true, Z=Z, beta=beta, window=window)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class FeatureExtractor(nn.Module):
    def __init__(self, C: int, H: int):
        super().__init__()
        self.proj = nn.Linear(C, H)
        self.gru = nn.GRU(H, H, batch_first=True)

    def forward(self, x):                       # x: (B, N, T, C)
        B, N, T, C = x.shape
        h = Fn.leaky_relu(self.proj(x.reshape(B * N, T, C)))
        _, hT = self.gru(h)                     # hT: (1, B*N, H)
        return hT[0].reshape(B, N, -1)          # e: (B, N, H)


class FactorEncoder(nn.Module):
    """Posterior q(z | x, y): learned long-only portfolios of realised returns."""

    def __init__(self, H: int, M: int, K: int):
        super().__init__()
        self.portfolio = nn.Linear(H, M)
        self.mu = nn.Linear(M, K)
        self.sigma = nn.Linear(M, K)

    def forward(self, e, y):                    # e: (B,N,H), y: (B,N)
        a = torch.softmax(self.portfolio(e), dim=1)      # weights over stocks
        y_p = torch.einsum("bnm,bn->bm", a, y)           # M portfolio returns
        return self.mu(y_p), Fn.softplus(self.sigma(y_p)) + 1e-4


class FactorDecoder(nn.Module):
    """alpha and beta layers; returns the distribution of y given z."""

    def __init__(self, H: int, K: int):
        super().__init__()
        self.alpha_h = nn.Linear(H, H)
        self.alpha_mu = nn.Linear(H, 1)
        self.alpha_sigma = nn.Linear(H, 1)
        self.beta = nn.Linear(H, K)

    def forward(self, e, mu_z, sigma_z):
        h = Fn.leaky_relu(self.alpha_h(e))
        mu_a = self.alpha_mu(h).squeeze(-1)
        sd_a = Fn.softplus(self.alpha_sigma(h)).squeeze(-1) + 1e-4
        beta = self.beta(e)                                   # (B, N, K)
        mu_y = mu_a + torch.einsum("bnk,bk->bn", beta, mu_z)
        var_y = sd_a ** 2 + torch.einsum("bnk,bk->bn", beta ** 2, sigma_z ** 2)
        return mu_y, var_y.sqrt(), beta


class FactorPredictor(nn.Module):
    """Prior p(z | x): K heads of ReLU-cosine attention with learned queries."""

    def __init__(self, H: int, K: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(K, H))
        self.key = nn.Linear(H, H, bias=False)
        self.value = nn.Linear(H, H, bias=False)
        self.dist_h = nn.Linear(H, H)
        self.mu = nn.Linear(H, 1)
        self.sigma = nn.Linear(H, 1)

    def attention_weights(self, e):
        k = self.key(e)                                           # (B, N, H)
        cos = torch.einsum("kh,bnh->bkn", Fn.normalize(self.query, dim=-1),
                           Fn.normalize(k, dim=-1))
        w = torch.relu(cos)
        return w / (w.sum(-1, keepdim=True) + 1e-6)               # (B, K, N)

    def forward(self, e):
        a = self.attention_weights(e)
        h = torch.einsum("bkn,bnh->bkh", a, self.value(e))       # one summary per head
        h = Fn.leaky_relu(self.dist_h(h))
        return self.mu(h).squeeze(-1), Fn.softplus(self.sigma(h)).squeeze(-1) + 1e-4


class FactorVAE(nn.Module):
    def __init__(self, C: int, H: int = 32, K: int = 3, M: int = 16):
        super().__init__()
        self.extractor = FeatureExtractor(C, H)
        self.encoder = FactorEncoder(H, M, K)
        self.decoder = FactorDecoder(H, K)
        self.predictor = FactorPredictor(H, K)

    def predict(self, x):
        """Test-time graph (slide 65): no encoder, prior factors only."""
        e = self.extractor(x)
        mu_z, sd_z = self.predictor(e)
        mu_y, sd_y, _ = self.decoder(e, mu_z, sd_z)
        return mu_y, sd_y


def gaussian_nll(y, mu, sd):
    return (torch.log(sd) + 0.5 * ((y - mu) / sd) ** 2).mean()


def kl_gaussians(mu_q, sd_q, mu_p, sd_p):
    """KL(N(mu_q, sd_q^2) || N(mu_p, sd_p^2)), summed over factors (slide 64)."""
    return (torch.log(sd_p / sd_q) + (sd_q ** 2 + (mu_q - mu_p) ** 2) / (2 * sd_p ** 2)
            - 0.5).sum(-1).mean()


def factorvae_loss(model: FactorVAE, x, y, gamma: float = 1.0, mode: str = "teacher"):
    """mode='teacher': the paper's loss (reconstruction from z_post + gamma KL).
    mode='prior':   FactorVAE-prior ablation, NLL of y under the prior factors.
    """
    e = model.extractor(x)
    mu_pr, sd_pr = model.predictor(e)
    if mode == "prior":
        mu_y, sd_y, _ = model.decoder(e, mu_pr, sd_pr)
        nll = gaussian_nll(y, mu_y, sd_y)
        return nll, {"nll": nll.item(), "kl": 0.0}
    mu_po, sd_po = model.encoder(e, y)
    # The decoder is linear-Gaussian in z, so p(y | x, z_post) is integrated in
    # closed form (eq. 12): no sampled z is needed for this term.
    mu_y, sd_y, _ = model.decoder(e, mu_po, sd_po)
    nll = gaussian_nll(y, mu_y, sd_y)
    kl = kl_gaussians(mu_po, sd_po, mu_pr, sd_pr)
    return nll + gamma * kl, {"nll": nll.item(), "kl": kl.item()}


class GRUBaseline(nn.Module):
    """Same feature extractor, no factor structure: e -> MLP -> mean return."""

    def __init__(self, C: int, H: int = 32):
        super().__init__()
        self.extractor = FeatureExtractor(C, H)
        self.head = nn.Sequential(nn.Linear(H, H), nn.LeakyReLU(), nn.Linear(H, 1))

    def predict(self, x):
        mu = self.head(self.extractor(x)).squeeze(-1)
        return mu, torch.ones_like(mu)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def rank_ic(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Daily Spearman correlation across stocks. pred, y: (days, N)."""
    def ranks(a):
        return a.argsort(1).argsort(1).astype(float)
    rp, ry = ranks(pred), ranks(y)
    rp -= rp.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    return (rp * ry).sum(1) / np.sqrt((rp ** 2).sum(1) * (ry ** 2).sum(1))


@torch.no_grad()
def predict_days(model, panel: DailyPanel, days: np.ndarray, batch: int = 64):
    model.eval()
    mus, sds = [], []
    for i in range(0, len(days), batch):
        x, _ = panel.samples(days[i:i + batch])
        mu, sd = model.predict(torch.from_numpy(x))
        mus.append(mu.numpy())
        sds.append(sd.numpy())
    return np.concatenate(mus), np.concatenate(sds)


def train_model(model, panel: DailyPanel, train_days, valid_days, mode="teacher",
                gamma=1.0, epochs=40, batch=16, lr=1e-3, patience=8, seed=0,
                verbose=False):
    """Train FactorVAE ('teacher' / 'prior') or the GRU baseline ('mse').

    Early stopping on validation Rank IC, the metric the paper reports.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y_val = panel.y[valid_days + 1]
    best, best_state, wait, hist = -np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(train_days)
        logs = []
        for i in range(0, len(order), batch):
            x, y = panel.samples(order[i:i + batch])
            x, y = torch.from_numpy(x), torch.from_numpy(y)
            if mode == "mse":
                mu, _ = model.predict(x)
                loss = ((mu - y) ** 2).mean()
                info = {"nll": loss.item(), "kl": 0.0}
            else:
                loss, info = factorvae_loss(model, x, y, gamma, mode)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            logs.append(info)
        mu_val, _ = predict_days(model, panel, valid_days)
        ic = rank_ic(mu_val, y_val).mean()
        hist.append({"epoch": ep, "valid_ic": ic,
                     "nll": np.mean([l["nll"] for l in logs]),
                     "kl": np.mean([l["kl"] for l in logs])})
        if verbose:
            print(f"epoch {ep:2d}  nll {hist[-1]['nll']:.3f}  kl {hist[-1]['kl']:.3f}  "
                  f"valid IC {ic:.4f}")
        if ic > best:
            best, best_state, wait = ic, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist
