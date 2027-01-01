"""
The conditional autoencoder of Gu, Kelly & Xiu (2021), slides 30-38.

    beta_{i,t-1} = g(z_{i,t-1}; theta)        beta network, shared by all stocks
    f_t          = b + W x_t                  factor network, one linear layer
    r_hat_{i,t}  = beta_{i,t-1}' f_t          no intercept

``x_t`` is either the P characteristic-managed portfolios (the real-data
design) or the true factor inputs of the simulation (the paper's simulation
design); slide 48 compares the two.

Training follows the paper (slide 37): squared error + LASSO penalty on the
weights, Adam, batch normalisation on hidden layers, early stopping on the
validation block, and an ensemble over random seeds that averages
*predictions*, never loadings.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .linear import managed_portfolios

# Hidden-layer widths of the model zoo (slide 34).
CA_ARCHITECTURES = {
    "CA0": (),
    "CA1": (32,),
    "CA2": (32, 16),
    "CA3": (32, 16, 8),
}


class ConditionalAutoencoder(nn.Module):
    def __init__(self, P: int, K: int, hidden=(32, 16), factor_in: int | None = None,
                 batch_norm: bool = True):
        super().__init__()
        layers, d = [], P
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            d = h
        layers.append(nn.Linear(d, K))                # last layer linear
        self.beta_net = nn.Sequential(*layers)
        self.factor_net = nn.Linear(factor_in or P, K)

    def betas(self, Z: torch.Tensor) -> torch.Tensor:
        """Z: (..., P) -> betas (..., K). Batch norm sees all stock-months at once."""
        shape = Z.shape[:-1]
        return self.beta_net(Z.reshape(-1, Z.shape[-1])).reshape(*shape, -1)

    def factors(self, X: torch.Tensor) -> torch.Tensor:
        return self.factor_net(X)

    def forward(self, Z: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """Z: (T, N, P), X: (T, Pin) -> fitted returns (T, N)."""
        return torch.einsum("tnk,tk->tn", self.betas(Z), self.factors(X))

    def l1_penalty(self) -> torch.Tensor:
        return sum(p.abs().sum() for n, p in self.named_parameters() if "weight" in n
                   and p.dim() > 1)


def count_parameters(model: nn.Module) -> dict:
    """Weights + biases of the beta and factor networks (batch norm excluded),
    the count used on slide 35."""
    beta = sum(m.weight.numel() + m.bias.numel() for m in model.beta_net
               if isinstance(m, nn.Linear))
    fac = model.factor_net.weight.numel() + model.factor_net.bias.numel()
    return {"beta network": beta, "factor network": fac, "total": beta + fac}


@dataclass
class CAConfig:
    hidden: tuple = (32, 16)
    K: int = 3
    l1: float = 1e-5            # omega, LASSO weight
    lr: float = 3e-3
    max_epochs: int = 2000
    patience: int = 100
    batch_norm: bool = True
    n_seeds: int = 5
    factor_input: str = "managed"   # 'managed' or 'true'


def _tensors(Z, R, X):
    Zt = torch.tensor(Z, dtype=torch.float32)
    mask = ~np.isnan(R)
    Rt = torch.tensor(np.nan_to_num(R), dtype=torch.float32)
    Mt = torch.tensor(mask, dtype=torch.float32)
    Xt = torch.tensor(X, dtype=torch.float32)
    return Zt, Rt, Mt, Xt


def factor_inputs(panel, Z=None, R=None, kind: str = "managed") -> np.ndarray:
    """x_t for every month: managed portfolios or the simulation's true inputs."""
    if kind == "true":
        return panel.X
    Z = panel.Z if Z is None else Z
    R = panel.R if R is None else R
    return managed_portfolios(Z, R)[0]


def train_ca(Z, R, X, Z_val, R_val, X_val, cfg: CAConfig, seed: int = 0,
             return_history: bool = False):
    """Full-batch training of one conditional autoencoder with early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Ztr, Rtr, Mtr, Xtr = _tensors(Z, R, X)
    Zva, Rva, Mva, Xva = _tensors(Z_val, R_val, X_val)
    model = ConditionalAutoencoder(Z.shape[-1], cfg.K, cfg.hidden, X.shape[-1],
                                   cfg.batch_norm)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    best, best_state, wait = np.inf, None, 0
    hist = {"train": [], "valid": []}
    for epoch in range(cfg.max_epochs):
        model.train()
        opt.zero_grad()
        err = ((Rtr - model(Ztr, Xtr)) ** 2 * Mtr).sum() / Mtr.sum()
        loss = err + cfg.l1 * model.l1_penalty()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val = (((Rva - model(Zva, Xva)) ** 2 * Mva).sum() / Mva.sum()).item()
        hist["train"].append(err.item())
        hist["valid"].append(val)
        if val < best - 1e-9:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    model.best_epoch_ = int(np.argmin(hist["valid"]))
    return (model, hist) if return_history else model


class CAEnsemble:
    """Train ``n_seeds`` conditional autoencoders; average their predictions."""

    def __init__(self, cfg: CAConfig):
        self.cfg = cfg

    def fit(self, panel, Z_override=None):
        tr, va = panel.block("train"), panel.block("valid")
        Z = panel.Z if Z_override is None else Z_override
        X = factor_inputs(panel, Z, kind=self.cfg.factor_input)
        self.models = [train_ca(Z[tr], panel.R[tr], X[tr], Z[va], panel.R[va], X[va],
                                self.cfg, seed=s) for s in range(self.cfg.n_seeds)]
        # premia: each seed's own training-period factor mean (its own rotation)
        with torch.no_grad():
            Xtr = torch.tensor(X[tr], dtype=torch.float32)
            self.F_train = [m.factors(Xtr).numpy() for m in self.models]
        return self

    def _per_model(self, Z, X):
        Zt = torch.tensor(Z, dtype=torch.float32)
        Xt = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            return [(m.betas(Zt).numpy(), m.factors(Xt).numpy()) for m in self.models]

    def fitted(self, Z, X) -> np.ndarray:
        """Ensemble average of beta' f_t (total R^2)."""
        outs = self._per_model(Z, X)
        return np.mean([np.einsum("tnk,tk->tn", b, f) for b, f in outs], axis=0)

    def predicted(self, Z, X) -> np.ndarray:
        """Ensemble average of beta' lambda_{t-1} (predictive R^2).

        lambda_{t-1} = expanding mean of the model's factors, starting from
        the training block, so only information before t is used.
        """
        from .linear import expanding_mean
        outs = self._per_model(Z, X)
        preds = []
        for (b, f), Ftr in zip(outs, self.F_train):
            lam = expanding_mean(f, Ftr)
            preds.append(np.einsum("tnk,tk->tn", b, lam))
        return np.mean(preds, axis=0)
