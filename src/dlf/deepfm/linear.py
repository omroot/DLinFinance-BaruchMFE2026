"""
Linear factor models for the Week 4 notebooks: static PCA and IPCA.

Everything here is plain numpy and follows the derivations on the slides:

* ``StaticPCA``         slides 10-11: loadings = top-K eigenvectors of R'R/T
                        (uncentred, scaled so B'B/N = I), factors = cross-
                        sectional regression of each month on the loadings.
* ``managed_portfolios`` slide 26: x_t = (Z'Z)^{-1} Z' r_t.
* ``IPCA``              slides 23-26: Kelly, Pruitt & Su (2019) by alternating
                        least squares, written in terms of the managed
                        portfolios x_t and weights W_t = Z'Z.

Missing returns are NaN. Every routine uses whichever stocks exist in a month.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Metrics (slide 40). Uncentred: the benchmark is a forecast of zero.
# ---------------------------------------------------------------------------

def r2_uncentred(R: np.ndarray, R_hat: np.ndarray) -> float:
    """1 - sum (r - r_hat)^2 / sum r^2 over non-missing stock-months."""
    m = ~np.isnan(R)
    return 1.0 - np.sum((R[m] - R_hat[m]) ** 2) / np.sum(R[m] ** 2)


def expanding_mean(F: np.ndarray, F_history: np.ndarray | None = None) -> np.ndarray:
    """lambda_{t-1}: the mean of all factor estimates strictly before t.

    ``F_history`` (optional) holds earlier months (e.g. the training block),
    so the first test month already has a premium estimate.
    """
    hist = np.zeros((0, F.shape[1])) if F_history is None else F_history
    full = np.vstack([hist, F])
    csum = np.cumsum(full, axis=0)
    counts = np.arange(1, len(full) + 1)[:, None]
    means = csum / counts                               # mean up to and incl. s
    lam = np.vstack([np.zeros((1, F.shape[1])), means[:-1]])  # strictly before
    return lam[len(hist):]


# ---------------------------------------------------------------------------
# Static PCA
# ---------------------------------------------------------------------------

class StaticPCA:
    """Static latent factor model r_t = B f_t + e_t estimated by PCA.

    Requires a balanced training panel (impute first if needed).
    """

    def __init__(self, K: int):
        self.K = K

    def fit(self, R: np.ndarray) -> "StaticPCA":
        T, N = R.shape
        M = R.T @ R / T                                   # uncentred second moment
        evals, evecs = np.linalg.eigh(M)
        order = np.argsort(evals)[::-1]
        self.eigenvalues_ = evals[order]
        self.B = np.sqrt(N) * evecs[:, order[: self.K]]   # B'B / N = I_K
        self.F_train = self.factors(R)
        return self

    def factors(self, R: np.ndarray) -> np.ndarray:
        """f_t = (B'B)^{-1} B' r_t, month by month, on available stocks."""
        T = R.shape[0]
        F = np.zeros((T, self.K))
        for t in range(T):
            m = ~np.isnan(R[t])
            Bt = self.B[m]
            F[t] = np.linalg.lstsq(Bt, R[t, m], rcond=None)[0]
        return F

    def fitted(self, R: np.ndarray) -> np.ndarray:
        return self.factors(R) @ self.B.T

    def predicted(self, R: np.ndarray) -> np.ndarray:
        """B lambda_{t-1}, lambda = expanding mean of factor estimates."""
        lam = expanding_mean(self.factors(R), self.F_train)
        return lam @ self.B.T


# ---------------------------------------------------------------------------
# Managed portfolios
# ---------------------------------------------------------------------------

def managed_portfolios(Z: np.ndarray, R: np.ndarray):
    """x_t = (Z_t' Z_t)^{-1} Z_t' r_t on the stocks alive in month t.

    Returns
    -------
    Xm : (T, P) managed-portfolio returns
    Wm : (T, P, P) weight matrices Z_t' Z_t
    ZR : (T, P) Z_t' r_t   (= W_t x_t)
    """
    T, N, P = Z.shape
    Xm = np.zeros((T, P))
    Wm = np.zeros((T, P, P))
    ZR = np.zeros((T, P))
    for t in range(T):
        m = ~np.isnan(R[t])
        Zt, rt = Z[t, m], R[t, m]
        Wm[t] = Zt.T @ Zt
        ZR[t] = Zt.T @ rt
        Xm[t] = np.linalg.solve(Wm[t], ZR[t])
    return Xm, Wm, ZR


# ---------------------------------------------------------------------------
# IPCA
# ---------------------------------------------------------------------------

class IPCA:
    """Instrumented PCA (Kelly, Pruitt & Su, 2019) by alternating least squares.

        r_{i,t} = z_{i,t-1}' Gamma_alpha + z_{i,t-1}' Gamma_beta f_t + e_{i,t}

    With ``intercept=False`` (default) Gamma_alpha = 0: the restricted,
    "characteristics are covariances" model.
    """

    def __init__(self, K: int, intercept: bool = False,
                 max_iter: int = 500, tol: float = 1e-8):
        self.K = K
        self.intercept = intercept
        self.max_iter = max_iter
        self.tol = tol

    # -- the two ALS steps (slide 26) ---------------------------------------
    @staticmethod
    def _step_factors(G_beta, g_alpha, Wm, ZR):
        """A. fix Gamma: f_t = (G'W_tG)^{-1} G'(W_t x_t - W_t g_alpha)."""
        T = Wm.shape[0]
        K = G_beta.shape[1]
        F = np.zeros((T, K))
        for t in range(T):
            lhs = G_beta.T @ Wm[t] @ G_beta
            rhs = G_beta.T @ (ZR[t] - Wm[t] @ g_alpha)
            F[t] = np.linalg.solve(lhs, rhs)
        return F

    @staticmethod
    def _step_gamma(F_aug, Wm, ZR):
        """B. fix f: vec(G') = (sum W_t kron f f')^{-1} sum (W_t x_t) kron f."""
        T, P, _ = Wm.shape
        Ka = F_aug.shape[1]
        lhs = np.zeros((P * Ka, P * Ka))
        rhs = np.zeros(P * Ka)
        for t in range(T):
            f = F_aug[t]
            lhs += np.kron(Wm[t], np.outer(f, f))
            rhs += np.kron(ZR[t], f)
        vec = np.linalg.solve(lhs, rhs)
        return vec.reshape(P, Ka)                 # row p = Gamma[p, :]

    def fit(self, Z: np.ndarray, R: np.ndarray, verbose: bool = False) -> "IPCA":
        Xm, Wm, ZR = managed_portfolios(Z, R)
        T, P = Xm.shape
        K = self.K

        # start: Gamma from PCA of the managed portfolios
        evals, evecs = np.linalg.eigh(Xm.T @ Xm / T)
        G_beta = evecs[:, np.argsort(evals)[::-1][:K]]
        g_alpha = np.zeros(P)

        rr = np.nansum(R ** 2)
        n_obs = np.sum(~np.isnan(R))
        self.loss_path_ = []
        for it in range(self.max_iter):
            F = self._step_factors(G_beta, g_alpha, Wm, ZR)
            F_aug = np.column_stack([F, np.ones(T)]) if self.intercept else F
            G = self._step_gamma(F_aug, Wm, ZR)
            G_new = G[:, :K]
            g_alpha_new = _orthogonalise(G[:, K], G_new) if self.intercept else np.zeros(P)
            change = max(np.abs(G_new - G_beta).max(), np.abs(g_alpha_new - g_alpha).max())
            G_beta, g_alpha = G_new, g_alpha_new
            self.loss_path_.append(self._loss(G_beta, g_alpha, Wm, ZR, rr, n_obs))
            if verbose and it % 10 == 0:
                print(f"iter {it:3d}  loss {self.loss_path_[-1]:.6f}  dGamma {change:.2e}")
            if change < self.tol:
                break
        self.n_iter_ = it + 1

        F = self._step_factors(G_beta, g_alpha, Wm, ZR)
        self.Gamma, self.F_train = self._normalise(G_beta, F)
        self.gamma_alpha = g_alpha
        # residuals of the managed portfolios, used by the bootstrap test
        self._Xm, self._Wm, self._ZR = Xm, Wm, ZR
        return self

    @staticmethod
    def _loss(G_beta, g_alpha, Wm, ZR, rr, n_obs):
        """Mean squared stock-level error, from the managed-portfolio sums.

        sum_t ||r_t - Z_t g_t||^2 = sum r'r - 2 g_t'Z_t'r_t + g_t'Z_t'Z_t g_t,
        with g_t = Gamma_alpha + Gamma_beta f_t.
        """
        F = IPCA._step_factors(G_beta, g_alpha, Wm, ZR)
        g = g_alpha + F @ G_beta.T                       # (T, P)
        sse = rr - 2 * np.sum(g * ZR) + np.einsum("tp,tpq,tq->", g, Wm, g)
        return sse / n_obs

    @staticmethod
    def _normalise(G, F):
        """Gamma'Gamma = I, F'F/T diagonal & decreasing, factor means positive (slide 25)."""
        # 1. orthonormalise Gamma
        L = np.linalg.cholesky(G.T @ G)               # G'G = L L'
        G1 = G @ np.linalg.inv(L.T)
        F1 = F @ L                                    # G f = G1 (L' f)
        # 2. rotate so that the factor second moment is diagonal
        evals, U = np.linalg.eigh(F1.T @ F1 / len(F1))
        U = U[:, np.argsort(evals)[::-1]]
        G2, F2 = G1 @ U, F1 @ U
        # 3. sign convention: positive factor means
        s = np.sign(F2.mean(axis=0))
        s[s == 0] = 1.0
        return G2 * s, F2 * s

    # -- using the fitted model ---------------------------------------------
    def betas(self, Z: np.ndarray) -> np.ndarray:
        """beta_{i,t-1} = Gamma' z_{i,t-1}, shape (T, N, K)."""
        return Z @ self.Gamma

    def factors(self, Z: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Out-of-sample factors: cross-sectional regression on the betas."""
        _, Wm, ZR = managed_portfolios(Z, R)
        return self._step_factors(self.Gamma, self.gamma_alpha, Wm, ZR)

    def fitted(self, Z: np.ndarray, R: np.ndarray) -> np.ndarray:
        F = self.factors(Z, R)
        return Z @ self.gamma_alpha + np.einsum("tnk,tk->tn", self.betas(Z), F)

    def predicted(self, Z: np.ndarray, R: np.ndarray) -> np.ndarray:
        """z'Gamma_alpha + beta' lambda_{t-1}, lambda = expanding factor mean."""
        lam = expanding_mean(self.factors(Z, R), self.F_train)
        return Z @ self.gamma_alpha + np.einsum("tnk,tk->tn", self.betas(Z), lam)


def _orthogonalise(g_alpha, G_beta):
    """Project Gamma_alpha off span(Gamma_beta) (KPS identification).

    Without this, Gamma_alpha + Gamma_beta c and f_t - c fit equally well.
    """
    coef = np.linalg.lstsq(G_beta, g_alpha, rcond=None)[0]
    return g_alpha - G_beta @ coef


def ipca_alpha_test(Z: np.ndarray, R: np.ndarray, K: int, n_boot: int = 200,
                    seed: int = 0, max_iter: int = 200) -> dict:
    """Bootstrap test of H0: Gamma_alpha = 0 (Kelly, Pruitt & Su, 2019, Sec. 3).

    W_alpha = Gamma_alpha' Gamma_alpha from the unrestricted model. The null
    distribution comes from a wild residual bootstrap of the managed
    portfolios: x*_t = Gamma_beta f_t + q_t d_t, with d_t the unrestricted
    residuals and q_t ~ Student-t(5) rescaled to unit variance.
    """
    rng = np.random.default_rng(seed)
    unres = IPCA(K, intercept=True, max_iter=max_iter).fit(Z, R)
    W_alpha = float(unres.gamma_alpha @ unres.gamma_alpha)

    Xm, Wm = unres._Xm, unres._Wm
    T = len(Xm)
    F = unres.F_train
    fit_beta = F @ unres.Gamma.T                       # (T, P) Gamma_beta f_t
    resid = Xm - unres.gamma_alpha - fit_beta          # d_t

    W_boot = np.empty(n_boot)
    for b in range(n_boot):
        q = rng.standard_t(5, size=T) / np.sqrt(5 / 3)
        idx = rng.integers(0, T, size=T)
        X_star = fit_beta + q[:, None] * resid[idx]
        ZR_star = np.einsum("tpq,tq->tp", Wm, X_star)
        W_boot[b] = _alpha_stat_from_managed(Wm, ZR_star, X_star, K, max_iter)
    return {"W_alpha": W_alpha, "W_boot": W_boot,
            "p_value": float(np.mean(W_boot >= W_alpha)),
            "gamma_alpha": unres.gamma_alpha}


def _alpha_stat_from_managed(Wm, ZR, Xm, K, max_iter, tol=1e-6):
    """Unrestricted IPCA run directly on (W_t, W_t x_t); returns W_alpha."""
    T, P = Xm.shape
    evals, evecs = np.linalg.eigh(Xm.T @ Xm / T)
    G_beta = evecs[:, np.argsort(evals)[::-1][:K]]
    g_alpha = np.zeros(P)
    for _ in range(max_iter):
        F = IPCA._step_factors(G_beta, g_alpha, Wm, ZR)
        G = IPCA._step_gamma(np.column_stack([F, np.ones(T)]), Wm, ZR)
        g_new = _orthogonalise(G[:, K], G[:, :K])
        change = max(np.abs(G[:, :K] - G_beta).max(), np.abs(g_new - g_alpha).max())
        G_beta, g_alpha = G[:, :K], g_new
        if change < tol:
            break
    return float(g_alpha @ g_alpha)
