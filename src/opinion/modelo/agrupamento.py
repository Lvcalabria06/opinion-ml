"""
Agrupadores de perfis de gosto (CC3 e CC4): K-means (baseline), hierárquico (Ward) e GMM.

Os três expõem a mesma interface: `tribos` (tribo de cada pessoa), `pertenca` (quanto a pessoa
pertence a cada tribo, linhas somam 1), `centros_` e `wcss`. Usuários novos são posicionados pelo
modelo já treinado, sem reagrupar.

Pertença no K-means e no hierárquico: softmax(−d²/τ) das distâncias aos centros (τ pequeno ≈ tribo
única; τ grande ≈ pertença espalhada). No GMM: as probabilidades do próprio modelo.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

TIPOS = ("kmeans", "hierarquico", "gmm")


def _dist2(X: np.ndarray, centros: np.ndarray) -> np.ndarray:
    return ((X[:, None, :] - centros[None, :, :]) ** 2).sum(axis=2)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Agrupador:
    def __init__(self, tipo: str, k: int, tau: float = 0.05, semente: int = 7, **params):
        if tipo not in TIPOS:
            raise ValueError(f"tipo deve ser um de {TIPOS}, não {tipo!r}")
        self.tipo, self.k, self.tau, self.semente, self.params = tipo, int(k), float(tau), semente, params
        self.centros_: np.ndarray | None = None
        self._gmm: GaussianMixture | None = None

    def fit(self, X: np.ndarray) -> "Agrupador":
        X = np.asarray(X, dtype=float)
        if self.tipo == "kmeans":
            self.centros_ = KMeans(self.k, n_init=10, random_state=self.semente).fit(X).cluster_centers_
        elif self.tipo == "hierarquico":
            r = AgglomerativeClustering(self.k, linkage=self.params.get("linkage", "ward")).fit_predict(X)
            self.centros_ = np.vstack([X[r == t].mean(axis=0) for t in range(self.k)])
        else:
            self._gmm = GaussianMixture(self.k, covariance_type=self.params.get("covariance_type", "diag"),
                                        n_init=3, random_state=self.semente, reg_covar=1e-4).fit(X)
            self.centros_ = self._gmm.means_
        return self

    def pertenca(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self._gmm is not None:
            return self._gmm.predict_proba(X)
        return _softmax(-_dist2(X, self.centros_) / self.tau)

    def tribos(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self._gmm is not None:
            return self._gmm.predict(X)
        return _dist2(X, self.centros_).argmin(axis=1)

    def wcss(self, X: np.ndarray) -> float:
        """Soma dos quadrados das distâncias de cada pessoa ao centro da sua tribo."""
        X = np.asarray(X, dtype=float)
        d = _dist2(X, self.centros_)
        return float(d[np.arange(len(X)), self.tribos(X)].sum())
