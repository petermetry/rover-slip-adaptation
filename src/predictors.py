"""Slip predictors that see (slope, measured slip) pairs one at a time.
Each has predict(slopes) -> mean, std  and  update(slope, slip)."""

import numpy as np

GRID = np.linspace(-12, 28, 81)


class Offline:
    """Mean and spread of the pre-training curves, never updated."""

    def __init__(self, bank):
        self.m, self.s = bank.mean(0), bank.std(0)

    def predict(self, a):
        return np.interp(a, GRID, self.m), np.hypot(np.interp(a, GRID, self.s), 0.04)

    def update(self, a, y):
        pass


class Basis:
    """Functional PCA of the pre-training curves: curve = mean + sum w_i b_i, w ~ N(0, diag(lam))."""

    def __init__(self, bank, k=6):
        self.m = bank.mean(0)
        U, S, Vt = np.linalg.svd(bank - self.m, full_matrices=False)
        self.b, self.lam = Vt[:k], S[:k] ** 2 / len(bank)
        self.res = np.sqrt(((bank - self.m - (bank - self.m) @ self.b.T @ self.b) ** 2).mean(0))

    def phi(self, a):
        return np.stack([np.interp(a, GRID, b) for b in self.b], -1)

    def mean(self, a):
        return np.interp(a, GRID, self.m)

    def r(self, a):
        return np.interp(a, GRID, self.res)


class BLR:
    """Bayesian linear regression on the PCA basis.  forget < 1 discounts old data towards the prior."""

    def __init__(self, B, noise, forget=1.0):
        self.B, self.noise, self.f = B, noise, forget
        self.P0 = np.diag(1 / B.lam)
        self.reset()

    def reset(self):
        self.P, self.q = self.P0.copy(), np.zeros(len(self.P0))

    def predict(self, a):
        F = self.B.phi(np.atleast_1d(a))
        C = np.linalg.inv(self.P)
        return np.clip(self.B.mean(a) + F @ (C @ self.q), 0, 0.95), np.sqrt(
            np.einsum("ij,jk,ik->i", F, C, F) + self.B.r(a) ** 2 + self.noise**2
        )

    def update(self, a, y):
        f, w = self.B.phi(a), 1 / (self.noise**2 + self.B.r(a) ** 2)
        self.P = self.f * self.P + (1 - self.f) * self.P0 + w * np.outer(f, f)
        self.q = self.f * self.q + w * f * (y - self.B.mean(a))


class ChangePoint(BLR):
    """BLR plus a two-sided CUSUM on standardised residuals: an alarm restarts learning from the prior,
    replaying the samples seen since the CUSUM last left zero."""

    def __init__(self, B, noise, h=6.0, k=0.6):
        self.h, self.k = h, k
        self.cp = self.cm = 0.0
        self.buf = []
        self.alarms = []
        self.t = 0
        super().__init__(B, noise)

    def update(self, a, y):
        m, s = self.predict(a)
        z = float((y - m[0]) / s[0])
        self.t += 1
        self.cp, self.cm = max(0, self.cp + z - self.k), max(0, self.cm - z - self.k)
        self.buf = self.buf + [(a, y)] if max(self.cp, self.cm) > 0 else []
        super().update(a, y)
        if max(self.cp, self.cm) > self.h:
            self.reset()
            [BLR.update(self, *d) for d in self.buf]
            self.alarms.append(self.t)
            self.cp = self.cm = 0.0
            self.buf = []


class SoilBank:
    """Bayes filter over a bank of terramechanics curves.  hazard = probability per sample that the soil
    changes, which re-injects the prior and lets the belief move to another curve."""

    def __init__(self, bank, noise, hazard=0.01, disc=0.03):
        self.K, self.n, self.h = bank, np.hypot(noise, disc), hazard
        self.w = np.full(len(bank), 1 / len(bank))

    def curves(self, a):
        a = np.atleast_1d(a)
        i = np.clip((a - GRID[0]) / (GRID[1] - GRID[0]), 0, len(GRID) - 1.001)
        j = i.astype(int)
        f = i - j
        return self.K[:, j] * (1 - f) + self.K[:, j + 1] * f

    def predict(self, a):
        C = self.curves(a)
        m = self.w @ C
        return m, np.sqrt(self.w @ (C - m) ** 2 + self.n**2)

    def prob_above(self, a, lim):
        return self.w @ (self.curves(a) > lim)

    def update(self, a, y):
        w = (1 - self.h) * self.w + self.h / len(self.w)
        r = (y - self.curves(a)[:, 0]) / self.n
        w = w * (np.exp(-0.5 * r * r) + 1e-4)
        self.w = w / w.sum()
