"""SINDYc baseline for the buildings dataset (windowed forecasting).

One sparse model per target building for the rate of change of indoor temperature,

    (T[t+1] - T[t]) / dt = Theta(T, x, dT, dx) . xi ,

where Theta holds all monomials up to ``degree`` of the state T[t], the inputs x[t] (diffuse
solar, direct solar, outdoor temperature, u) and their last changes dT = T[t] - T[t-1] and
dx = x[t] - x[t-1]; xi comes from sequentially thresholded least squares (STLSQ).

The last changes (one delay) stand in for the building's hidden thermal mass: indoor
temperature jumps within one step when u changes and then drifts slowly, which no equation in
T[t] and x[t] alone can describe. Inputs act from their own row on (u[t+1] has no effect on
T[t+1] in the random-walk data), so both horizons use the same equation and horizon 1 needs
no unknown input.

Scaling: variables are standardised with the building's training mean and std, each library
column is standardised again, and the rate is divided by its std. A coefficient is then "std
of dT/dt per std of the term", so one threshold means the same for every building. The
constant term is never thresholded.

Divergence: at every step the state is clipped to the training range of T widened by
``CLIP_MARGIN`` K on both sides, so a rollout is always finite. ``n_clipped`` counts the
clipped steps.
"""

import itertools
import os

os.environ.setdefault("NUMBA_NUM_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "1"))

import numpy as np
from numba import njit, prange

INPUTS = [0, 1, 2, 4]  # data channels, in the order of the covariates
TARGET = 3
_BASE = ["T", "solar_dif", "solar_dir", "T_out", "u"]
NAMES = _BASE + [f"d_{name}" for name in _BASE]
CLIP_MARGIN = 20.0  # K; wide enough for summer, which Oct-Dec data does not show
# Ridge added to the correlation matrix. Under PI control u = setpoint - T, so T and u can be exactly collinear and
# plain least squares may return an unstable T term that u cancels in training; the rollout then blows up.
RIDGE = 1e-2
MAX_ITER = 25


def terms(degree):
    """Monomials as tuples of variable indices, without the constant."""
    return [t for d in range(1, degree + 1) for t in itertools.combinations_with_replacement(range(len(NAMES)), d)]


def stlsq(gram, rhs, threshold):
    """Sequentially thresholded least squares on normal equations, for a batch of problems.

    gram (n, p, p), rhs (n, p): correlations of standardised terms and target. Returns (n, p).
    """
    active = np.einsum("npp->np", gram) > 0.5  # a term that is constant in training has no variance
    eye = np.eye(rhs.shape[1])
    for _ in range(MAX_ITER):
        mask = active[:, :, None] & active[:, None, :]
        system = np.where(mask, gram, 0.0) + eye * np.where(active, RIDGE, 1.0)[:, :, None]
        coef = np.linalg.solve(system, np.where(active, rhs, 0.0)[..., None])[..., 0]
        keep = active & (np.abs(coef) >= threshold)
        if (keep == active).all():
            break
        active = keep
    return np.where(active, coef, 0.0)


@njit(parallel=True, cache=True)
def _rollout(t0, x0, future, c0, coef, first, second, mean, std, low, high, horizon):
    """Recursive rollout.

    t0 (w, 2, n) and x0 (w, 2, n, 4): the last two rows of the lookback; future (w, h, n, 4), of which the last row is
    not needed; coef (p, n) of the monomials z[first] * z[second] (second = -1: linear). Returns (prediction, clipped steps).
    """
    n_w, _, n = t0.shape
    out = np.empty((n_w, horizon, n), dtype=np.float32)
    clipped = 0
    for w in prange(n_w):
        temp, change = np.empty(n), np.empty(n)
        x, x_old = np.empty((4, n)), np.empty((4, n))
        z, rate = np.empty((10, n)), np.empty(n)
        count = 0
        for i in range(n):
            temp[i] = t0[w, 1, i]
            change[i] = temp[i] - t0[w, 0, i]
            for k in range(4):
                x_old[k, i], x[k, i] = x0[w, 0, i, k], x0[w, 1, i, k]
        for h in range(horizon):
            for i in range(n):
                z[0, i] = (temp[i] - mean[0, i]) / std[0, i]
                z[5, i] = (change[i] - mean[5, i]) / std[5, i]
            for k in range(4):
                for i in range(n):
                    z[k + 1, i] = (x[k, i] - mean[k + 1, i]) / std[k + 1, i]
                    z[k + 6, i] = (x[k, i] - x_old[k, i] - mean[k + 6, i]) / std[k + 6, i]
            rate[:] = c0
            for p in range(len(first)):
                a, c = z[first[p]], coef[p]
                if second[p] < 0:
                    for i in range(n):
                        rate[i] += c[i] * a[i]
                else:
                    b = z[second[p]]
                    for i in range(n):
                        rate[i] += c[i] * a[i] * b[i]
            for i in range(n):
                new = temp[i] + rate[i]
                bounded = min(max(new, low[i]), high[i])
                count += bounded != new
                change[i] = bounded - temp[i]
                temp[i] = bounded
                out[w, h, i] = bounded
            if h + 1 < horizon:
                for i in range(n):
                    for k in range(4):
                        x_old[k, i], x[k, i] = x[k, i], future[w, h, i, k]
        clipped += count
    return out, clipped


class SINDYc:
    setting_independent = False

    def __init__(self, config, group):
        self.degree = int(config["model"]["degree"])
        self.threshold = float(config["model"]["threshold"])
        if self.degree not in (1, 2):
            raise ValueError("degree must be 1 or 2")
        if not group.few_shot:
            raise ValueError("SINDYc needs data of the target building: few-shot groups only")
        self.horizon = int(group.horizon)
        self.n_clipped = 0

    def fit(self, train_data):
        data = np.asarray(train_data[-1], dtype=np.float64)  # (time, building, channel); sources are ignored
        base = data[:, :, [TARGET, *INPUTS]]
        variables = np.concatenate([base[1:-1], np.diff(base, axis=0)[:-1]], axis=2)  # (t, n, 10)
        rate = np.diff(data[1:, :, TARGET], axis=0)

        self.mean, self.std = variables.mean(0).T, _safe_std(variables).T  # (10, n)
        z = (variables - self.mean.T) / self.std.T
        self.terms = terms(self.degree)
        theta = np.stack([np.prod(z[:, :, list(t)], axis=2) for t in self.terms], axis=2)  # (t, n, p)
        t_mean, t_std = theta.mean(0), _safe_std(theta)
        r_mean, r_std = rate.mean(0), _safe_std(rate)
        theta = ((theta - t_mean) / t_std).transpose(1, 0, 2)
        target = ((rate - r_mean) / r_std).T
        gram = theta.transpose(0, 2, 1) @ theta / len(rate)
        rhs = (theta.transpose(0, 2, 1) @ target[..., None])[..., 0] / len(rate)
        self.coef = stlsq(gram, rhs, self.threshold)  # (n, p), standardised

        # coefficients of the plain monomials of z, in K per step
        raw = self.coef / t_std * r_std[:, None]
        self.c0 = r_mean - (raw * t_mean).sum(1)
        self.raw = raw.T  # (p, n)
        temp = data[:, :, TARGET]
        self.low, self.high = temp.min(0) - CLIP_MARGIN, temp.max(0) + CLIP_MARGIN

    def predict(self, lookback, covariates, buildings):
        i = np.asarray(buildings)
        end = lookback[:, -2:]
        future = lookback[:, :1, :, :4] if self.horizon == 1 else covariates  # not read at horizon 1
        used = [p for p in range(len(self.terms)) if (self.raw[p, i] != 0).any()]
        pairs = np.array([(*self.terms[p], -1)[:2] for p in used], dtype=np.int64).reshape(-1, 2)
        pred, clipped = _rollout(
            end[..., TARGET], end[..., INPUTS], future, self.c0[i], self.raw[np.ix_(used, i)], pairs[:, 0], pairs[:, 1],
            self.mean[:, i], self.std[:, i], self.low[i], self.high[i], self.horizon,
        )
        self.n_clipped += int(clipped)
        if clipped:
            print(f"SINDYc: {clipped} of {pred.size} rollout steps clipped", flush=True)
        return pred

    def equations(self):
        """Active terms per building, with standardised coefficients."""
        names = ["*".join(NAMES[v] for v in t) for t in self.terms]
        return [{names[p]: float(c) for p, c in enumerate(row) if c != 0} for row in self.coef]


def _safe_std(values):
    """Std over time; 1 where a column is constant, so it standardises to 0."""
    std = values.std(0)
    return np.where(std < 1e-8, 1.0, std)
