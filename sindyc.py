"""SINDYc baseline for the buildings dataset (windowed forecasting).

Fit a sparse model for the rate of change of indoor temperature. Zero-shot
pools source buildings, and few-shot fits each target's October–December data.

    (T[t+1] - T[t]) / dt = Theta(T, x, dT, dx) . xi ,

where Theta holds all monomials up to ``degree`` of the state T[t], the inputs x[t] (diffuse
solar, direct solar, outdoor temperature, u) and their last changes dT = T[t] - T[t-1] and
dx = x[t] - x[t-1]; xi comes from sequentially thresholded least squares (STLSQ).

``n_changes`` (default 1) is the number of past changes of T and x. The older ones,
T[t-j] - T[t-j-1] and x[t-j] - x[t-j-1] for j = 1 .. n_changes - 1, enter Theta only as linear
terms: with their products, the library of degree 2 would grow to over 1,000 terms.

The past changes stand in for the building's hidden thermal mass: indoor
temperature jumps within one step when u changes and then drifts slowly, which no equation in
T[t] and x[t] alone can describe. Inside a forecast they are computed from the predicted
temperatures. Inputs act from their own row on (u[t+1] has no effect on
T[t+1] in the random-walk data), so both horizons use the same equation and horizon 1 needs
no unknown input.

Scaling: variables are standardised with their fit's training mean and std, each library
column is standardised again, and the rate is divided by its std. A coefficient is then "std
of dT/dt per std of the term", so one threshold means the same for every building. The
constant term is never thresholded.

Ridge: ``ridge`` (default 0.01) is added to the diagonal of the correlation matrix of the terms.
Under PI control u = setpoint - T, so T and u can be exactly collinear and plain least squares may
return an unstable T term that u cancels in training; the rollout then blows up.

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
N_BASE = len(_BASE)
N_PRODUCT = 2 * N_BASE  # the current values and the last changes take part in products; older changes do not
CLIP_MARGIN = 20.0  # K; wide enough for summer, which Oct-Dec data does not show
DEFAULT_N_CHANGES = 1
DEFAULT_RIDGE = 1e-2
MAX_ITER = 25
SOURCE_ROW_BUDGET = 24_000


def variable_names(n_changes):
    """Names of the variables: current values, last changes (d_T), then older changes (d_T_lag1 = T[t-1] - T[t-2])."""
    changes = [f"d_{name}" + (f"_lag{j}" if j else "") for j in range(n_changes) for name in _BASE]
    return _BASE + changes


def terms(degree, n_changes):
    """Monomials as tuples of variable indices, without the constant. Older changes come last, as linear terms."""
    products = [
        t for d in range(1, degree + 1) for t in itertools.combinations_with_replacement(range(N_PRODUCT), d)
    ]
    return products + [(v,) for v in range(N_PRODUCT, N_BASE * (1 + n_changes))]


def library_variables(base, n_changes):
    """Variables of the library, in the order of `variable_names`.

    base (t, n, 5): temperature and inputs. The first row returned belongs to t = n_changes, the first step with enough
    past, and the last one to the second-to-last step, whose rate is still known.
    Returns (t - n_changes - 1, n, 5 + 5 * n_changes).
    """
    last = len(base) - 1
    change = np.diff(base, axis=0)  # change[t - 1] = base[t] - base[t - 1]
    past_changes = [change[n_changes - 1 - j : last - 1 - j] for j in range(n_changes)]
    return np.concatenate([base[n_changes:last], *past_changes], axis=2)


def _source_rows(data, n_changes, seed):
    """Sample source derivative rows from intact series and pool them for one equation."""
    steps, buildings, _ = data.shape
    per_series = steps - n_changes - 1
    count = min(SOURCE_ROW_BUDGET, per_series * buildings)
    edges = np.arange(count + 1, dtype=np.int64) * (per_series * buildings) // count
    sample = np.random.default_rng(seed).integers(edges[:-1], edges[1:])
    building, row = np.divmod(sample, per_series)
    now = row + n_changes
    past = data[(now[:, None] - np.arange(n_changes + 1)), building[:, None]][..., [TARGET, *INPUTS]]
    past = past.astype(np.float64)
    delta = past[:, :-1] - past[:, 1:]
    variables = np.concatenate([past[:, 0], delta.reshape(count, -1)], axis=1)
    rate = data[now + 1, building, TARGET] - past[:, 0, 0]
    return variables[:, None], rate[:, None]


def stlsq(gram, rhs, threshold, ridge):
    """Sequentially thresholded least squares on normal equations, for a batch of problems.

    gram (n, p, p), rhs (n, p): correlations of standardised terms and target. Returns (n, p).
    """
    active = np.einsum("npp->np", gram) > 0.5  # a term that is constant in training has no variance
    eye = np.eye(rhs.shape[1])
    for _ in range(MAX_ITER):
        mask = active[:, :, None] & active[:, None, :]
        system = np.where(mask, gram, 0.0) + eye * np.where(active, ridge, 1.0)[:, :, None]
        coef = np.linalg.solve(system, np.where(active, rhs, 0.0)[..., None])[..., 0]
        keep = active & (np.abs(coef) >= threshold)
        if (keep == active).all():
            break
        active = keep
    return np.where(active, coef, 0.0)


@njit(parallel=True, cache=True)
def _rollout(t0, x0, future, c0, coef, first, second, mean, std, low, high, horizon):
    """Recursive rollout.

    t0 (w, n_changes + 1, n) and x0 (w, n_changes + 1, n, 4): the last rows of the lookback; future (w, h, n, 4), of
    which the last row is not needed; coef (p, n) of the monomials z[first] * z[second] (second = -1: linear).
    Returns (prediction, clipped steps).
    """
    n_w, n_rows, n = t0.shape
    n_changes = n_rows - 1
    out = np.empty((n_w, horizon, n), dtype=np.float32)
    clipped = 0
    for w in prange(n_w):
        # Temperature and inputs, known rows first. The rollout appends its own temperatures, so every past change is
        # a difference of two rows, whether they are known or predicted.
        series = np.empty((n_rows + horizon, 5, n))
        for t in range(n_rows):
            for i in range(n):
                series[t, 0, i] = t0[w, t, i]
                for k in range(4):
                    series[t, k + 1, i] = x0[w, t, i, k]
        for h in range(horizon - 1):
            for i in range(n):
                for k in range(4):
                    series[n_rows + h, k + 1, i] = future[w, h, i, k]
        z, rate = np.empty((5 * (1 + n_changes), n)), np.empty(n)
        count = 0
        for h in range(horizon):
            now = n_changes + h
            for k in range(5):
                for i in range(n):
                    z[k, i] = (series[now, k, i] - mean[k, i]) / std[k, i]
            for j in range(n_changes):
                new_row, old_row = series[now - j], series[now - j - 1]
                for k in range(5):
                    v = 5 * (1 + j) + k
                    for i in range(n):
                        z[v, i] = (new_row[k, i] - old_row[k, i] - mean[v, i]) / std[v, i]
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
                new = series[now, 0, i] + rate[i]
                bounded = min(max(new, low[i]), high[i])
                count += bounded != new
                series[now + 1, 0, i] = bounded
                out[w, h, i] = bounded
        clipped += count
    return out, clipped


class SINDYc:
    setting_independent = False
    fit_each_pair = True

    def __init__(self, config, group):
        self.degree = int(config["model"]["degree"])
        self.threshold = float(config["model"]["threshold"])
        self.n_changes = int(config["model"].get("n_changes", DEFAULT_N_CHANGES))
        self.ridge = float(config["model"].get("ridge", DEFAULT_RIDGE))
        self.seed = int(config["model"].get("seed", 0))
        if self.degree not in (1, 2):
            raise ValueError("degree must be 1 or 2")
        if self.n_changes < 1:
            raise ValueError(f"n_changes must be at least 1, got {self.n_changes}")
        if not self.ridge >= 0:
            raise ValueError(f"ridge must be 0 or positive, got {self.ridge}")
        self.few_shot = group.few_shot
        self.horizon = int(group.horizon)
        self.n_clipped = 0

    def fit(self, train_data):
        data = np.asarray(train_data[1] if self.few_shot and len(train_data) == 2 else train_data[0])
        if len(data) <= self.n_changes + 1 or data.shape[1] == 0:
            raise ValueError("SINDYc needs at least one training row after the change lags")
        temp = data[:, :, TARGET]
        if self.few_shot:
            variables = library_variables(data[:, :, [TARGET, *INPUTS]].astype(np.float64), self.n_changes)
            rate = np.diff(temp[self.n_changes :].astype(np.float64), axis=0)
        else:
            variables, rate = _source_rows(data, self.n_changes, self.seed)

        self.mean, self.std = variables.mean(0).T, _safe_std(variables).T  # (v, n)
        z = (variables - self.mean.T) / self.std.T
        self.terms = terms(self.degree, self.n_changes)
        r_mean, r_std = rate.mean(0), _safe_std(rate)
        target = (rate - r_mean) / r_std

        n, p = variables.shape[1], len(self.terms)
        t_mean, t_std, rhs = np.empty((n, p)), np.empty((n, p)), np.empty((n, p))
        gram = np.empty((n, p, p))
        for i in range(n):  # one building at a time: the library of all buildings would take many GB
            theta = np.stack([np.prod(z[:, i, list(t)], axis=1) for t in self.terms], axis=1)  # (t, p)
            t_mean[i], t_std[i] = theta.mean(0), _safe_std(theta)
            theta = (theta - t_mean[i]) / t_std[i]
            gram[i] = theta.T @ theta / len(rate)
            rhs[i] = theta.T @ target[:, i] / len(rate)
        self.coef = stlsq(gram, rhs, self.threshold, self.ridge)  # (n, p), standardised

        # coefficients of the plain monomials of z, in K per step
        raw = self.coef / t_std * r_std[:, None]
        self.c0 = r_mean - (raw * t_mean).sum(1)
        self.raw = raw.T  # (p, n)
        axis = 0 if self.few_shot else None
        self.low = np.atleast_1d(temp.min(axis)).astype(np.float64) - CLIP_MARGIN
        self.high = np.atleast_1d(temp.max(axis)).astype(np.float64) + CLIP_MARGIN

    def predict(self, lookback, covariates, buildings):
        i = np.asarray(buildings) if self.few_shot else np.zeros(len(buildings), dtype=np.intp)
        n_rows = self.n_changes + 1
        if n_rows > lookback.shape[1]:
            raise ValueError(f"n_changes = {self.n_changes} needs {n_rows} lookback rows, got {lookback.shape[1]}")
        end = lookback[:, -n_rows:]
        future = end[:, :0, :, :4] if covariates is None else covariates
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
        variables = variable_names(self.n_changes)
        names = ["*".join(variables[v] for v in t) for t in self.terms]
        return [{names[p]: float(c) for p, c in enumerate(row) if c != 0} for row in self.coef]


def _safe_std(values):
    """Std over time; 1 where a column is constant, so it standardises to 0."""
    std = values.std(0)
    return np.where(std < 1e-8, 1.0, std)
