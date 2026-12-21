"""Tests of the SINDYc core on synthetic data. Run inside a Slurm job: .venv/bin/python -m pytest test_sindyc.py"""

from types import SimpleNamespace

import numpy as np
import pytest

import sindyc
from sindyc import CLIP_MARGIN, SINDYc

N_T, N_B = 6000, 4


def simulate(seed=0):
    """dT/step = 0.02 (To - T) + (0.3 + 0.1 b) u - 0.02 u (T - 293) + 4e-4 I_dif + 2 du; I_dir plays no role."""
    rng = np.random.default_rng(seed)
    data = np.zeros((N_T, N_B, 5))
    data[:, :, 0] = rng.uniform(0, 200, (N_T, N_B))
    data[:, :, 1] = rng.uniform(0, 600, (N_T, N_B))
    data[:, :, 2] = 283 + 5 * rng.standard_normal((N_T, N_B))
    data[:, :, 4] = np.repeat(rng.uniform(0, 1, (N_T // 40, N_B)), 40, axis=0)
    data[:2, :, 3] = 293
    for t in range(1, N_T - 1):
        temp, (dif, _, out, _, u) = data[t, :, 3], data[t].T
        rate = 0.02 * (out - temp) + (0.3 + 0.1 * np.arange(N_B)) * u - 0.02 * u * (temp - 293) + 4e-4 * dif
        rate += 2 * (u - data[t - 1, :, 4])
        data[t + 1, :, 3] = temp + rate
    return data


def model(horizon=96, degree=2, threshold=5e-3):
    group = SimpleNamespace(name="fs_RW_h96", horizon=horizon, few_shot=True, checkpoint_dir=None)
    return SINDYc({"model": {"degree": degree, "threshold": threshold}}, group)


def windows(data, starts, horizon):
    look = np.stack([data[s : s + 96] for s in starts])
    cov = np.stack([data[s + 96 : s + 96 + horizon][..., [0, 1, 2, 4]] for s in starts])
    return look, cov, np.stack([data[s + 96 : s + 96 + horizon, :, 3] for s in starts])


def test_recovers_known_system(monkeypatch):
    monkeypatch.setattr(sindyc, "RIDGE", 1e-10)  # the ridge biases the coefficients of a noise-free system
    data = simulate()
    m = model()
    m.fit([np.full((10, 7, 5), np.nan), data[:5000]])  # sources must be ignored
    for equation in m.equations():
        assert set(equation) == {"T", "T_out", "u", "solar_dif", "T*u", "d_u"}
    look, cov, truth = windows(data, [5000, 5300, 5700], 96)
    np.testing.assert_allclose(m.predict(look, cov, np.arange(N_B)), truth, atol=1e-3)
    assert m.n_clipped == 0


def test_threshold_is_scale_free():
    """The same terms survive when a building's units change."""
    data = simulate()
    scaled = data.copy()
    scaled[:, :, 0] *= 1000
    scaled[:, :, 3] = 293 + 0.1 * (data[:, :, 3] - 293)
    a, b = model(threshold=5e-2), model(threshold=5e-2)
    a.fit([data])
    b.fit([scaled])
    np.testing.assert_allclose(a.coef, b.coef, atol=1e-6)


@pytest.mark.parametrize("horizon", [1, 96])
@pytest.mark.parametrize("degree", [1, 2])
def test_batching_and_plain_loop(horizon, degree):
    data = simulate().astype(np.float32)
    data[..., 3] += np.random.default_rng(1).normal(0, 0.05, data.shape[:2]).astype(np.float32)
    m = model(horizon, degree, 1e-3)
    m.fit([data[:5000]])
    look, cov, _ = windows(data, [5000, 5300, 5700], horizon)
    cov = cov if horizon > 1 else None
    full = m.predict(look, cov, np.arange(N_B))
    part = m.predict(look[1:2][:, :, [3, 1]], None if cov is None else cov[1:2][:, :, [3, 1]], np.array([3, 1]))
    np.testing.assert_array_equal(part, full[1:2][:, :, [3, 1]])
    temps = list(look[0, -2:, 2, 3].astype(float))
    x = look[0, -2:, 2][:, [0, 1, 2, 4]].astype(float)
    x = x if cov is None else np.concatenate([x, cov[0, :, 2]])
    for h in range(horizon):
        now, before = np.r_[temps[-1], x[h + 1]], np.r_[temps[-2], x[h]]
        z = (np.r_[now, now - before] - m.mean[:, 2]) / m.std[:, 2]
        temps.append(temps[-1] + m.c0[2] + sum(c * np.prod(z[list(t)]) for c, t in zip(m.raw[:, 2], m.terms)))
    expected = temps[2:]
    np.testing.assert_allclose(full[0, :, 2], expected, rtol=0, atol=1e-4)


def test_divergence_is_clipped_and_counted():
    data = simulate()
    m = model()
    m.fit([data])
    m.raw[m.terms.index((0, 0))] = 5.0  # finite-time blow-up
    look, cov, _ = windows(data, [100, 200], 96)
    pred = m.predict(look, cov, np.arange(N_B))
    assert np.isfinite(pred).all() and m.n_clipped > 0
    assert (pred <= data[:, :, 3].max(0) + CLIP_MARGIN + 1e-3).all()


def test_collinear_control_gives_a_stable_model():
    """u = setpoint - T exactly: the split between T and u is not identifiable, but the rollout must not blow up."""
    data = simulate()
    rng = np.random.default_rng(2)
    setpoint = 293.5 + np.repeat(rng.uniform(-0.2, 0.2, (N_T // 40, N_B)), 40, axis=0)
    for t in range(1, N_T - 1):
        data[t, :, 4] = setpoint[t] - data[t, :, 3]
        data[t + 1, :, 3] = data[t, :, 3] + 0.02 * (data[t, :, 2] - data[t, :, 3]) + 0.5 * data[t, :, 4]
    m = model(degree=1)
    m.fit([data[:5000].astype(np.float32)])
    look, cov, _ = windows(data, [5000, 5300, 5700], 96)
    m.predict(look, cov, np.arange(N_B))
    assert m.n_clipped == 0
