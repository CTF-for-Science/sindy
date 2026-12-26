"""Tests of the SINDYc core on synthetic data. Run inside a Slurm job: .venv/bin/python -m pytest test_sindyc.py"""

from types import SimpleNamespace

import numpy as np
import pytest

from sindyc import CLIP_MARGIN, SINDYc, WSINDYc, buildings_model, terms, variable_names

N_T, N_B = 6000, 4


def simulate(seed=0, building_variation=True):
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
        gain = 0.3 + 0.1 * np.arange(N_B) * building_variation
        rate = 0.02 * (out - temp) + gain * u - 0.02 * u * (temp - 293) + 4e-4 * dif
        rate += 2 * (u - data[t - 1, :, 4])
        data[t + 1, :, 3] = temp + rate
    return data


def noisy_series():
    data = simulate().astype(np.float32)
    data[..., 3] += np.random.default_rng(1).normal(0, 0.05, data.shape[:2]).astype(np.float32)
    return data


def model(horizon=96, degree=2, threshold=5e-3, *, few_shot=True, **settings):
    group = SimpleNamespace(horizon=horizon, few_shot=few_shot)
    return SINDYc({"model": {"degree": degree, "threshold": threshold, **settings}}, group)


def windows(data, starts, horizon):
    look = np.stack([data[s : s + 96] for s in starts])
    cov = np.stack([data[s + 96 : s + 96 + horizon][..., [0, 1, 2, 4]] for s in starts])
    return look, cov, np.stack([data[s + 96 : s + 96 + horizon, :, 3] for s in starts])


def test_recovers_known_system():
    data = simulate()
    m = model(ridge=1e-10)  # the default ridge biases the coefficients of a noise-free system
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
@pytest.mark.parametrize("degree,n_changes", [(1, 1), (2, 1), (1, 4), (2, 32)])
def test_batching_and_plain_loop(horizon, degree, n_changes):
    data = noisy_series()
    m = model(horizon, degree, 1e-3, n_changes=n_changes)
    m.fit([data[:5000]])
    look, cov, _ = windows(data, [5000, 5300, 5700], horizon)
    cov = cov if horizon > 1 else None
    full = m.predict(look, cov, np.arange(N_B))
    part = m.predict(look[1:2][:, :, [3, 1]], None if cov is None else cov[1:2][:, :, [3, 1]], np.array([3, 1]))
    np.testing.assert_array_equal(part, full[1:2][:, :, [3, 1]])
    # the definition, for one window and building; every change is computed again from the series so far
    temps = list(look[0, :, 2, 3].astype(float))
    x = look[0, :, 2][:, [0, 1, 2, 4]].astype(float)
    x = x if cov is None else np.concatenate([x, cov[0, :, 2]])
    for h in range(horizon):
        rows = [np.r_[temps[95 + h - j], x[95 + h - j]] for j in range(n_changes + 1)]  # newest first
        changes = [rows[j] - rows[j + 1] for j in range(n_changes)]
        z = (np.concatenate([rows[0], *changes]) - m.mean[:, 2]) / m.std[:, 2]
        temps.append(temps[-1] + m.c0[2] + sum(c * np.prod(z[list(t)]) for c, t in zip(m.raw[:, 2], m.terms)))
    expected = temps[96:]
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


@pytest.mark.parametrize("horizon", [1, 96])
def test_zero_shot_recovers_shared_source_dynamics(horizon):
    data = simulate(building_variation=False)
    m = model(horizon, few_shot=False, ridge=1e-10)
    m.fit([data[:5000, :3]])
    assert len(m.equations()) == 1
    assert set(m.equations()[0]) == {"T", "T_out", "u", "solar_dif", "T*u", "d_u"}
    look, cov, truth = windows(data[:, 3:], [5100, 5700], horizon)
    np.testing.assert_allclose(m.predict(look, cov if horizon > 1 else None, [500]), truth, atol=1e-3)


def test_library():
    assert [len(terms(d, k)) for d, k in [(1, 1), (2, 1), (1, 32), (2, 32)]] == [10, 65, 165, 220]
    assert variable_names(2)[5:] == [
        "d_T", "d_solar_dif", "d_solar_dir", "d_T_out", "d_u",
        "d_T_lag1", "d_solar_dif_lag1", "d_solar_dir_lag1", "d_T_out_lag1", "d_u_lag1",
    ]
    products = [t for t in terms(2, 32) if len(t) == 2]
    assert max(max(t) for t in products) == 9  # older changes are linear only


def test_recovers_older_changes():
    """The rate depends on the change of T two steps back and on the change of u three steps back."""
    data = simulate()
    data[:, :, 4] = np.random.default_rng(3).uniform(0, 1, (N_T, N_B))
    data[:5, :, 3] = 293
    for t in range(4, N_T - 1):
        temp, u = data[:, :, 3], data[:, :, 4]
        rate = 0.05 * (data[t, :, 2] - temp[t]) + 0.3 * (temp[t - 1] - temp[t - 2]) + 1.5 * (u[t - 2] - u[t - 3])
        data[t + 1, :, 3] = temp[t] + rate
    m = model(degree=1, threshold=1e-2, n_changes=4, ridge=1e-10)
    m.fit([data[:5000]])
    for equation in m.equations():
        assert set(equation) == {"T", "T_out", "d_T_lag1", "d_u_lag2"}
    look, cov, truth = windows(data, [5000, 5300, 5700], 96)
    np.testing.assert_allclose(m.predict(look, cov, np.arange(N_B)), truth, atol=1e-3)


@pytest.mark.parametrize("horizon", [1, 96])
@pytest.mark.parametrize("ridge", [1e-7, 1e-1])
def test_largest_settings_are_finite(horizon, ridge):
    data = noisy_series()
    data[:, 0, 4] = 0.0  # constant input
    m = model(horizon, 2, 1e-5, n_changes=32, ridge=ridge)
    m.fit([data[:5000]])
    look, cov, _ = windows(data, [5000, 5700], horizon)
    assert np.isfinite(m.predict(look, cov if horizon > 1 else None, np.arange(N_B))).all()


def test_needs_one_more_row_than_changes():
    data = noisy_series()
    m = model(n_changes=32)
    m.fit([data[:5000]])
    look, cov, _ = windows(data, [5000, 5700], 96)
    buildings = np.arange(N_B)
    np.testing.assert_array_equal(m.predict(look[:, -33:], cov, buildings), m.predict(look, cov, buildings))
    with pytest.raises(ValueError, match="33 lookback rows"):
        m.predict(look[:, -32:], cov, buildings)


@pytest.mark.parametrize("settings", [{"n_changes": 0}, {"ridge": -1.0}])
def test_invalid_settings_are_refused(settings):
    with pytest.raises(ValueError, match=next(iter(settings))):
        model(**settings)


@pytest.mark.parametrize("few_shot", [False, True])
def test_weak_fit_recovers_dynamics(few_shot):
    data = simulate(building_variation=few_shot)
    horizon = 96 if few_shot else 1
    config = {"model": {"name": "WSINDYc", "degree": 2, "threshold": 5e-3, "ridge": 1e-10, "weak_window": 8}}
    group = SimpleNamespace(horizon=horizon, few_shot=few_shot)
    m = buildings_model(config)(config, group)
    if few_shot:
        m.fit([np.full((10, 7, 5), np.nan), data[:5000]])
        target = data
    else:
        m.fit([data[:5000, :3]])
        target = data[:, 3:]
    for equation in m.equations():
        assert set(equation) == {"T", "T_out", "u", "solar_dif", "T*u", "d_u"}
    look, cov, truth = windows(target, [5100, 5700], horizon)
    pred = m.predict(look, cov if few_shot else None, np.arange(target.shape[1]))
    np.testing.assert_allclose(pred, truth, rtol=0, atol=1e-3)
    assert m.n_clipped == 0


def test_weak_target_is_weighted_difference_within_each_building():
    config = {"model": {"degree": 1, "threshold": 0.01, "n_changes": 2, "weak_window": 4}}
    time = np.arange(9, dtype=float)
    data = np.zeros((len(time), 2, 5))
    data[:, :, 3] = np.column_stack((290 + time**2, 305 + time**3))
    # Include the building index as a constant feature to identify the sampled source window.
    data[:, :, 0] = np.arange(2)
    for few_shot in (True, False):
        m = WSINDYc(config, SimpleNamespace(horizon=1, few_shot=few_shot))
        features, target = m._fit_rows(data)
        if few_shot:
            expected = [m.weights @ np.diff(data[start : start + 5, :, 3], axis=0) for start in (2, 4)]
        else:
            windows = features.reshape(-1, 4, features.shape[-1])
            expected = []
            for window in windows:
                building = int(window[0, 1])
                assert (window[:, 1] == building).all()
                start = np.flatnonzero(data[:, building, 3] == window[0, 0])[0]
                expected.append([m.weights @ np.diff(data[start : start + 5, building, 3])])
        np.testing.assert_allclose(target, expected, rtol=0, atol=1e-10)
