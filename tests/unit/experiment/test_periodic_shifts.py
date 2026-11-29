"""Tests for periodic discrete features and their block-rotation surrogates."""

import warnings

import numpy as np
import pytest

from driada.experiment.exp_base import Experiment
from driada.experiment.event_detection import MIN_FEAT_SHIFT_SEC
from driada.experiment.periodic_shifts import (
    feature_cycle_period,
    periodic_feature_period,
    shift_self_resemblance,
)
from driada.information.info_base import TimeSeries
from driada.information.info_fft import block_rotate, mi_cd_block_fft, mi_cd_fft
from driada.intense.intense_base import _find_invalid_shifts, _resample_invalid_shifts

N = 6000
PERIOD = 200
ON = 50
FPS = 20.0


def _square(n=N, period=PERIOD, on=ON):
    return ((np.arange(n) % period) < on).astype(int)


def _schedule(on_s, period_s, n=12000):
    return _square(n, int(period_s * FPS), int(on_s * FPS))


def _cyclic(n=N, state=50):
    return (np.arange(n) // state) % 3


def _bouts(seed, n=N):
    rng = np.random.default_rng(seed)
    return np.repeat(rng.integers(0, 2, 1000), rng.integers(20, 200, 1000))[:n]


def _jittered(seed, n=N, on=ON):
    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=int)
    s = 0
    while s < n:
        x[s:s + on] = 1
        s += int(rng.uniform(150, 250))
    return x


class TestSelfResemblance:

    def test_binary_equals_absolute_autocorrelation(self):
        x = _bouts(0)
        r = shift_self_resemblance(x)
        for s in (1, 37, 500, N - 3):
            rho = np.corrcoef(x, np.roll(x, -s))[0, 1]
            assert r[s] == pytest.approx(abs(rho), abs=1e-9)

    def test_period_reproduces_square_wave(self):
        r = shift_self_resemblance(_square())
        assert r[0] == 1.0
        assert r[PERIOD] == pytest.approx(1.0)
        assert r[3 * PERIOD] == pytest.approx(1.0)

    def test_state_permutation_is_seen(self):
        # A shift by a third of the cycle maps state 0 -> 1 -> 2 -> 0: every
        # state indicator is uncorrelated with its own shifted copy, yet the
        # shifted feature determines the original one.
        x = np.tile(np.repeat([0, 1, 2], 50), 40)
        r = shift_self_resemblance(x)
        assert r[50] == pytest.approx(1.0)
        ind = (x == 0).astype(float)
        assert np.corrcoef(ind, np.roll(ind, -50))[0, 1] < 0

    def test_constant_signal(self):
        r = shift_self_resemblance(np.zeros(100, dtype=int))
        assert r[0] == 1.0
        assert np.all(r[1:] == 0)


class TestFeatureCyclePeriod:

    @pytest.mark.parametrize("on_s, period_s", [(5, 20), (1, 10), (10, 20)])
    def test_fixed_schedules(self, on_s, period_s):
        assert feature_cycle_period(_schedule(on_s, period_s)) == int(period_s * FPS)

    def test_cyclic_protocol_gets_whole_cycle(self):
        # A shift by one state maps the protocol onto itself up to relabelling,
        # but rotating within such blocks would leave the stimulus in place.
        assert feature_cycle_period(_cyclic()) == 150

    def test_shortest_of_equal_peaks(self):
        x = _square()
        assert feature_cycle_period(x) == PERIOD
        assert feature_cycle_period(x[:N - 37]) == PERIOD

    @pytest.mark.parametrize("seed", range(5))
    def test_aperiodic_features_have_no_period(self, seed):
        rng = np.random.default_rng(seed)
        assert feature_cycle_period(rng.integers(0, 2, N)) is None
        assert feature_cycle_period(_bouts(seed)) is None
        assert feature_cycle_period(_jittered(seed)) is None

    def test_many_states_and_constant(self):
        assert feature_cycle_period(np.arange(N) // 10 % 20) is None
        assert feature_cycle_period(np.zeros(N, dtype=int)) is None

    def test_only_discrete_features(self):
        cont = TimeSeries(np.sin(2 * np.pi * np.arange(N) / PERIOD), discrete=False)
        assert periodic_feature_period(cont) is None
        disc = TimeSeries(_square().astype(float), discrete=True)
        assert periodic_feature_period(disc) == PERIOD


class TestBlockFFT:

    def _data(self, n, seed=0):
        rng = np.random.default_rng(seed)
        x = _square(n)
        z = rng.standard_normal(n) + 0.5 * x
        return z, x, rng

    @pytest.mark.parametrize("n", [N, N - 37])
    def test_equals_direct_rotation(self, n):
        # n - 37 leaves an incomplete last block.
        z, x, rng = self._data(n)
        n_blocks = -(-n // PERIOD)
        phases = rng.integers(0, PERIOD, size=(20, n_blocks))
        fast = mi_cd_block_fft(z, x, PERIOD, phases)
        direct = [mi_cd_fft(z, block_rotate(x, PERIOD, p), np.array([0]))[0] for p in phases]
        np.testing.assert_allclose(fast, direct, rtol=0, atol=1e-12)

    def test_one_block_is_circular_shift(self):
        z, x, rng = self._data(N)
        shifts = rng.integers(0, N, size=50)
        np.testing.assert_allclose(
            mi_cd_block_fft(z, x, N, shifts[:, None]),
            mi_cd_fft(z, x, shifts),
            rtol=0, atol=1e-12,
        )

    def test_multiclass(self):
        rng = np.random.default_rng(3)
        x = _cyclic()
        z = rng.standard_normal(N) + 0.3 * (x == 1)
        phases = rng.integers(0, 150, size=(10, N // 150))
        direct = [mi_cd_fft(z, block_rotate(x, 150, p), np.array([0]))[0] for p in phases]
        np.testing.assert_allclose(mi_cd_block_fft(z, x, 150, phases), direct, atol=1e-12)


def _make_exp(features):
    calcium = np.random.RandomState(0).rand(3, N)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exp = Experiment(
            signature="periodic",
            calcium=calcium,
            spikes=None,
            exp_identificators={},
            static_features={"fps": FPS},
            dynamic_features={
                k: TimeSeries(v.astype(float), discrete=True, name=k) for k, v in features.items()
            },
            verbose=False,
        )
    return exp, [str(w.message) for w in caught if "is periodic" in str(w.message)]


def _min_shift_mask():
    min_shift = int(MIN_FEAT_SHIFT_SEC * FPS)
    expected = np.ones(N, dtype=bool)
    expected[:min_shift] = False
    expected[-min_shift:] = False
    return expected


class TestExperimentIntegration:

    def test_periodic_feature_warns_and_keeps_mask(self):
        exp, msgs = _make_exp({"light": _square(), "bouts": _bouts(1)})
        np.testing.assert_array_equal(exp.dynamic_features["light"].shuffle_mask, _min_shift_mask())
        assert len(msgs) == 1
        assert "'light'" in msgs[0] and "period 10 s (200 frames)" in msgs[0]
        assert "block-rotation" in msgs[0]

    def test_aperiodic_feature_keeps_min_shift_mask(self):
        exp, msgs = _make_exp({"bouts": _bouts(1)})
        np.testing.assert_array_equal(exp.dynamic_features["bouts"].shuffle_mask, _min_shift_mask())
        assert msgs == []

    def test_add_feature_warns_for_periodic_feature(self):
        exp, _ = _make_exp({"bouts": _bouts(1)})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            exp.add_feature("light", _square().astype(float), ts_type="discrete")
        np.testing.assert_array_equal(exp.dynamic_features["light"].shuffle_mask, _min_shift_mask())
        assert any("is periodic" in str(w.message) for w in caught)


class TestResampleInvalidShifts:

    def test_sparse_valid_set_leaves_no_invalid_shift(self):
        n_shifts = 1000
        valid_map = np.zeros((2, 3, n_shifts), dtype=bool)
        valid_map[..., 100:110] = True  # 1% of shifts valid
        rng = np.random.RandomState(0)
        shifts = rng.randint(0, n_shifts, size=(2, 3, 500)).astype(np.int32)
        _resample_invalid_shifts(shifts, valid_map, rng, n_shifts)
        assert not _find_invalid_shifts(shifts, valid_map).any()

    def test_pair_without_valid_shift_warns(self):
        n_shifts = 100
        valid_map = np.ones((1, 2, n_shifts), dtype=bool)
        valid_map[0, 1] = False
        rng = np.random.RandomState(0)
        shifts = rng.randint(0, n_shifts, size=(1, 2, 50)).astype(np.int32)
        with pytest.warns(UserWarning, match="no valid shift"):
            _resample_invalid_shifts(shifts, valid_map, rng, n_shifts, n_rounds=3)
        assert not _find_invalid_shifts(shifts[:, :1], valid_map[:, :1]).any()

    def test_mostly_valid_map_matches_rejection_sampling(self):
        # With few invalid shifts the result is that of plain rejection
        # resampling, so seeded results do not change.
        n_shifts = 1000
        valid_map = np.ones((2, 2, n_shifts), dtype=bool)
        valid_map[..., :40] = False
        rng = np.random.RandomState(1)
        shifts = rng.randint(0, n_shifts, size=(2, 2, 200)).astype(np.int32)
        ref = shifts.copy()
        ref_rng = np.random.RandomState(7)
        for _ in range(100):
            bad = _find_invalid_shifts(ref, valid_map)
            if not bad.any():
                break
            ref[bad] = ref_rng.randint(0, n_shifts, size=bad.sum()).astype(np.int32)
        _resample_invalid_shifts(shifts, valid_map, np.random.RandomState(7), n_shifts)
        np.testing.assert_array_equal(shifts, ref)
