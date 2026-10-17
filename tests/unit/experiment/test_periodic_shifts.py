"""Tests for shuffle masks of periodic discrete features."""

import warnings

import numpy as np
import pytest

from driada.experiment.exp_base import Experiment
from driada.experiment.event_detection import MIN_FEAT_SHIFT_SEC
from driada.experiment.periodic_shifts import (
    PERIODIC_SHIFT_CORR_THR,
    mask_periodic_feature,
    periodic_shift_exclusion,
    shift_self_resemblance,
)
from driada.information.info_base import TimeSeries
from driada.intense.intense_base import _find_invalid_shifts, _resample_invalid_shifts

N = 6000
PERIOD = 200
ON = 50


def _square(n=N, period=PERIOD, on=ON):
    return ((np.arange(n) % period) < on).astype(int)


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


class TestPeriodicShiftExclusion:

    def test_square_wave_excludes_periods_and_keeps_a_band(self):
        excl = periodic_shift_exclusion(_square())
        assert excl is not None
        for k in range(N // PERIOD):
            assert excl[k * PERIOD]
        assert excl[1] and excl[-1]
        assert 0 < (~excl).sum() < N
        r = shift_self_resemblance(_square())
        assert np.all(r[~excl] < PERIODIC_SHIFT_CORR_THR)

    def test_cyclic_protocol_excludes_every_shift(self):
        x = np.tile(np.repeat([0, 1, 2], 50), 40)
        assert periodic_shift_exclusion(x).all()

    @pytest.mark.parametrize("seed", range(5))
    def test_aperiodic_features_are_not_periodic(self, seed):
        rng = np.random.default_rng(seed)
        assert periodic_shift_exclusion(rng.integers(0, 2, N)) is None
        assert periodic_shift_exclusion(_bouts(seed)) is None
        assert periodic_shift_exclusion(_jittered(seed)) is None


class TestMaskPeriodicFeature:

    def test_discrete_periodic_feature_is_masked(self):
        ts = TimeSeries(_square().astype(float), discrete=True)
        before = ts.shuffle_mask.copy()
        frac = mask_periodic_feature(ts)
        assert frac is not None and 0 < frac < 1
        assert not ts.shuffle_mask[PERIOD]
        # The rule only removes shifts.
        assert np.all(ts.shuffle_mask <= before)

    def test_continuous_feature_is_unchanged(self):
        ts = TimeSeries(np.sin(2 * np.pi * np.arange(N) / PERIOD), discrete=False)
        assert mask_periodic_feature(ts) is None
        assert ts.shuffle_mask.all()

    def test_many_states_are_unchanged(self):
        ts = TimeSeries((np.arange(N) // 10 % 20).astype(float), discrete=True)
        assert mask_periodic_feature(ts) is None
        assert ts.shuffle_mask.all()


def _make_exp(features):
    calcium = np.random.RandomState(0).rand(3, N)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exp = Experiment(
            signature="periodic",
            calcium=calcium,
            spikes=None,
            exp_identificators={},
            static_features={"fps": 20.0},
            dynamic_features={
                k: TimeSeries(v.astype(float), discrete=True, name=k) for k, v in features.items()
            },
            verbose=False,
        )
    return exp, [str(w.message) for w in caught if "is periodic" in str(w.message)]


class TestExperimentIntegration:

    def test_periodic_feature_masked_with_warning(self):
        exp, msgs = _make_exp({"light": _square(), "bouts": _bouts(1)})
        light = exp.dynamic_features["light"].shuffle_mask
        assert not light[PERIOD] and not light[2 * PERIOD]
        assert len(msgs) == 1 and "'light'" in msgs[0]

    def test_aperiodic_feature_keeps_min_shift_mask(self):
        exp, _ = _make_exp({"bouts": _bouts(1)})
        mask = exp.dynamic_features["bouts"].shuffle_mask
        min_shift = int(MIN_FEAT_SHIFT_SEC * 20.0)
        expected = np.ones(N, dtype=bool)
        expected[:min_shift] = False
        expected[-min_shift:] = False
        np.testing.assert_array_equal(mask, expected)

    def test_add_feature_masks_periodic_feature(self):
        exp, _ = _make_exp({"bouts": _bouts(1)})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            exp.add_feature("light", _square().astype(float), ts_type="discrete")
        assert not exp.dynamic_features["light"].shuffle_mask[PERIOD]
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
