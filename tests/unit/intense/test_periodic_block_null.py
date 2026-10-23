"""INTENSE with block-rotation surrogates for periodic discrete features."""

import numpy as np
import pytest

from driada.information.info_base import TimeSeries
from driada.intense.fft import _build_fft_cache
from driada.intense.intense_base import (
    _detect_feature_periods,
    compute_me_stats,
    scan_pairs,
    scan_pairs_parallel,
)

N = 6000
PERIOD = 200
ON = 50
N_RESP = 3
N_NONE = 10
KERNEL = np.exp(-np.arange(60) / 10.0)


def _calcium(rng, drive):
    spikes = rng.random(N) < (0.02 + drive)
    return np.convolve(spikes.astype(float), KERNEL)[:N] + 0.3 * rng.standard_normal(N)


def _bouts(rng):
    return np.repeat(rng.integers(0, 2, 1000), rng.integers(20, 200, 1000))[:N]


def _data(seed=0):
    rng = np.random.default_rng(seed)
    light = ((np.arange(N) % PERIOD) < ON).astype(int)
    neurons = [
        TimeSeries(_calcium(rng, 0.3 * light), discrete=False, name=f"resp{i}")
        for i in range(N_RESP)
    ] + [
        TimeSeries(_calcium(rng, np.zeros(N)), discrete=False, name=f"none{i}")
        for i in range(N_NONE)
    ]
    feats = [
        TimeSeries(light.astype(float), discrete=True, name="light"),
        TimeSeries(_bouts(rng).astype(float), discrete=True, name="bouts"),
    ]
    return neurons, feats


def _run(neurons, feats, **kwargs):
    params = dict(
        mode="two_stage", n_shuffles_stage1=100, n_shuffles_stage2=1000,
        pval_thr=0.01, seed=0, verbose=False, enable_parallelization=False,
    )
    params.update(kwargs)
    return compute_me_stats(neurons, feats, **params)


def _significant(sig, i, j):
    return bool(sig[i][j].get("stage2", False))


@pytest.fixture(scope="module")
def data():
    return _data()


def test_periods_are_detected_for_discrete_features_only(data):
    neurons, feats = data
    assert _detect_feature_periods(neurons, feats) == {"light": PERIOD}
    assert _detect_feature_periods(feats, neurons) == {}


def test_periodic_responder_significant_unrelated_not(data):
    neurons, feats = data
    _, sig, _ = _run(neurons, feats[:1])
    found = [_significant(sig, i, 0) for i in range(len(neurons))]
    assert all(found[:N_RESP])
    assert not any(found[N_RESP:])


@pytest.mark.parametrize("mode", ["stage1", "stage2"])
def test_nonperiodic_feature_unchanged(data, mode):
    # The run without block null is what dev computes for every feature.
    neurons, feats = data
    stats_b, sig_b, info_b = _run(neurons, feats, mode=mode)
    stats_c, sig_c, info_c = _run(neurons, feats, mode=mode, periodic_null=False)
    key = "me_total1" if mode == "stage1" else "me_total2"
    np.testing.assert_array_equal(info_b[key][:, 1], info_c[key][:, 1])
    for i in range(len(neurons)):
        assert stats_b[i][1] == stats_c[i][1]
        assert sig_b[i][1] == sig_c[i][1]
    # The periodic feature keeps its true value and gets a different null.
    np.testing.assert_array_equal(info_b[key][:, 0, 0], info_c[key][:, 0, 0])
    assert not np.array_equal(info_b[key][:, 0, 1:], info_c[key][:, 0, 1:])


def test_cache_nocache_parallel_agree(data):
    neurons, feats = data
    nsh = 200
    delays = np.zeros((len(neurons), len(feats)), dtype=int)
    delays[:, 0] = 7  # the block null starts from the feature at the optimal delay
    noise = 1e-9
    cache, _ = _build_fft_cache(neurons, feats, "mi", "gcmi", ds=1, engine="auto")
    _, cached = scan_pairs(neurons, feats, "mi", nsh, delays, seed=3, noise_const=noise,
                           enable_progressbar=False, fft_cache=cache)
    _, fresh = scan_pairs(neurons, feats, "mi", nsh, delays, seed=3, noise_const=noise,
                          enable_progressbar=False)
    _, par = scan_pairs_parallel(neurons, feats, "mi", nsh, delays, seed=3, noise_const=noise,
                                 n_jobs=2, fft_cache=cache)
    np.testing.assert_allclose(cached, fresh, rtol=0, atol=1e-6)
    np.testing.assert_allclose(cached, par, rtol=0, atol=1e-6)
    _, circ = scan_pairs(neurons, feats, "mi", nsh, delays, seed=3, noise_const=noise,
                         enable_progressbar=False, fft_cache=cache, feature_periods={})
    assert not np.allclose(cached[:, 0, 1:], circ[:, 0, 1:])
    np.testing.assert_array_equal(cached[:, 1], circ[:, 1])


def test_seed_reproducible(data):
    neurons, feats = data
    delays = np.zeros((len(neurons), 1), dtype=int)
    runs = [
        scan_pairs(neurons, feats[:1], "mi", 50, delays, seed=s, enable_progressbar=False)[1]
        for s in (5, 5, 6)
    ]
    np.testing.assert_array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0][:, :, 1:], runs[2][:, :, 1:])


def test_downsampling(data):
    neurons, feats = data
    _, sig, _ = _run(neurons, feats[:1], ds=2)
    assert all(_significant(sig, i, 0) for i in range(N_RESP))


def test_metric_without_block_null_is_not_tested(data):
    neurons, feats = data
    with pytest.warns(UserWarning, match="block-rotation"):
        stats, sig, _ = _run(neurons, feats, metric="av")
    for i in range(len(neurons)):
        assert not _significant(sig, i, 0)
        assert stats[i][0].get("me") is None
        assert stats[i][1].get("me") is not None

    delays = np.zeros((len(neurons), len(feats)), dtype=int)
    with pytest.warns(UserWarning, match="block-rotation"):
        _, me = scan_pairs(neurons, feats, "av", 20, delays, seed=0, enable_progressbar=False)
    assert np.isnan(me[:, 0]).all()
    assert np.isfinite(me[:, 1]).all()


def test_discrete_signal_with_periodic_feature_is_not_tested(data):
    # Spikes against a periodic stimulus would need a discrete-discrete block
    # null; they must not fall back to circular shifts.
    _, feats = data
    rng = np.random.default_rng(1)
    light = feats[0].int_data
    spikes = [
        TimeSeries((rng.random(N) < 0.02 + 0.3 * light).astype(float), discrete=True, name=f"sp{i}")
        for i in range(3)
    ]
    with pytest.warns(UserWarning, match="block-rotation"):
        stats, sig, _ = _run(spikes, feats)
    for i in range(len(spikes)):
        assert not _significant(sig, i, 0)
        assert stats[i][0].get("me") is None
        assert stats[i][1].get("me") is not None
