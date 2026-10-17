"""
Shuffle masks for periodic discrete features.

INTENSE builds its null distribution from circular shifts of one signal
against the other. A shift is a valid surrogate only if it destroys the
relation, i.e. if the shifted feature does not resemble the feature itself.
For a stimulus delivered periodically (light, sound, electric stimulation on
a fixed schedule), a shift by a multiple of the period reproduces the
stimulus, so surrogates near these shifts carry the true relation, the null
distribution is inflated and a responsive neuron is reported as not
significant.

The resemblance is measured by the maximal correlation between the feature
and its shifted copy: the largest Pearson correlation between any recoding
of the values of x(t) and any recoding of the values of x(t + s). Mutual
information does not depend on how the values are labelled, so a shift that
maps one stimulus state onto another (state A -> state B in a cyclic
protocol) is as harmful as a shift that maps it onto itself; the maximal
correlation sees both. For a binary feature it equals the absolute value of
the autocorrelation.

A feature is treated as periodic when, after the lobe around zero shift, its
self-resemblance comes back to ``PERIODIC_DETECT_THR``, or when it never drops
below ``PERIODIC_SHIFT_CORR_THR`` at all (a cyclic protocol of several
states). Only such features are masked, and for them every shift with
resemblance at or above ``PERIODIC_SHIFT_CORR_THR`` is excluded, including the
lobe around zero shift. Features whose resemblance does not come back (bouts
of behaviour, trial states, a jittered schedule) keep the masks they had.
"""

import numpy as np

# A feature is periodic when its self-resemblance comes back to this level
# after the lobe around zero shift. Random bouts of a behaviour on a session of
# tens of minutes come back to 0.3-0.5 by chance; a fixed stimulation schedule
# comes back to nearly 1 at every period.
PERIODIC_DETECT_THR = 0.6

# Self-resemblance at which a shift of a periodic feature stops being a
# surrogate. A surrogate with self-resemblance r keeps roughly r**2 of the
# relation, and for a strongly responding neuron even a few percent of it lies
# far above chance, so the level is low.
PERIODIC_SHIFT_CORR_THR = 0.1

# Above this number of distinct values the feature is a count or a timeline
# (trial index, elapsed time) rather than a stimulus schedule; the cost of the
# measure also grows with the square of the number of values.
MAX_PERIODIC_STATES = 8


def shift_self_resemblance(int_data):
    """Maximal correlation between a discrete signal and its circular shifts.

    Parameters
    ----------
    int_data : array-like of int, shape (n,)
        Discrete signal coded as integers.

    Returns
    -------
    ndarray, shape (n,)
        Value for every circular shift ``s`` (``x[t]`` against ``x[t + s]``),
        in [0, 1]. The value at ``s = 0`` is 1. A constant signal gives zeros
        at every shift except zero.

    Notes
    -----
    For each shift the joint table ``P(a, b)`` of ``(x[t], x[t + s])`` is
    obtained with FFT cross-correlations of the indicator signals, normalised
    as ``P(a, b) / sqrt(p(a) p(b))``; its largest singular value is 1 and the
    second one is the maximal correlation.

    Examples
    --------
    >>> x = np.tile([1] + [0] * 19, 50)
    >>> r = shift_self_resemblance(x)
    >>> bool(r[20] > 0.99), bool(r[10] < 0.5)
    (True, True)
    """
    x = np.asarray(int_data)
    n = len(x)
    _, codes = np.unique(x, return_inverse=True)
    n_states = codes.max() + 1 if n else 0
    out = np.zeros(n)
    if n == 0:
        return out
    out[0] = 1.0
    if n_states < 2:
        return out

    onehot = np.zeros((n_states, n))
    onehot[codes, np.arange(n)] = 1.0
    p = onehot.mean(axis=1)
    spectra = np.fft.rfft(onehot, axis=1)
    # joint[s, a, b] = mean_t 1[x_t = a] 1[x_{t+s} = b]
    cross = np.fft.irfft(np.conj(spectra)[:, None, :] * spectra[None, :, :], n=n, axis=2)
    joint = np.clip(np.moveaxis(cross, 2, 0) / n, 0.0, None)
    norm = 1.0 / np.sqrt(np.outer(p, p))
    sv = np.linalg.svd(joint * norm, compute_uv=False)
    out[:] = np.clip(sv[:, 1], 0.0, 1.0)
    out[0] = 1.0
    return out


def periodic_shift_exclusion(int_data, thr=PERIODIC_SHIFT_CORR_THR, detect_thr=PERIODIC_DETECT_THR):
    """Shifts to exclude from the null distribution of a periodic feature.

    Parameters
    ----------
    int_data : array-like of int, shape (n,)
        Discrete signal coded as integers.
    thr : float, default=PERIODIC_SHIFT_CORR_THR
        Self-resemblance at or above which a shift is excluded.
    detect_thr : float, default=PERIODIC_DETECT_THR
        Self-resemblance that must come back after the lobe around zero shift
        for the feature to be periodic.

    Returns
    -------
    ndarray of bool, shape (n,) or None
        True for every shift (in frames) that must not be used as a
        surrogate. None if the feature is not periodic: its self-resemblance
        does not return to ``detect_thr`` after dropping below ``thr``. If it
        never drops
        below ``thr`` (a cyclic protocol of several states: every shift maps
        the states onto each other), every shift except zero is excluded.

    Examples
    --------
    >>> x = np.tile([1] + [0] * 19, 50)
    >>> excl = periodic_shift_exclusion(x)
    >>> bool(excl[20]), bool(excl[10])
    (True, False)
    >>> rng = np.random.default_rng(0)
    >>> periodic_shift_exclusion(rng.integers(0, 2, 1000)) is None
    True
    """
    r = shift_self_resemblance(int_data)
    n = len(r)
    if n < 3:
        return None
    high = r >= thr
    # The lobe around zero shift is the run of high values connected to s=0
    # on the circle; anything high outside it is a recurrence.
    low = np.flatnonzero(~high)
    if len(low) == 0:
        return high
    first_low, last_low = low[0], low[-1]
    if not np.any(r[first_low:last_low + 1] >= detect_thr):
        return None
    return high


def mask_periodic_feature(ts, thr=PERIODIC_SHIFT_CORR_THR, detect_thr=PERIODIC_DETECT_THR):
    """Exclude the shifts of a periodic discrete feature from its shuffle mask.

    Parameters
    ----------
    ts : TimeSeries
        Feature. Continuous features, features with more than
        ``MAX_PERIODIC_STATES`` distinct values and non-periodic features are
        left unchanged.
    thr : float, default=PERIODIC_SHIFT_CORR_THR
        Self-resemblance at or above which a shift is excluded.
    detect_thr : float, default=PERIODIC_DETECT_THR
        Self-resemblance that must come back for the feature to be periodic.

    Returns
    -------
    float or None
        Fraction of shifts excluded by this rule, or None if the feature was
        not modified.
    """
    if not getattr(ts, "discrete", False):
        return None
    int_data = getattr(ts, "int_data", None)
    if int_data is None or len(np.unique(int_data)) > MAX_PERIODIC_STATES:
        return None
    excl = periodic_shift_exclusion(int_data, thr=thr, detect_thr=detect_thr)
    if excl is None:
        return None
    ts.shuffle_mask[excl] = False
    return float(excl.mean())
