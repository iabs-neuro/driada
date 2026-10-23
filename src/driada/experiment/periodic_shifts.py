"""
Periodicity of discrete features for the INTENSE null distribution.

INTENSE builds its null distribution from circular shifts of one signal
against the other. A shift is a valid surrogate only if it destroys the
relation, i.e. if the shifted feature does not resemble the feature itself.
For a stimulus delivered periodically (light, sound, electric stimulation on
a fixed schedule), a shift by a multiple of the period reproduces the
stimulus, and shifts that differ by a whole number of periods give the same
surrogate. Excluding the self-reproducing shifts leaves a few distinct
surrogates and a null distribution that is too narrow, so INTENSE instead
rotates such a feature inside blocks of one period, each block by its own
random phase (see :func:`driada.information.info_fft.mi_cd_block_fft`).

The resemblance is measured by the maximal correlation between the feature
and its shifted copy: the largest Pearson correlation between any recoding
of the values of x(t) and any recoding of the values of x(t + s). Mutual
information does not depend on how the values are labelled, so a shift that
maps one stimulus state onto another (state A -> state B in a cyclic
protocol) reproduces the stimulus as well as a shift that maps it onto
itself; the maximal correlation sees both. For a binary feature it equals the
absolute value of the autocorrelation.

A feature is periodic when, after the lobe around zero shift, its
self-resemblance comes back to ``PERIODIC_DETECT_THR``, or when it never drops
below ``PERIODIC_LOBE_THR`` at all (a cyclic protocol of several states).
Features whose resemblance does not come back (bouts of behaviour, trial
states, a jittered schedule) are not periodic. The period itself is the shift
that maps every state onto itself, see :func:`feature_cycle_period`.
"""

import numpy as np

# A feature is periodic when its self-resemblance comes back to this level
# after the lobe around zero shift. Random bouts of a behaviour on a session of
# tens of minutes come back to 0.3-0.5 by chance; a fixed stimulation schedule
# comes back to nearly 1 at every period.
PERIODIC_DETECT_THR = 0.6

# Self-resemblance below which a shift has left the lobe around zero shift.
PERIODIC_LOBE_THR = 0.1

# Above this number of distinct values the feature is a count or a timeline
# (trial index, elapsed time) rather than a stimulus schedule; the cost of the
# measure also grows with the square of the number of values.
MAX_PERIODIC_STATES = 8

# Peaks of the state agreement within this fraction of the highest one are
# treated as equal, so that the period is not taken as two or three periods
# when a later peak is higher by a rounding of the schedule to frames.
PERIOD_PEAK_TOL = 0.9


def _shift_joint(int_data):
    """Joint distribution of a discrete signal and its circular shifts.

    Returns
    -------
    joint : ndarray, shape (n, k, k)
        ``joint[s, a, b]`` is the fraction of ``t`` with ``x[t] = a`` and
        ``x[t + s] = b``; ``k`` is the number of distinct values.
    p : ndarray, shape (k,)
        Fractions of the values.
    """
    x = np.asarray(int_data)
    n = len(x)
    _, codes = np.unique(x, return_inverse=True)
    n_states = codes.max() + 1
    onehot = np.zeros((n_states, n))
    onehot[codes, np.arange(n)] = 1.0
    p = onehot.mean(axis=1)
    spectra = np.fft.rfft(onehot, axis=1)
    cross = np.fft.irfft(np.conj(spectra)[:, None, :] * spectra[None, :, :], n=n, axis=2)
    joint = np.clip(np.moveaxis(cross, 2, 0) / n, 0.0, None)
    return joint, p


def _resemblance_from_joint(joint, p):
    norm = 1.0 / np.sqrt(np.outer(p, p))
    sv = np.linalg.svd(joint * norm, compute_uv=False)
    out = np.clip(sv[:, 1], 0.0, 1.0)
    out[0] = 1.0
    return out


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
    n = len(int_data)
    out = np.zeros(n)
    if n == 0:
        return out
    out[0] = 1.0
    if len(np.unique(int_data)) < 2:
        return out
    return _resemblance_from_joint(*_shift_joint(int_data))


def _is_periodic(r, lobe_thr=PERIODIC_LOBE_THR, detect_thr=PERIODIC_DETECT_THR):
    high = r >= lobe_thr
    # The lobe around zero shift is the run of high values connected to s=0
    # on the circle; anything that comes back high outside it is a recurrence.
    low = np.flatnonzero(~high)
    if len(low) == 0:
        return True
    return bool(np.any(r[low[0]:low[-1] + 1] >= detect_thr))


def feature_cycle_period(int_data):
    """Period of a periodic discrete signal, in frames.

    Parameters
    ----------
    int_data : array-like of int, shape (n,)
        Discrete signal coded as integers.

    Returns
    -------
    int or None
        The period, or None if the signal is not periodic: it has fewer than
        two or more than ``MAX_PERIODIC_STATES`` distinct values, or its
        self-resemblance (:func:`shift_self_resemblance`) does not come back
        to ``PERIODIC_DETECT_THR`` after the lobe around zero shift.

    Notes
    -----
    Periodicity is decided by the self-resemblance, which also counts shifts
    that map one state onto another. The period is the shift that maps every
    state onto itself: the shift, outside the lobe around zero, with the
    highest chance-corrected fraction of time points whose value is
    unchanged. For a cyclic protocol A -> B -> C this is the whole cycle, not
    the step A -> B. Of near-equal peaks the shortest shift is taken, so the
    period is not doubled.

    Examples
    --------
    >>> x = np.tile([1] * 5 + [0] * 15, 50)
    >>> feature_cycle_period(x)
    20
    >>> feature_cycle_period(np.tile(np.repeat([0, 1, 2], 10), 20))
    30
    >>> rng = np.random.default_rng(0)
    >>> feature_cycle_period(rng.integers(0, 2, 1000)) is None
    True
    """
    x = np.asarray(int_data)
    n = len(x)
    if n < 4:
        return None
    n_states = len(np.unique(x))
    if n_states < 2 or n_states > MAX_PERIODIC_STATES:
        return None
    joint, p = _shift_joint(x)
    if not _is_periodic(_resemblance_from_joint(joint, p)):
        return None

    chance = np.sum(p ** 2)
    agreement = (np.trace(joint, axis1=1, axis2=2) - chance) / (1.0 - chance)
    half = agreement[:n // 2 + 1]
    below = np.flatnonzero(half < PERIODIC_LOBE_THR)
    if len(below) == 0:
        return None
    start = below[0]
    peak = half[start:].max()
    if peak < PERIODIC_LOBE_THR:
        return None
    level = PERIOD_PEAK_TOL * peak
    first = start + np.flatnonzero(half[start:] >= level)[0]
    stop = first
    while stop + 1 < len(half) and half[stop + 1] >= level:
        stop += 1
    return int(first + np.argmax(half[first:stop + 1]))


def periodic_feature_period(ts):
    """Period of a feature, if INTENSE treats it as periodic.

    Parameters
    ----------
    ts : TimeSeries or MultiTimeSeries
        Feature. Only univariate discrete features can be periodic.

    Returns
    -------
    int or None
        Period in frames (:func:`feature_cycle_period`), or None.
    """
    if getattr(ts, "data", None) is None or np.ndim(ts.data) != 1:
        return None
    if not getattr(ts, "discrete", False):
        return None
    int_data = getattr(ts, "int_data", None)
    if int_data is None:
        return None
    return feature_cycle_period(int_data)
