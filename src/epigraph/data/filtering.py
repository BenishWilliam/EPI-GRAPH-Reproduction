"""Zero-phase FIR band-pass, replicating MNE's default design (spec §4).

MNE (filter_data, method='fir', fir_design='firwin', phase='zero', default
'auto' transition bands) designs a Hamming-window firwin filter:
  l_trans = min(max(0.25 * l_freq, 2), l_freq)
  h_trans = min(max(0.25 * h_freq, 2), sfreq / 2 - h_freq)
  length  = round(3.3 / min(l_trans, h_trans) * sfreq), forced odd
  cut-offs at l_freq - l_trans / 2 and h_freq + h_trans / 2
and applies it with delay compensation (zero phase) after 'reflect_limited'
padding. tests/test_filter_against_mne.py checks equality with MNE.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import firwin, oaconvolve


def _odd(n: float) -> int:
    n = int(round(n))
    return n + (1 - n % 2)


def design_bandpass(sfreq: float, l_freq: float, h_freq: float) -> np.ndarray:
    """Band-pass built as MNE's _firwin_design does: the difference of two
    Hamming-window low-pass firwin filters, each with the length its own
    transition band needs, centred in a filter of the overall length."""
    l_trans = min(max(0.25 * l_freq, 2.0), l_freq)
    h_trans = min(max(0.25 * h_freq, 2.0), sfreq / 2.0 - h_freq)
    n = _odd(3.3 / min(l_trans, h_trans) * sfreq)
    h = np.zeros(n)
    for cut, trans, sign in ((h_freq + h_trans / 2.0, h_trans, 1.0),
                             (l_freq - l_trans / 2.0, l_trans, -1.0)):
        n_i = _odd(3.3 * sfreq / trans)
        lp = firwin(n_i, cut, window="hamming", pass_zero=True, fs=sfreq)
        off = (n - n_i) // 2
        h[off:n - off] += sign * lp
    return h


def _reflect_limited(x: np.ndarray, n_pad: int) -> np.ndarray:
    """MNE's 'reflect_limited': odd reflection about the edge sample, zero-padded beyond the signal length."""
    n = x.shape[-1]
    k = min(n_pad, n - 1)
    left = 2 * x[..., :1] - x[..., 1:k + 1][..., ::-1]
    right = 2 * x[..., -1:] - x[..., -k - 1:-1][..., ::-1]
    zl = np.zeros(x.shape[:-1] + (n_pad - k,))
    return np.concatenate([zl, left, x, right, zl], axis=-1)


def apply_zero_phase(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Filter along the last axis with a linear-phase FIR, compensating its delay."""
    n_h = h.size
    half = (n_h - 1) // 2
    xp = _reflect_limited(x, n_h - 1)
    y = oaconvolve(xp, h[None, :] if x.ndim == 2 else h, mode="full", axes=-1)
    start = n_h - 1 + half
    return y[..., start:start + x.shape[-1]]


def filter_half_length_s(h: np.ndarray, sfreq: float) -> float:
    """Seconds of past/future signal each filtered sample depends on (guard band, spec §4)."""
    return ((h.size - 1) // 2) / sfreq
