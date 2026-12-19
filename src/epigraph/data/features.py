"""Node features: 12 Welch band powers per channel (spec §6).

Bands from the paper (p. 587); equal-third sub-band edges are owner decision
O-3; Welch settings, trapezoid integration and log10 are
[ASSUMPTION-ACCEPTED].
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}


def sub_band_edges() -> list[tuple[float, float]]:
    edges = []
    for lo, hi in BANDS.values():
        w = (hi - lo) / 3.0
        edges += [(lo + k * w, lo + (k + 1) * w) for k in range(3)]
    return edges


SUB_BANDS = sub_band_edges()


def _integrate(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Trapezoid integral of psd (..., F) over [lo, hi], with linear interpolation at the edges."""
    inside = (freqs > lo) & (freqs < hi)
    f = np.concatenate([[lo], freqs[inside], [hi]])
    # interpolate psd at the two edges
    def interp(v):
        j = np.searchsorted(freqs, v)
        f0, f1 = freqs[j - 1], freqs[j]
        t = (v - f0) / (f1 - f0)
        return psd[..., j - 1] * (1 - t) + psd[..., j] * t
    p = np.concatenate([interp(lo)[..., None], psd[..., inside], interp(hi)[..., None]], axis=-1)
    return np.trapezoid(p, f, axis=-1) if hasattr(np, "trapezoid") else np.trapz(p, f, axis=-1)


def band_power_features(windows: np.ndarray, sfreq: float, nperseg: int = 512, noverlap: int = 256,
                        log: bool = True) -> np.ndarray:
    """windows: [N, C, T] -> features [N, C, 12]."""
    freqs, psd = welch(windows, fs=sfreq, window="hann", nperseg=nperseg, noverlap=noverlap,
                       detrend="constant", scaling="density", axis=-1)
    feats = np.stack([_integrate(freqs, psd, lo, hi) for lo, hi in SUB_BANDS], axis=-1)
    if log:
        with np.errstate(divide="ignore"):
            feats = np.log10(feats)
    return feats.astype(np.float32)
