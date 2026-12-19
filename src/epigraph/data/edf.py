"""Minimal EDF/EDF+ reader (numpy only).

Reads the header and int16 data records of a European Data Format file and
returns physical values. Used instead of MNE so the pipeline runs where only
numpy/scipy are available. Verified against mne.io.read_raw_edf in
tests/test_edf_against_mne.py when MNE is installed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class EDFRecording:
    labels: list[str]            # signal labels exactly as stored (stripped)
    sfreq: np.ndarray            # per-signal sampling frequency (Hz)
    data: np.ndarray             # [n_signals, n_samples] physical units (as in header, CHB-MIT: uV)
    phys_dim: list[str]
    start_date: str
    start_time: str
    n_records: int
    record_duration: float

    @property
    def duration_s(self) -> float:
        return self.n_records * self.record_duration


def _field(raw: bytes, n: int, width: int, offset: int) -> tuple[list[str], int]:
    out = []
    for i in range(n):
        out.append(raw[offset + i * width: offset + (i + 1) * width].decode("ascii", "replace").strip())
    return out, offset + n * width


def read_edf(path: str | Path) -> EDFRecording:
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(256)
        if len(head) < 256:
            raise ValueError(f"{path}: file too short for an EDF header")
        start_date = head[168:176].decode("ascii").strip()
        start_time = head[176:184].decode("ascii").strip()
        header_bytes = int(head[184:192].decode("ascii").strip())
        n_records = int(head[236:244].decode("ascii").strip())
        record_duration = float(head[244:252].decode("ascii").strip())
        ns = int(head[252:256].decode("ascii").strip())
        sig = f.read(ns * 256)
        o = 0
        labels, o = _field(sig, ns, 16, o)
        _, o = _field(sig, ns, 80, o)          # transducer
        phys_dim, o = _field(sig, ns, 8, o)
        pmin, o = _field(sig, ns, 8, o)
        pmax, o = _field(sig, ns, 8, o)
        dmin, o = _field(sig, ns, 8, o)
        dmax, o = _field(sig, ns, 8, o)
        _, o = _field(sig, ns, 80, o)          # prefiltering
        nsamp, o = _field(sig, ns, 8, o)
        f.seek(header_bytes)
        raw = np.fromfile(f, dtype="<i2")

    nsamp_i = np.array([int(x) for x in nsamp])
    rec_len = int(nsamp_i.sum())
    if n_records < 0:  # unknown in header: infer
        n_records = raw.size // rec_len
    raw = raw[: n_records * rec_len]
    if raw.size != n_records * rec_len:
        raise ValueError(f"{path}: truncated data ({raw.size} of {n_records * rec_len} samples)")
    if len(set(nsamp_i.tolist())) != 1:
        raise ValueError(f"{path}: signals with different sampling rates are not supported")
    spr = int(nsamp_i[0])
    recs = raw.reshape(n_records, ns, spr)                       # record, signal, sample
    pmin_f = np.array([float(x) for x in pmin]); pmax_f = np.array([float(x) for x in pmax])
    dmin_f = np.array([float(x) for x in dmin]); dmax_f = np.array([float(x) for x in dmax])
    with np.errstate(divide="ignore", invalid="ignore"):         # zero-range dummy signals ('-') become NaN
        gain = (pmax_f - pmin_f) / (dmax_f - dmin_f)
        offset = pmin_f - gain * dmin_f
        # Signal by signal to limit peak memory on 4 h files; same float64 operations, identical values.
        data = np.empty((ns, n_records * spr), dtype=np.float64)
        for s in range(ns):
            data[s] = recs[:, s, :].reshape(-1).astype(np.float64) * gain[s] + offset[s]
    sfreq = nsamp_i / record_duration
    return EDFRecording(labels, sfreq, data, phys_dim, start_date, start_time, n_records, record_duration)
