"""Sliding-window corrected imaginary phase-locking value (ciPLV)."""
from __future__ import annotations
from pathlib import Path
import mne
import numpy as np
from joblib import Parallel, delayed
from scipy.signal import hilbert


def _windows(n: int, ws: int, ss: int):
    return [(i, i + ws) for i in range(0, n - ws + 1, ss)]


def _ciplv(phi: np.ndarray, eps: float) -> np.ndarray:
    z = np.exp(1j * phi)
    s = z @ np.conjugate(z).T / phi.shape[1]
    denom = np.sqrt(np.clip(1 - s.real ** 2, 0, None))
    denom[denom < eps] = eps
    return np.abs(s.imag) / denom


def _process(data: np.ndarray, fmin: float, fmax: float, *,
             sfreq: float, win_sec: float, ovl_sec: float,
             eps: float, n_jobs: int) -> np.ndarray:
    filt  = mne.filter.filter_data(data, sfreq, fmin, fmax,
                                   fir_design="firwin", verbose=False)
    phase = np.angle(hilbert(filt, axis=1))
    ws = int(win_sec * sfreq)
    ss = int((win_sec - ovl_sec) * sfreq)
    cmat = np.array(Parallel(n_jobs=n_jobs)(
        delayed(_ciplv)(phase[:, s:e], eps) for s, e in _windows(phase.shape[1], ws, ss)
    ))
    abs_c     = np.abs(cmat)
    mean_c    = abs_c.mean(axis=0)
    mean_safe = np.where(mean_c < eps, eps, mean_c)
    norm      = (abs_c - mean_safe) / mean_safe
    for i in range(mean_c.shape[0]):
        norm[:, i, i] = 0
    return norm


def compute_ciplv(src_dir: Path, out_dir: Path, bands, conditions, *,
                  sfreq, win_sec, ovl_sec, eps, n_jobs) -> None:
    for band, (fmin, fmax) in bands.items():
        for cond in conditions:
            cond_out = out_dir / band / cond
            cond_out.mkdir(parents=True, exist_ok=True)
            for npy in sorted((src_dir / cond).glob("*_parcel_timecourses.npy")):
                name  = npy.stem.replace("_parcel_timecourses", "")
                out_n = cond_out / f"{name}_{cond}_{band}_ciPLV_norm.npy"
                if out_n.exists():
                    continue
                data = np.load(npy)
                np.save(out_n, _process(
                    data, fmin, fmax,
                    sfreq=sfreq, win_sec=win_sec, ovl_sec=ovl_sec,
                    eps=eps, n_jobs=n_jobs,
                ))