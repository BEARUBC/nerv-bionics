"""Data loading for BCI Competition IV 2a (BNCI2014_001) via MOABB, with window cropping.

Each subject is loaded ONCE over the widest window (-PRE_CUE to TMAX_FULL s around the cue),
filtered and baseline-corrected by MOABB, then cached to disk. Different analysis windows
are cropped from that array, so comparing windows never re-reads or re-filters the data.
"""
from pathlib import Path

import numpy as np

CLASSES = ["feet", "left_hand", "right_hand", "tongue"]
PRE_CUE = 0.5       # seconds before cue kept for baseline correction
TMAX_FULL = 4.0     # seconds after cue (end of the widest window)


def load_subject(subject, fmin=4.0, fmax=40.0, resample=None, baseline=True,
                 cache_dir=".cache"):
    """Return X (trials, channels, time), y (0-3), boolean train/test masks.

    Time axis covers -PRE_CUE .. TMAX_FULL s (inclusive endpoints), at `resample` Hz
    if given, otherwise the native 250 Hz.
    """
    cache = Path(cache_dir)
    cache.mkdir(exist_ok=True)
    path = cache / f"s{subject}_f{fmin}-{fmax}_r{resample}_b{int(baseline)}.npz"
    if path.exists():
        d = np.load(path)
        return d["X"], d["y"], d["train"], d["test"]

    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery

    paradigm = MotorImagery(
        n_classes=4, fmin=fmin, fmax=fmax,
        tmin=-PRE_CUE, tmax=TMAX_FULL,
        baseline=(-PRE_CUE, 0) if baseline else None,
        resample=resample,
    )
    X, labels, meta = paradigm.get_data(dataset=BNCI2014_001(), subjects=[subject])
    y = np.array([CLASSES.index(l) for l in labels])
    train = (meta["session"] == "0train").to_numpy()
    test = (meta["session"] == "1test").to_numpy()
    X = X.astype(np.float32)  # 32-bit floats to reduce memory consumption

    np.savez_compressed(path, X=X, y=y, train=train, test=test)
    return X, y, train, test


def crop_window(X, t_start, t_end, fs, pre_cue=PRE_CUE):
    """Crop seconds [t_start, t_end] after the cue (inclusive endpoints)."""
    start = int(round((pre_cue + t_start) * fs))
    stop = start + int(round((t_end - t_start) * fs)) + 1
    if start < 0 or stop > X.shape[-1]:
        raise ValueError(f"Window [{t_start}, {t_end}] s is outside the loaded epoch "
                         f"({-pre_cue} to {TMAX_FULL} s)")
    return X[..., start:stop]


def load_all(subjects, **kwargs):
    """Dict: subject -> (X, y, train_mask, test_mask)."""
    return {s: load_subject(s, **kwargs) for s in subjects}
