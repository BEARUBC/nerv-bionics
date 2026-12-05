"""Epoching for BCI Competition IV-2a .mat files (A0xT.mat).

The .mat files hold:
    s          [samples, 25] float64 -- 22 EEG channels followed by 3 EOG channels
    EVENTTYP   [events, 1]           -- event codes (768 trial start, 769-772 cues, 1023 rejected, ...)
    EVENTPOS   [events, 1]           -- 1-based sample index of each event (MATLAB convention)
    SampleRate [[250]]
"""

import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt

FS = 250
N_EEG = 22

TRIAL_START = 768
REJECTED = 1023
# Cue code -> class label (0=left hand, 1=right hand, 2=feet, 3=tongue)
CUE_TO_LABEL = {769: 0, 770: 1, 771: 2, 772: 3}


def load_raw(path):
    """Load a IV-2a .mat file.

    Returns:
        eeg: [22, samples] float64, EOG dropped, NaN replaced with 0
        types: [events] event codes
        pos: [events] 0-based sample indices of the events
    """
    m = sio.loadmat(path)
    eeg = m["s"][:, :N_EEG].T
    eeg = np.nan_to_num(eeg, nan=0.0)
    types = m["EVENTTYP"].ravel().astype(int)
    pos = m["EVENTPOS"].ravel().astype(int) - 1  # MATLAB 1-based -> 0-based
    return eeg, types, pos


def bandpass(eeg, low, high, fs=FS, order=4):
    """Zero-phase Butterworth band-pass along the last axis (time)."""
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, eeg, axis=-1)


def make_epochs(path, tmin=0.5, tmax=2.5, band=(8, 30), drop_rejected=True):
    """Cut one window per motor-imagery cue (769-772).

    The window runs from tmin to tmax seconds after the cue. Filtering is
    applied to the continuous signal before cutting, so the epochs have no
    filter edge effects. A trial is rejected when its 768 trial-start event
    shares a position with a 1023 event.

    Returns:
        X: [trials, 22, (tmax - tmin) * fs] float32
        y: [trials] int64 labels 0-3
    """
    eeg, types, pos = load_raw(path)
    if band is not None:
        eeg = bandpass(eeg, *band)

    trial_starts = pos[types == TRIAL_START]  # sorted, since events are in time order
    rejected_starts = set(pos[types == REJECTED].tolist())

    start_off = int(round(tmin * FS))
    n_samples = int(round((tmax - tmin) * FS))

    X, y = [], []
    for code, cue_pos in zip(types, pos):
        if code not in CUE_TO_LABEL:
            continue
        if drop_rejected:
            # The trial this cue belongs to is the latest 768 at or before it.
            idx = np.searchsorted(trial_starts, cue_pos, side="right") - 1
            if idx >= 0 and trial_starts[idx] in rejected_starts:
                continue
        a = cue_pos + start_off
        b = a + n_samples
        if a < 0 or b > eeg.shape[1]:
            continue
        X.append(eeg[:, a:b])
        y.append(CUE_TO_LABEL[code])

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    return X, y


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "acquisition/data/A01T.mat"
    X, y = make_epochs(path)
    print("X.shape:", X.shape, X.dtype)
    names = ["left hand", "right hand", "feet", "tongue"]
    for label, count in zip(*np.unique(y, return_counts=True)):
        print(f"  {label} ({names[label]}): {count}")
