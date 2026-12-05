from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

import models
from epochs import make_epochs
from models import MODELS, TorchEEGClassifier

A01T = Path(__file__).resolve().parents[1] / "acquisition" / "data" / "A01T.mat"

FS = 250
N_CHANS = 22
N_TIMES = 500
DEEP_MODELS = {"eegnet", "shallow_convnet"}


def synthetic(n_trials=120, seed=0, amp=1.0):
    """2-class data: unit Gaussian noise; class 1 adds a 10 Hz sine on channel 7."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_trials, N_CHANS, N_TIMES)).astype(np.float32)
    y = np.tile([0, 1], n_trials // 2)
    t = np.arange(N_TIMES) / FS
    phases = rng.uniform(0, 2 * np.pi, size=n_trials)
    for i in np.flatnonzero(y == 1):
        X[i, 7] += amp * np.sin(2 * np.pi * 10 * t + phases[i])
    return X, y


# (a) real data -------------------------------------------------------------
@pytest.mark.skipif(not A01T.exists(), reason="A01T.mat not available")
def test_make_epochs_a01t():
    X, y = make_epochs(A01T)
    assert X.ndim == 3 and X.shape[1:] == (22, 500)
    assert X.dtype == np.float32
    assert 250 <= len(X) <= 288
    assert len(y) == len(X)
    assert set(np.unique(y)) == {0, 1, 2, 3}
    assert not np.isnan(X).any()


# (b) every model fits/predicts --------------------------------------------
@pytest.mark.parametrize("name", list(MODELS))
def test_model_fit_predict(name):
    if name in DEEP_MODELS and models._TORCH_ERROR is not None:
        pytest.skip(f"PyTorch not usable: {models._TORCH_ERROR}")

    X, y = synthetic(n_trials=60)
    clf = MODELS[name][0]()
    if isinstance(clf, TorchEEGClassifier):
        clf.set_params(n_epochs=5)

    clf.fit(X, y)
    pred = clf.predict(X)
    assert pred.shape == (len(X),)
    assert set(np.unique(pred)) <= {0, 1}


# (c) CSP+LDA actually learns ----------------------------------------------
def test_csp_lda_heldout_accuracy():
    X, y = synthetic(n_trials=200, seed=1)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=0)
    clf = MODELS["csp_lda"][0]().fit(X_tr, y_tr)
    acc = (clf.predict(X_te) == y_te).mean()
    assert acc > 0.8, f"held-out accuracy {acc:.2f}"
