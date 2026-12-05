"""Motor-imagery classifiers with a scikit-learn fit/predict interface.

All models take X as [trials, channels, samples] (float) and y as integer labels.
MODELS maps each name to (factory, band): `band` is the band-pass that
preprocessing.epochs.make_epochs should apply before the data reaches the
model (None = unfiltered; FBCSP does its own filtering).

The CNNs need PyTorch. It is imported lazily so the classical models work
without it; fitting a CNN without a working torch raises ImportError.
"""

from functools import partial

import mne
import numpy as np
from mne.decoding import CSP
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, sosfiltfilt
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

try:
    import torch
    from torch import nn
    _TORCH_ERROR = None
except (ImportError, OSError) as e:  # missing or broken install
    torch, nn = None, None
    _TORCH_ERROR = e

mne.set_log_level("WARNING")

FS = 250
SEED = 42


def _as_float64(X):
    # MNE's CSP refuses float32 input (make_epochs returns float32).
    return np.asarray(X, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. CSP + LDA
# ---------------------------------------------------------------------------
def csp_lda():
    return make_pipeline(
        FunctionTransformer(_as_float64),
        CSP(n_components=8, reg="ledoit_wolf", log=True),
        LinearDiscriminantAnalysis(),
    )


# ---------------------------------------------------------------------------
# 2. Filter-bank CSP + SVM
# ---------------------------------------------------------------------------
def _default_bands(low=4.0, high=40.0, n_bands=8):
    edges = np.linspace(low, high, n_bands + 1)  # 4, 8.5, 13, ..., 40 Hz
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]


class FilterBankCSP(BaseEstimator, TransformerMixin):
    """Band-pass X into each band, fit one CSP per band, concatenate log-variance features.

    Expects unfiltered epochs [trials, channels, samples].
    Output: [trials, n_bands * n_components].
    """

    def __init__(self, bands=None, n_components=4, reg="ledoit_wolf", fs=FS, order=4):
        self.bands = bands
        self.n_components = n_components
        self.reg = reg
        self.fs = fs
        self.order = order

    def _filter(self, X, band):
        sos = butter(self.order, band, btype="bandpass", fs=self.fs, output="sos")
        return sosfiltfilt(sos, X, axis=-1)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.bands_ = self.bands if self.bands is not None else _default_bands()
        self.csps_ = []
        for band in self.bands_:
            csp = CSP(n_components=self.n_components, reg=self.reg, log=True)
            csp.fit(self._filter(X, band), y)
            self.csps_.append(csp)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.concatenate(
            [csp.transform(self._filter(X, band)) for csp, band in zip(self.csps_, self.bands_)],
            axis=1,
        )


def fbcsp_svm():
    return make_pipeline(
        FilterBankCSP(n_components=4),
        StandardScaler(),
        SelectKBest(partial(mutual_info_classif, random_state=SEED), k=16),
        SVC(kernel="rbf", probability=False, random_state=SEED),
    )


# ---------------------------------------------------------------------------
# 3. Riemannian tangent space + logistic regression
# ---------------------------------------------------------------------------
def riemann_ts_lr():
    return make_pipeline(
        Covariances(estimator="oas"),
        TangentSpace(metric="riemann"),
        LogisticRegression(max_iter=1000),
    )


# ---------------------------------------------------------------------------
# 4/5. CNNs (PyTorch)
# ---------------------------------------------------------------------------
_Module = nn.Module if nn is not None else object


class EEGNet(_Module):
    """EEGNet-8,2 (Lawhern et al., 2018).

    The temporal kernel is half a second (fs // 2, made odd), matching the
    paper's 64 samples at 128 Hz. Input: [batch, 1, chans, samples].
    """

    def __init__(self, n_chans, n_times, n_classes, F1=8, D=2, F2=16,
                 kernel_length=None, dropout=0.5, fs=FS):
        super().__init__()
        k = kernel_length or (fs // 2)
        k += (k + 1) % 2  # odd, so 'same' padding is symmetric
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
            nn.BatchNorm2d(F1),
            # depthwise spatial filter (max-norm 1 applied in apply_constraints)
            nn.Conv2d(F1, F1 * D, (n_chans, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            # separable conv = depthwise temporal + pointwise
            nn.Conv2d(F1 * D, F1 * D, (1, 17), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            n_feat = self.block2(self.block1(torch.zeros(1, 1, n_chans, n_times))).numel()
        self.classifier = nn.Linear(n_feat, n_classes)

    def forward(self, x):
        x = self.block2(self.block1(x))
        return self.classifier(x.flatten(1))

    @torch.no_grad() if torch is not None else (lambda f: f)
    def apply_constraints(self):
        depthwise = self.block1[2].weight
        depthwise.copy_(torch.renorm(depthwise, p=2, dim=0, maxnorm=1.0))
        w = self.classifier.weight
        w.copy_(torch.renorm(w, p=2, dim=0, maxnorm=0.25))


class ShallowConvNet(_Module):
    """Shallow ConvNet (Schirrmeister et al., 2017). Input: [batch, 1, chans, samples]."""

    def __init__(self, n_chans, n_times, n_classes, n_filters=40, dropout=0.5):
        super().__init__()
        self.temporal = nn.Conv2d(1, n_filters, (1, 25))
        self.spatial = nn.Conv2d(n_filters, n_filters, (n_chans, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters, momentum=0.1)
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.dropout = nn.Dropout(dropout)
        with torch.no_grad():
            n_feat = self._features(torch.zeros(1, 1, n_chans, n_times)).numel()
        self.classifier = nn.Linear(n_feat, n_classes)

    def _features(self, x):
        x = self.bn(self.spatial(self.temporal(x)))
        x = self.pool(x * x)  # square -> mean pool = band power
        return torch.log(torch.clamp(x, min=1e-6))

    def forward(self, x):
        return self.classifier(self.dropout(self._features(x)).flatten(1))

    def apply_constraints(self):
        pass


_ARCHS = {"eegnet": EEGNet, "shallow": ShallowConvNet}


class TorchEEGClassifier(BaseEstimator, ClassifierMixin):
    """sklearn-style wrapper around an EEG CNN.

    Adam (lr 1e-3), cosine-annealed over n_epochs, batch size 32, cross-entropy.
    Each trial is standardised per channel (zero mean, unit variance over time)
    in both fit and predict. Seeds numpy/torch and the batch shuffling, so
    results on CPU are reproducible.
    """

    def __init__(self, arch="eegnet", n_epochs=200, lr=1e-3, batch_size=32,
                 seed=SEED, device=None, verbose=False):
        self.arch = arch
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.device = device
        self.verbose = verbose

    @staticmethod
    def _standardise(X):
        X = np.asarray(X, dtype=np.float32)
        mean = X.mean(axis=-1, keepdims=True)
        std = X.std(axis=-1, keepdims=True) + 1e-6
        return (X - mean) / std

    def _to_tensor(self, X):
        return torch.from_numpy(self._standardise(X)[:, None]).to(self.device_)

    def fit(self, X, y):
        if _TORCH_ERROR is not None:
            raise ImportError(f"PyTorch is not usable: {_TORCH_ERROR}") from _TORCH_ERROR

        self.device_ = torch.device(
            self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        _, n_chans, n_times = np.shape(X)
        self.model_ = _ARCHS[self.arch](n_chans, n_times, len(self.classes_)).to(self.device_)

        Xt = self._to_tensor(X)
        yt = torch.from_numpy(y_idx.astype(np.int64)).to(self.device_)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.n_epochs)
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(self.seed)

        self.model_.train()
        for epoch in range(self.n_epochs):
            perm = torch.randperm(len(Xt), generator=gen).to(self.device_)
            total = 0.0
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                if len(idx) < 2:  # BatchNorm needs >1 sample in train mode
                    continue
                opt.zero_grad()
                loss = loss_fn(self.model_(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                self.model_.apply_constraints()
                total += loss.item() * len(idx)
            sched.step()
            if self.verbose and (epoch + 1) % 25 == 0:
                print(f"  epoch {epoch + 1}/{self.n_epochs} loss {total / len(Xt):.4f}")
        return self

    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            logits = torch.cat([
                self.model_(xb) for xb in self._to_tensor(X).split(256)
            ])
        return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def eegnet():
    return TorchEEGClassifier(arch="eegnet")


def shallow_convnet():
    return TorchEEGClassifier(arch="shallow")


# name -> (factory, band-pass to apply in make_epochs)
MODELS = {
    "csp_lda": (csp_lda, (8, 30)),
    "fbcsp_svm": (fbcsp_svm, None),
    "riemann_ts_lr": (riemann_ts_lr, (8, 30)),
    "eegnet": (eegnet, (4, 40)),
    "shallow_convnet": (shallow_convnet, (4, 40)),
}
