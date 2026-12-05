"""Benchmark every motor-imagery classifier on BCI IV-2a subjects.

For each subject and model: build epochs with the model's band-pass (cached
per subject/band), run stratified K-fold cross-validation, and record
accuracy, Cohen's kappa and run time.

Outputs (in --out, default results/):
    benchmark.csv              one row per (subject, model)
    confusion_<model>.png      row-normalised confusion matrix, pooled over
                               all subjects' out-of-fold predictions

Examples:
    python run_benchmark.py --quick
    python run_benchmark.py --subjects A01T --models csp_lda riemann_ts_lr
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src" / "preprocessing"), str(ROOT / "src" / "classification")]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, cohen_kappa_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from epochs import make_epochs  # noqa: E402
from models import MODELS, TorchEEGClassifier  # noqa: E402

CLASS_NAMES = ["left hand", "right hand", "feet", "tongue"]
SEED = 42


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "acquisition" / "data",
                   help="folder containing the <subject>.mat files")
    p.add_argument("--subjects", nargs="+", default=["A01T", "A04T"])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--dl-epochs", type=int, default=150, help="training epochs for the CNNs")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--quick", action="store_true", help="3 folds and 30 CNN epochs")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    args = p.parse_args()
    if args.quick:
        args.folds, args.dl_epochs = 3, 30
    return args


def build_model(name, dl_epochs):
    clf = MODELS[name][0]()
    if isinstance(clf, TorchEEGClassifier):
        clf.set_params(n_epochs=dl_epochs)
    return clf


def evaluate(clf, X, y, folds):
    """Manual CV loop so we get per-fold scores and pooled out-of-fold predictions."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    accs, kappas = [], []
    y_pred = np.empty_like(y)
    for tr, te in cv.split(X, y):
        model = clone(clf).fit(X[tr], y[tr])
        pred = model.predict(X[te])
        y_pred[te] = pred
        accs.append(accuracy_score(y[te], pred))
        kappas.append(cohen_kappa_score(y[te], pred))
    return np.array(accs), np.array(kappas), y_pred


def save_confusion(name, y_true, y_pred, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=range(len(CLASS_NAMES)), display_labels=CLASS_NAMES,
        normalize="true", values_format=".2f", cmap="Blues", colorbar=False, ax=ax)
    acc = (y_true == y_pred).mean()
    ax.set_title(f"{name}  (pooled acc {acc:.3f}, n={len(y_true)})")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    warnings.filterwarnings("ignore")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"subjects={args.subjects} folds={args.folds} dl_epochs={args.dl_epochs}\n")

    epoch_cache = {}
    rows = []
    pooled = {name: ([], []) for name in args.models}  # name -> (y_true list, y_pred list)

    for subject in args.subjects:
        path = args.data / f"{subject}.mat"
        for name in args.models:
            band = MODELS[name][1]
            key = (subject, band)
            if key not in epoch_cache:
                epoch_cache[key] = make_epochs(path, band=band)
            X, y = epoch_cache[key]

            row = dict(subject=subject, model=name, band=str(band), n_trials=len(y),
                       folds=args.folds, status="ok")
            t0 = time.time()
            try:
                accs, kappas, y_pred = evaluate(build_model(name, args.dl_epochs), X, y, args.folds)
            except ImportError as e:  # e.g. CNNs without a working PyTorch
                row.update(status=f"skipped: {str(e).splitlines()[0][:80]}")
                rows.append(row)
                print(f"{subject}  {name:16s} SKIPPED ({str(e).splitlines()[0][:60]}...)")
                continue
            elapsed = time.time() - t0

            row.update(acc_mean=accs.mean(), acc_std=accs.std(),
                       kappa_mean=kappas.mean(), kappa_std=kappas.std(), time_s=elapsed)
            rows.append(row)
            pooled[name][0].append(y)
            pooled[name][1].append(y_pred)
            print(f"{subject}  {name:16s} acc {accs.mean():.3f} ± {accs.std():.3f}  "
                  f"kappa {kappas.mean():.3f} ± {kappas.std():.3f}  {elapsed:6.1f}s")

    df = pd.DataFrame(rows)
    csv_path = args.out / "benchmark.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")

    for name, (ys, ps) in pooled.items():
        if ys:
            save_confusion(name, np.concatenate(ys), np.concatenate(ps),
                           args.out / f"confusion_{name}.png")

    ok = df[df.status == "ok"]
    if ok.empty:
        print("\nNo model ran successfully.")
        return
    summary = (ok.groupby("model")
                 .agg(acc=("acc_mean", "mean"), acc_sd=("acc_mean", "std"),
                      kappa=("kappa_mean", "mean"), time_s=("time_s", "sum"),
                      subjects=("subject", "count"))
                 .sort_values("acc", ascending=False))
    print(f"\nAverage over subjects (acc_sd = spread between subjects' mean accuracies):")
    print(summary.to_string(float_format=lambda v: f"{v:.3f}"))
    skipped = df[df.status != "ok"].model.unique()
    if len(skipped):
        print(f"\nSkipped: {', '.join(skipped)} (see status column in {csv_path.name})")
    print(f"\nSaved {csv_path} and confusion matrices to {args.out}/")


if __name__ == "__main__":
    main()
