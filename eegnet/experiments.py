"""Compare EEGNet accuracy across analysis windows, within-subject and cross-subject.

Examples
--------
  python experiments.py --windows 0.5:2.5 0:4 0.5:3.5 --modes within cross
  python experiments.py --subjects 1-3 --epochs 100 --repeats 2
  python experiments.py --resample 128 --kernel-length 32

Within-subject: train on a subject's training session (80/20 train/val), test on their test session.
                Dropout 0.5.
Cross-subject:  train on the training sessions of 5 random other subjects, validate on the other 3,
                test on the held-out subject's test session; repeated --repeats times with different
                random subject draws (paper used 10). Dropout 0.25.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import crop_window, load_all
from training import Config, split_train_val, standardize, test_accuracy, train_eegnet

DROPOUT = {"within": 0.5, "cross": 0.25}


def run_within(data, subject, window, fs, cfg):
    X, y, train, test = data[subject]
    Xw = crop_window(X, *window, fs)
    X_tr, X_val, y_tr, y_val = split_train_val(Xw[train], y[train], cfg)
    X_tr, X_val, X_te = standardize(X_tr, X_val, Xw[test])

    model, hist = train_eegnet(X_tr, y_tr, X_val, y_val, fs, DROPOUT["within"], cfg)
    acc = test_accuracy(model, X_te, y[test], cfg.device)
    return dict(test_acc=acc, best_epoch=hist["best_epoch"], best_val_loss=hist["best_val_loss"],
                n_train=len(X_tr), n_samples=Xw.shape[-1])


def run_cross(data, test_subject, window, fs, cfg, repeat):
    rng = np.random.RandomState(cfg.seed + 1000 * test_subject + repeat)
    others = [s for s in data if s != test_subject]
    perm = rng.permutation(others)
    n_val = 3 if len(others) >= 5 else 1
    val_subs, train_subs = perm[:n_val], perm[n_val:]

    def stack(subs):
        Xs, ys = [], []
        for s in subs:
            X, y, train, _ = data[s]
            Xs.append(crop_window(X[train], *window, fs))
            ys.append(y[train])
        return np.concatenate(Xs), np.concatenate(ys)

    X_tr, y_tr = stack(train_subs)
    X_val, y_val = stack(val_subs)
    X, y, _, test = data[test_subject]
    X_te = crop_window(X[test], *window, fs)
    X_tr, X_val, X_te = standardize(X_tr, X_val, X_te)

    run_cfg = Config(**{**cfg.__dict__, "seed": cfg.seed + repeat})
    model, hist = train_eegnet(X_tr, y_tr, X_val, y_val, fs, DROPOUT["cross"], run_cfg)
    acc = test_accuracy(model, X_te, y[test], cfg.device)
    return dict(test_acc=acc, best_epoch=hist["best_epoch"], best_val_loss=hist["best_val_loss"],
                n_train=len(X_tr), n_samples=X_te.shape[-1])


def parse_subjects(text):
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(s) for s in text.split(",")]


def parse_window(text):
    a, b = text.split(":")
    return float(a), float(b)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--subjects", default="1-9")
    p.add_argument("--windows", nargs="+", default=["0.5:2.5", "0:4"],
                   help="seconds after cue as start:end, e.g. 0.5:2.5")
    p.add_argument("--modes", nargs="+", default=["within", "cross"], choices=["within", "cross"])
    p.add_argument("--repeats", type=int, default=3, help="cross-subject random draws per subject")
    p.add_argument("--fmin", type=float, default=4.0)
    p.add_argument("--fmax", type=float, default=40.0)
    p.add_argument("--resample", type=int, default=None, help="e.g. 128 to match the paper")
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--kernel-length", type=int, default=None, help="default fs // 2")
    p.add_argument("--val-mode", default="random", choices=["random", "block"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results.csv")
    args = p.parse_args()

    subjects = parse_subjects(args.subjects)
    windows = [parse_window(w) for w in args.windows]
    fs = args.resample or 250
    cfg = Config(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                 kernel_length=args.kernel_length, val_mode=args.val_mode, seed=args.seed)

    print(f"Device: {cfg.device} | fs={fs} Hz | band {args.fmin}-{args.fmax} Hz")
    # Cross-subject needs every subject loaded, even if only a few are evaluated
    all_subjects = sorted(set(subjects) | (set(range(1, 10)) if "cross" in args.modes else set()))
    data = load_all(all_subjects, fmin=args.fmin, fmax=args.fmax,
                    resample=args.resample, baseline=not args.no_baseline)

    # Resume support: skip rows already in the CSV
    out = Path(args.out)
    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        done = set(zip(prev["mode"], prev["subject"], prev["window"], prev["repeat"]))

    for mode in args.modes:
        n_rep = args.repeats if mode == "cross" else 1
        for window in windows:
            wname = f"{window[0]}-{window[1]}"
            for subject in subjects:
                for rep in range(n_rep):
                    if (mode, subject, wname, rep) in done:
                        continue
                    t0 = time.time()
                    if mode == "within":
                        res = run_within(data, subject, window, fs, cfg)
                    else:
                        res = run_cross(data, subject, window, fs, cfg, rep)
                    row = dict(mode=mode, subject=subject, window=wname, repeat=rep, **res)
                    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
                    print(f"[{mode:6s}] S{subject} window {wname} rep {rep}: "
                          f"acc={res['test_acc']:.3f} best_epoch={res['best_epoch']} "
                          f"({time.time() - t0:.0f}s)")

    df = pd.read_csv(out)
    per_subject = df.groupby(["mode", "window", "subject"])["test_acc"].mean().reset_index()
    summary = per_subject.groupby(["mode", "window"])["test_acc"].agg(["mean", "std"]).round(3)
    print("\nMean accuracy across subjects (std across subjects):")
    print(summary)


if __name__ == "__main__":
    main()
