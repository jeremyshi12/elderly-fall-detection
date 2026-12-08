# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""Shared pieces for Step 3C: data loading, the frozen folds, models, metrics.

Every model is evaluated on the SAME 5 folds as the Step 3B baseline:
StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0) over the UR Fall
windows grouped by sequence. baseline_folds() recreates them and checks them
against results/baseline_metrics.json.

The only PyTorch code in the project is TorchMLPClassifier, a small custom
2-hidden-layer MLP with dropout and early stopping, wrapped as a scikit-learn
estimator so it runs in the same Pipeline / GridSearchCV code as the others.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

from build_features import FEATURES

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = ROOT / "data" / "processed" / "windows.csv"
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
MODEL_NAMES = {"logreg": "Logistic regression", "rf": "Random forest", "svc": "SVC (RBF)", "mlp": "PyTorch MLP"}


def load_model(path):
    """Load a saved model (best_model.joblib / upfall_model.joblib) and the feature order it was fit with.

    Importing this module first is what lets joblib unpickle the TorchMLPClassifier inside the pipeline."""
    model = joblib.load(path)
    return model, list(getattr(model, "feature_names_in_", FEATURES))


def load_windows(path=WINDOWS, dataset="urfall"):
    """Windows of one dataset, minus rows with NaN features (as in the baseline)."""
    df = pd.read_csv(path)
    df = df[df["dataset"] == dataset]
    return df[~df[FEATURES].isna().any(axis=1)].reset_index(drop=True)


def baseline_folds(df, check=True):
    """The baseline's 5 (train_idx, test_idx) splits, grouped by sequence."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(cv.split(df[FEATURES], df["label"], df["trial_id"]))
    if check:
        ref = json.loads((ROOT / "results" / "baseline_metrics.json").read_text())["per_fold"]
        for (_, te), r in zip(folds, ref):
            assert sorted(set(df["trial_id"].iloc[te])) == r["test_groups"], "folds differ from the baseline"
    return folds


def fold_of_sequence(df, folds):
    """Map trial_id -> fold number, so re-windowed data can reuse the same sequence folds."""
    return {t: k for k, (_, te) in enumerate(folds) for t in df["trial_id"].iloc[te]}


def folds_from_map(df, seq_fold):
    k = df["trial_id"].map(seq_fold).to_numpy()
    return [(np.flatnonzero(k != i), np.flatnonzero(k == i)) for i in range(5)]


def scores(y, pred, prob):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, prob),
    }


def evaluate(make_model, X, y, folds, fit_params=None):
    """Fit a fresh model per fold. Returns out-of-fold probabilities and per-fold scores."""
    prob = np.zeros(len(y))
    per_fold = []
    for tr, te in folds:
        params = {k: v[tr] for k, v in (fit_params or {}).items()}
        model = make_model().fit(X[tr], y[tr], **params)
        prob[te] = model.predict_proba(X[te])[:, 1]
        per_fold.append(scores(y[te], (prob[te] >= 0.5).astype(int), prob[te]))
    return prob, per_fold


def summarize(per_fold, y, prob):
    return {
        "mean": {m: round(float(np.mean([f[m] for f in per_fold])), 4) for m in METRICS},
        "std": {m: round(float(np.std([f[m] for f in per_fold])), 4) for m in METRICS},
        "pooled_oof": {m: round(v, 4) for m, v in scores(y, (prob >= 0.5).astype(int), prob).items()},
        "per_fold": [{m: round(f[m], 4) for m in METRICS} for f in per_fold],
    }


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Binary MLP: input -> hidden -> hidden -> 1 logit, ReLU + dropout, Adam with weight decay.

    Class imbalance is handled like class_weight="balanced": BCEWithLogitsLoss with
    pos_weight = n_negative / n_positive. Early stopping holds out one group-disjoint
    fifth of the training data (by sequence when val_groups is given) and keeps the
    weights with the lowest validation loss.
    """

    def __init__(self, hidden=32, lr=1e-3, weight_decay=1e-4, dropout=0.2, max_epochs=300,
                 patience=25, batch_size=64, random_state=0):
        self.hidden = hidden
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.random_state = random_state

    def _net(self, n_in):
        return nn.Sequential(
            nn.Linear(n_in, self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(self.hidden, self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(self.hidden, 1),
        )

    def fit(self, X, y, val_groups=None):
        torch.manual_seed(self.random_state)
        torch.set_num_threads(1)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        groups = np.asarray(val_groups) if val_groups is not None else np.arange(len(y))
        split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        tr, va = next(split.split(X, y, groups))

        Xtr, ytr = torch.from_numpy(X[tr]), torch.from_numpy(y[tr].astype(np.float32))
        Xva, yva = torch.from_numpy(X[va]), torch.from_numpy(y[va].astype(np.float32))
        pos_weight = torch.tensor(float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        net = self._net(X.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        gen = torch.Generator().manual_seed(self.random_state)
        best, best_state, since_best = np.inf, None, 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            net.train()
            for idx in torch.randperm(len(ytr), generator=gen).split(self.batch_size):
                opt.zero_grad()
                loss = loss_fn(net(Xtr[idx]).squeeze(1), ytr[idx])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val = loss_fn(net(Xva).squeeze(1), yva).item()
                train = loss_fn(net(Xtr).squeeze(1), ytr).item()
            self.history_.append((train, val))
            if val < best - 1e-4:
                best, since_best = val, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
                self.best_epoch_ = epoch + 1
            else:
                since_best += 1
                if since_best >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net_ = net.eval()
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            p = torch.sigmoid(self.net_(torch.from_numpy(np.asarray(X, dtype=np.float32))).squeeze(1)).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_model(name, **params):
    """Untuned model by name; params override defaults (used for tuned refits)."""
    if name == "logreg":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, **params))])
    if name == "rf":
        return RandomForestClassifier(class_weight="balanced_subsample", random_state=0, n_jobs=-1, **params)
    if name == "svc":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=0,
                                     **params))])
    if name == "mlp":
        return Pipeline([("scaler", StandardScaler()), ("clf", TorchMLPClassifier(**params))])
    raise ValueError(name)


def fit_params_for(name, groups):
    """The MLP's early-stopping split needs the sequence ids; other models need nothing."""
    return {"clf__val_groups": groups} if name == "mlp" else {}
