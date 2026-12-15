"""Label-permutation null, single-gene and nearest-centroid baselines for the IPF-vs-control task.

Peer-review response (items: "what does an AUC of ~1 mean?"). Runs on GSE150910 IPF and control
samples. Pipeline per outer fold (all label-dependent steps use the training fold only):
    ANOVA F top-K genes -> classifier -> AUC on the held-out fold.
Label-free preprocessing (log2(CPM+1), CPM filter, within-cohort z-score) is done once.

Usage:
    python permutation_baselines.py COUNTS.csv.gz METADATA.csv OUTDIR [--n-perm 100] [--seed 20260916]
COUNTS: genes x samples count matrix (gene symbols as index). METADATA: sample-indexed CSV with a
`diagnosis` column holding ipf / control / chp. Only ipf and control rows are used.
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
TOP_K = 200
MODELS = {
    "Elastic-Net": lambda s: LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.1,
                                                class_weight="balanced", max_iter=5000, random_state=s),
    "Linear SVM": lambda s: LinearSVC(C=0.01, class_weight="balanced", max_iter=20000, random_state=s),
    "Random Forest": lambda s: RandomForestClassifier(n_estimators=500, min_samples_leaf=3, class_weight="balanced",
                                                      n_jobs=2, random_state=s),
    "XGBoost": lambda s: XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, n_jobs=2, random_state=s,
                                       eval_metric="logloss", verbosity=0),
}


def load(counts_path, meta_path):
    c = pd.read_csv(counts_path, index_col=0)
    c = c[~c.index.duplicated()]
    m = pd.read_csv(meta_path, index_col=0)
    m = m[m.diagnosis.isin(["ipf", "control"])]
    c = c[m.index]
    cpm = c / c.sum() * 1e6
    keep = (cpm >= 1).mean(axis=1) >= 0.20          # label-free gene filter
    x = np.log2(cpm[keep] + 1).T                    # samples x genes
    x = (x - x.mean()) / x.std()                    # within-cohort z-score (label-free)
    y = (m.diagnosis == "ipf").astype(int).values
    return x.dropna(axis=1), y


def score(model, Xtr, ytr, Xte):
    model.fit(Xtr, ytr)
    return model.decision_function(Xte) if hasattr(model, "decision_function") else model.predict_proba(Xte)[:, 1]


def cv_run(X, y, seed, genes, want_baselines=False):
    """Mean outer-fold AUC per model (and per fold / baselines when asked)."""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    folds, base = [], []
    for k, (tr, te) in enumerate(skf.split(X, y)):
        F, _ = f_classif(X[tr], y[tr])
        F = np.nan_to_num(F)
        top = np.argsort(F)[::-1][:TOP_K]
        Xtr, Xte = X[tr][:, top], X[te][:, top]
        for name, make in MODELS.items():
            folds.append(dict(model=name, fold=k + 1, auc=roc_auc_score(y[te], score(make(seed), Xtr, y[tr], Xte))))
        if want_baselines:
            # nearest centroid on the in-fold top-K genes
            mu1, mu0 = Xtr[y[tr] == 1].mean(0), Xtr[y[tr] == 0].mean(0)
            s = np.linalg.norm(Xte - mu0, axis=1) - np.linalg.norm(Xte - mu1, axis=1)
            base.append(dict(model="Nearest centroid (top 200)", fold=k + 1, auc=roc_auc_score(y[te], s)))
            # best single gene chosen in the training fold
            g = int(np.argmax(F))
            sign = np.sign(X[tr][y[tr] == 1, g].mean() - X[tr][y[tr] == 0, g].mean())
            base.append(dict(model=f"Best single gene in training fold", fold=k + 1,
                             auc=roc_auc_score(y[te], sign * X[te][:, g]), gene=genes[g]))
            for gene in ["COL10A1", "CTHRC1", "MMP7"]:
                if gene in genes:
                    j = list(genes).index(gene)
                    sign = np.sign(X[tr][y[tr] == 1, j].mean() - X[tr][y[tr] == 0, j].mean())
                    base.append(dict(model=f"{gene} alone", fold=k + 1, auc=roc_auc_score(y[te], sign * X[te][:, j])))
    out = pd.DataFrame(folds)
    return out, pd.DataFrame(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("counts"); ap.add_argument("meta"); ap.add_argument("outdir")
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260916)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    X, y = load(a.counts, a.meta)
    genes = np.array(X.columns); X = X.values
    print(f"samples {len(y)} (IPF {y.sum()}, control {(1 - y).sum()}), genes {X.shape[1]}", flush=True)
    real, base = cv_run(X, y, a.seed, genes, want_baselines=True)
    real.to_csv(f"{a.outdir}/observed_per_fold_auc.csv", index=False)
    base.to_csv(f"{a.outdir}/baseline_per_fold_auc.csv", index=False)
    rng = np.random.default_rng(a.seed)
    nulls = []
    t0 = time.time()
    for p in range(a.n_perm):
        yp = rng.permutation(y)
        r, _ = cv_run(X, yp, a.seed + p + 1, genes)
        r = r.groupby("model").auc.mean().rename("null_mean_auc").reset_index()
        r["perm"] = p + 1
        nulls.append(r)
        if (p + 1) % 10 == 0:
            print(f"perm {p + 1}/{a.n_perm}  {time.time() - t0:.0f}s", flush=True)
            pd.concat(nulls).to_csv(f"{a.outdir}/permutation_null_auc.csv", index=False)
    nul = pd.concat(nulls)
    nul.to_csv(f"{a.outdir}/permutation_null_auc.csv", index=False)
    obs = real.groupby("model").auc.agg(["mean", "min", "max"]).rename(columns=lambda c: f"observed_{c}")
    rows = []
    for m, o in obs.iterrows():
        n = nul[nul.model == m].null_mean_auc.values
        rows.append(dict(model=m, observed_mean_auc=o.observed_mean, observed_min_fold=o.observed_min,
                         observed_max_fold=o.observed_max, null_mean=n.mean(), null_sd=n.std(ddof=1),
                         null_max=n.max(), n_perm=len(n),
                         p_value=(1 + (n >= o.observed_mean).sum()) / (1 + len(n))))
    b = base.groupby("model").auc.agg(["mean", "min", "max"])
    for m, o in b.iterrows():
        rows.append(dict(model=m, observed_mean_auc=o["mean"], observed_min_fold=o["min"], observed_max_fold=o["max"]))
    pd.DataFrame(rows).to_csv(f"{a.outdir}/summary.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(), flush=True)
    if "gene" in base:
        print(base.dropna(subset=["gene"])[["fold", "gene", "auc"]].to_string())


if __name__ == "__main__":
    main()
