"""Helpers for the segmentation notebooks in PCA/ (kept out of utils.py on purpose).

Pipeline: stay-level indicator table -> group profiles (optionally shrunk toward
the overall mean) -> standardize -> PCA -> clustering. Every function takes data
from one period only; callers decide which years go in (train < 2022, val 2022).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
import utils  # noqa: E402

# Profile statistics. Rates are means of 0/1 indicators; two are medians.
RATE_COLS = {
    "adoption_rate": "out_Adoption", "transfer_rate": "out_Transfer",
    "return_to_owner_rate": "out_Return to Owner", "euthanasia_rate": "out_Euthanasia",
    "long_stay_share": "long_stay", "stray_share": "is_stray",
    "owner_surrender_share": "is_surrender", "not_normal_condition_share": "not_normal",
    "puppy_share": "is_young", "fixed_at_intake_share": "is_fixed", "mix_share": "is_mix",
    "named_share": "has_name", "repeat_visit_share": "is_return",
}
MEDIAN_COLS = {"median_stay_days": "los_valid", "median_age_years": "age_years"}
FEATS = ["adoption_rate", "transfer_rate", "return_to_owner_rate", "euthanasia_rate",
         "median_stay_days", "long_stay_share", "stray_share", "owner_surrender_share",
         "not_normal_condition_share", "median_age_years", "puppy_share",
         "fixed_at_intake_share", "mix_share", "named_share", "repeat_visit_share"]


def stay_table(ep: pd.DataFrame, species: str, start=None, end=None) -> pd.DataFrame:
    """Dog or cat stays with intake date in [start, end), plus 0/1 indicators."""
    d = ep[ep["animal_type"] == species]
    if start is not None:
        d = d[d["intake_dt"] >= start]
    if end is not None:
        d = d[d["intake_dt"] < end]
    d = d.copy()
    done = (d["has_outcome"] == 1) & (d["los_suspect"] == 0)
    d["los_valid"] = d["los_days"].where(done)
    d["long_stay"] = (d["los_days"] >= 30).astype(float).where(done)
    known = d["outcome_group"].isin(utils.OUTCOME_CLASSES)
    for c in utils.OUTCOME_CLASSES:
        d[f"out_{c}"] = (d["outcome_group"] == c).astype(float).where(known)
    d["is_stray"] = (d["intake_type"] == "Stray").astype(float)
    d["is_surrender"] = (d["intake_type"] == "Owner Surrender").astype(float)
    d["not_normal"] = (d["intake_condition"] != "Normal").astype(float)
    d["is_young"] = (d["age_days"] < 182).astype(float).where(d["age_days"].notna())
    d["is_fixed"] = (d["fixed_status"] == "Fixed").astype(float)
    d["age_years"] = d["age_days"] / 365.25
    return d


def profiles(d: pd.DataFrame, key, min_n: int = 100, shrink: float = 0.0,
             keep=None, prior: pd.Series | None = None) -> pd.DataFrame:
    """One row per group. `shrink` = pseudo-count k: each rate becomes
    (sum + k * overall) / (n + k); medians become (n*median + k*overall)/(n + k).
    `keep` forces a fixed set of groups (e.g. the training breeds); `prior`
    gives the overall values to shrink toward (default: this data)."""
    g = d.groupby(key)
    out = pd.DataFrame({"n_stays": g.size()})
    overall = prior if prior is not None else overall_values(d)
    for name, col in {**RATE_COLS, **MEDIAN_COLS}.items():
        n = g[col].count()
        val = g[col].mean() if name in RATE_COLS else g[col].median()
        if shrink:
            val = (n * val.fillna(overall[name]) + shrink * overall[name]) / (n + shrink)
        out[name] = val
    if keep is not None:
        out = out.reindex(keep)
    else:
        out = out[out["n_stays"] >= min_n]
    return out.sort_values("n_stays", ascending=False)


def overall_values(d: pd.DataFrame) -> pd.Series:
    vals = {name: d[col].mean() for name, col in RATE_COLS.items()}
    vals.update({name: d[col].median() for name, col in MEDIAN_COLS.items()})
    return pd.Series(vals)


def n_pcs_for(evr: np.ndarray, target: float = 0.8) -> int:
    return int(np.argmax(np.cumsum(evr) >= target) + 1)


class Segmenter:
    """Standardize -> PCA -> clustering, fit on one profile table, reusable to
    project new profiles (e.g. a later year) into the same space."""

    def __init__(self, k: int = 3, n_pc: int | None = None, method: str = "kmeans",
                 seed: int = utils.SEED, weights: np.ndarray | None = None):
        self.k, self.n_pc, self.method, self.seed, self.weights = k, n_pc, method, seed, weights

    def fit(self, prof: pd.DataFrame, feats=FEATS):
        self.feats = list(feats)
        X = prof[self.feats].to_numpy(float)
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        full = PCA(random_state=self.seed).fit(Z)
        self.evr_ = full.explained_variance_ratio_
        n = self.n_pc or n_pcs_for(self.evr_)
        self.pca = PCA(n, random_state=self.seed).fit(Z)
        S = self.pca.transform(Z)
        self.scores_ = S
        if self.method == "kmeans":
            self.model = KMeans(self.k, n_init=20, random_state=self.seed).fit(S, sample_weight=self.weights)
            lab = self.model.labels_
        elif self.method == "gmm":
            self.model = GaussianMixture(self.k, n_init=5, covariance_type="full",
                                         random_state=self.seed).fit(S)
            lab = self.model.predict(S)
        elif self.method == "ward":
            self.model = AgglomerativeClustering(self.k, linkage="ward").fit(S)
            lab = self.model.labels_
            self.centers_ = np.vstack([S[lab == j].mean(0) for j in range(self.k)])
        else:
            raise ValueError(self.method)
        self.labels_ = pd.Series(lab, index=prof.index, name="segment")
        return self

    def transform(self, prof: pd.DataFrame) -> np.ndarray:
        return self.pca.transform(self.scaler.transform(prof[self.feats].to_numpy(float)))

    def predict(self, prof: pd.DataFrame) -> pd.Series:
        S = self.transform(prof)
        if self.method == "ward":
            lab = ((S[:, None, :] - self.centers_[None]) ** 2).sum(-1).argmin(1)
        else:
            lab = self.model.predict(S)
        return pd.Series(lab, index=prof.index, name="segment")


def align(ref: pd.Series, other: pd.Series) -> pd.Series:
    """Relabel `other` to best match `ref` (Hungarian on the contingency table)."""
    idx = ref.index.intersection(other.index)
    a, b = ref[idx].to_numpy(), other[idx].to_numpy()
    k = max(a.max(), b.max()) + 1
    cont = np.zeros((k, k))
    np.add.at(cont, (b, a), 1)
    r, c = linear_sum_assignment(-cont)
    return other.map(dict(zip(r, c)))


def order_by(labels: pd.Series, prof: pd.DataFrame, col: str = "adoption_rate") -> pd.Series:
    """Renumber segments so 0 has the highest stay-weighted `col`."""
    w = prof.loc[labels.index, "n_stays"]
    m = (prof.loc[labels.index, col] * w).groupby(labels).sum() / w.groupby(labels).sum()
    return labels.map({old: new for new, old in enumerate(m.sort_values(ascending=False).index)})


def bootstrap_stays(d: pd.DataFrame, key, rng: np.random.Generator) -> pd.DataFrame:
    """Resample stays with replacement within each group (group sizes kept)."""
    codes, uniq = pd.factorize(d[key] if isinstance(key, str) else pd.MultiIndex.from_frame(d[key]))
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    c_sorted = codes[order]
    pick = starts[c_sorted] + (rng.random(len(d)) * sizes[c_sorted]).astype(int)
    return d.iloc[order[pick]]


def weighted_mean(prof: pd.DataFrame, labels: pd.Series, feats=FEATS) -> pd.DataFrame:
    w = prof.loc[labels.index, "n_stays"]
    out = prof.loc[labels.index, feats].mul(w, axis=0).groupby(labels).sum().div(w.groupby(labels).sum(), axis=0)
    out.insert(0, "n_groups", labels.value_counts().sort_index())
    out.insert(1, "n_stays", w.groupby(labels).sum())
    return out


__all__ = ["stay_table", "profiles", "overall_values", "Segmenter", "align", "order_by",
           "bootstrap_stays", "weighted_mean", "adjusted_rand_score", "silhouette_score", "FEATS"]
