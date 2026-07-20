"""
Neural anomaly detector — deliberate foil.
Small autoencoder on tabular prevalence data.
NS cells handled naively (mean imputation) — this is the point.
Reconstruction error = anomaly score.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor  # or torch below
# For sklearn-only v1 (no torch dep): use MLPRegressor as autoencoder proxy

# ── DATA PREP ────────────────────────────────────────────────────────────────
# Features per cell: [dept_id_encoded, year, sex_encoded, age_encoded]
# Target: prev_obs (prevalence)
# NS cells: impute with mean prevalence (NAIVE — the honest failure mode)

def prepare_neural_features(df):
    """
    Naive NS handling: replace NaN prev with mean.
    This is exactly wrong — it treats missing counts as average-prevalence
    rather than as evidence of low count.
    """
    df = df.copy()
    mean_prev = df["prev_obs"].mean()    # computed on observed only
    df["prev_imputed"] = df["prev_obs"].fillna(mean_prev)  # ← the bug
    df["ns_flag"] = df["is_ns"].astype(float)              # but no model for it
    
    # One-hot encode dept (or use dept_id directly as ordinal — same naive treatment)
    dept_dummies = pd.get_dummies(df["dept_id"], prefix="dept")
    year_scaled  = (df["annee"] - 2015) / 8.0
    
    X = np.column_stack([
        year_scaled.values,
        df["ns_flag"].values,
        dept_dummies.values,
    ])
    y = df["prev_imputed"].values
    return X, y

# ── AUTOENCODER (sklearn proxy) ──────────────────────────────────────────────
# "Autoencoder" via MLPRegressor with bottleneck: input → hidden(8) → output
# Reconstruction error on held-out years = anomaly score.
# 
# Honest note for the post:
#   - No uncertainty quantification
#   - NS imputed as mean → model sees nothing special about DROM small-pop cells
#   - Will confidently assign low reconstruction error to cells that are
#     anomalous *precisely because* they are censored
#   - This is the calibration failure: high confidence, wrong direction

class NaiveAutoencoder:
    """Thin wrapper for the blog's foil."""
    
    def __init__(self, hidden_size=16, latent_size=8):
        self.encoder = MLPRegressor(
            hidden_layer_sizes=(hidden_size, latent_size),
            activation="relu",
            random_state=42,
            max_iter=500,
        )
        # sklearn can't do true autoencoder cleanly; we train encoder→target
        # as a dimensionality reduction step, then measure residuals.
        # For post: acknowledge this approximation; a torch 2-layer AE is 10 lines.
    
    def fit(self, X_train, y_train):
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_train)
        self.encoder.fit(X_scaled, y_train)
        train_pred = self.encoder.predict(X_scaled)
        self.train_residuals = y_train - train_pred
        self.threshold_ = np.percentile(np.abs(self.train_residuals), 95)
    
    def anomaly_score(self, X, y_obs):
        """Returns [0,1] scores. High = anomalous by reconstruction error."""
        X_scaled = self.scaler.transform(X)
        y_pred = self.encoder.predict(X_scaled)
        residuals = np.abs(y_obs - y_pred)
        # Normalize to [0,1] against training distribution
        scores = np.clip(residuals / (self.threshold_ + 1e-8), 0, 1)
        return scores, y_pred

# ── CALIBRATION COMPARISON ───────────────────────────────────────────────────
# This is the core of the post. Both models output anomaly scores in [0,1].
# Ground truth: inject known anomalies (synthetic; or use actual 2022-2023 data
# as held-out set with known NS structure as pseudo-labels).
#
# Reliability diagram:
#   - Bin scores into 10 buckets [0,.1), [.1,.2), ..., [.9,1]
#   - For each bucket: what fraction of flagged cells are TRUE anomalies?
#   - Well-calibrated: bucket midpoint ≈ fraction
#
# ECE (Expected Calibration Error):
#   ECE = sum_b |B_b| / N * |acc_b - conf_b|
#   where acc_b = fraction truly anomalous in bucket b
#         conf_b = mean score in bucket b

def reliability_diagram(scores, labels, n_bins=10, ax=None, label=""):
    """
    scores: array in [0,1]
    labels: binary, 1 = true anomaly
    """
    import matplotlib.pyplot as plt
    bins = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    fracs, confs, sizes = [], [], []
    
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (scores >= lo) & (scores < hi)
        if mask.sum() > 0:
            fracs.append(labels[mask].mean())
            confs.append(scores[mask].mean())
            sizes.append(mask.sum())
        else:
            fracs.append(np.nan)
            confs.append((lo + hi) / 2)
            sizes.append(0)
    
    fracs = np.array(fracs)
    confs = np.array(confs)
    sizes = np.array(sizes)
    ece = np.nansum(sizes / sizes.sum() * np.abs(fracs - confs))
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax.scatter(confs, fracs, s=sizes / sizes.max() * 200,
               alpha=0.7, label=f"{label} (ECE={ece:.3f})")
    ax.set_xlabel("Mean anomaly score (confidence)")
    ax.set_ylabel("Fraction truly anomalous")
    ax.set_title(f"Reliability diagram — {label}")
    ax.legend()
    return ece

# ── STUB: comparison plot ─────────────────────────────────────────────────────
# fig, axes = plt.subplots(1, 2, figsize=(10, 4))
# ece_bayes  = reliability_diagram(bayes_scores, true_labels, ax=axes[0], label="Hierarchical Bayes")
# ece_neural = reliability_diagram(neural_scores, true_labels, ax=axes[1], label="Naive autoencoder")
# plt.tight_layout()
# plt.savefig("calibration_comparison.png", dpi=150)
# print(f"ECE Bayes: {ece_bayes:.3f} | ECE Neural: {ece_neural:.3f}")
