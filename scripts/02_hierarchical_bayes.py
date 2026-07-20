"""
Hierarchical Bayesian anomaly detector.
Column names confirmed from actual CSV schema.
"""

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from pathlib import Path
from data_loading_pattern import (
    load_effectifs, filter_cancers, filter_granular, DROM_CODES,
    WORKED_EXAMPLE_NIV2,
)

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(42)
CENSORING_THRESHOLD = 11   # NS rule: count < 11 → suppressed

# ── DATA PREP (real CSV) ──────────────────────────────────────────────────────
# Worked example: "Autres cancers" (cervical is not broken out in this dataset).
# Grain: GRANULAR cells (single age-class × single sex) — that is where NS lives;
# the all-ages/all-sexes aggregate has ≈0% NS so the censored term never fires.
#
# ⚠ OPEN MODELLING QUESTION (decide before flipping use_synthetic=False):
#   The linear predictor below is logit(p) = μ + α_dept + β·t, with NO age or sex
#   covariate. Granular cells give many rows per dept×year (one per age×sex), so
#   this model is under-specified for granular data and the prior μ=-3.5 makes
#   the censored logcdf(10) underflow to -inf at the initial point for large Npop
#   cells (would block NUTS init). Resolve grain + prior before real-data sampling.
def prepare_model_data(use_synthetic=False):
    if use_synthetic:
        return _make_synthetic()

    df = load_effectifs()
    df_c = filter_granular(filter_cancers(df))     # granular cells, no '999'

    sub = df_c[df_c["patho_niv2"] == WORKED_EXAMPLE_NIV2].copy()

    # Encode dept as integer index
    depts = sorted(sub["dept"].unique())
    dept_to_idx = {d: i for i, d in enumerate(depts)}
    sub["dept_idx"] = sub["dept"].map(dept_to_idx)
    sub["year_idx"] = sub["annee"] - sub["annee"].min()

    return sub, depts

def _make_synthetic():
    """Synthetic fallback — structure-preserving, no real data needed."""
    N_DEPTS = 96
    DROM_IDX = list(range(91, 96))
    years = np.arange(2015, 2024)
    
    dept_effects = rng.normal(0, 0.4, N_DEPTS)
    dept_effects[DROM_IDX] += rng.normal(-0.3, 0.2, 5)
    
    pop_mainland = rng.integers(200_000, 3_000_000, N_DEPTS - 5)
    pop_drom     = rng.integers(50_000, 150_000, 5)
    pop = np.concatenate([pop_mainland, pop_drom])
    
    rows = []
    for t, year in enumerate(years):
        for d in range(N_DEPTS):
            year_eff = 0.01*(t-4) - (0.15 if year==2020 else 0)
            log_prev = -3.5 + dept_effects[d] + year_eff + rng.normal(0, 0.05)
            p_true = 1 / (1 + np.exp(-log_prev))
            count  = rng.binomial(int(pop[d]*0.6), p_true)
            rows.append({
                "dept": str(d).zfill(2),
                "dept_idx": d,
                "annee": year,
                "year_idx": t,
                "Npop_num": pop[d],
                "is_ns": count < CENSORING_THRESHOLD,
                "Ntop_num": np.nan if count < CENSORING_THRESHOLD else float(count),
                "is_drom": d in DROM_IDX,
            })
    
    df = pd.DataFrame(rows)
    depts = sorted(df["dept"].unique())
    return df, depts

# ── LOAD DATA ────────────────────────────────────────────────────────────────
# Set use_synthetic=True until EDA confirms real filter strings work
df_model, depts = prepare_model_data(use_synthetic=True)
N_DEPTS = len(depts)

print(f"Model data: {len(df_model)} rows, {N_DEPTS} depts")
print(f"NS rate: {df_model['is_ns'].mean():.1%}")

# Arrays for PyMC
dept_idx  = df_model["dept_idx"].values
year_idx  = df_model["year_idx"].values
pop_obs   = df_model["Npop_num"].fillna(1).values.astype(int)
is_ns     = df_model["is_ns"].values
count_obs = df_model["Ntop_num"].fillna(0).values.astype(int)

# ── HIERARCHICAL BAYESIAN MODEL ───────────────────────────────────────────────
#
# Generative structure:
#   logit(p_{d,t}) = μ + α_d + β·t
#   α_d ~ Normal(0, σ_dept)          [partial pooling across départements]
#   y_{d,t} ~ Binomial(pop_{d,t}, p_{d,t})
#
# Censored cells (is_ns=True):
#   likelihood contribution = P(Y < 11) = Binomial.CDF(10)
#   = pm.Potential with logcdf(10)
#   This is MNAR handled correctly — the model "knows" count landed in [0,10]
#   and updates p accordingly, rather than pretending it never happened.
#
# Anomaly score: posterior predictive tail probability.

with pm.Model() as hier_model:

    # ── Priors ──────────────────────────────────────────────────────────────
    mu_global  = pm.Normal("mu_global", mu=-3.5, sigma=1.0)
    sigma_dept = pm.HalfNormal("sigma_dept", sigma=0.5)
    alpha_dept = pm.Normal("alpha_dept", mu=0.0, sigma=sigma_dept, shape=N_DEPTS)
    beta_time  = pm.Normal("beta_time", mu=0.0, sigma=0.1)

    # ── Linear predictor ────────────────────────────────────────────────────
    logit_p = mu_global + alpha_dept[dept_idx] + beta_time * year_idx
    p = pm.Deterministic("p", pm.math.sigmoid(logit_p))

    # ── Likelihood — observed (non-NS) cells ─────────────────────────────────
    obs_mask = ~is_ns
    if obs_mask.any():
        pm.Binomial(
            "y_obs",
            n=pop_obs[obs_mask],
            p=p[obs_mask],
            observed=count_obs[obs_mask],
        )

    # ── Censored likelihood — NS cells ────────────────────────────────────────
    # NS rule: count < 11, i.e. count ∈ {0,1,...,10}
    # Likelihood contribution: P(Y ≤ 10 | n, p) = Binomial CDF at 10
    # logcdf(10) is correct because Binomial is discrete:
    #   CDF(10) = P(Y ≤ 10) = P(Y < 11) — exact match to NS rule threshold
    if is_ns.any():
        y_ns_dist = pm.Binomial.dist(n=pop_obs[is_ns], p=p[is_ns])
        # PyMC 6: the `.logcdf()` method on a dist RV was removed; use the
        # functional form pm.logcdf(rv, value). Math is identical: P(Y <= 10).
        pm.Potential("y_ns_censored", pm.logcdf(y_ns_dist, CENSORING_THRESHOLD - 1))
        # Note: CENSORING_THRESHOLD - 1 = 10, because P(Y < 11) = P(Y ≤ 10) = CDF(10)

    # ── Posterior predictive ─────────────────────────────────────────────────
    y_pred = pm.Binomial("y_pred", n=pop_obs, p=p, shape=len(df_model))

print("Model built successfully.")

# Verify model compiles (no sampling)
with hier_model:
    initial_point = hier_model.initial_point()
    logp = hier_model.compile_logp()(initial_point)
    print(f"Initial log-probability: {logp:.2f}")
    print("logp is finite:", np.isfinite(logp))

# ── INFERENCE (uncomment when ready) ─────────────────────────────────────────
# with hier_model:
#     trace = pm.sample(
#         draws=1000, tune=1000,
#         target_accept=0.9,
#         chains=4, cores=4,
#         random_seed=42,
#         progressbar=True,
#         idata_kwargs={"log_likelihood": True},
#     )
#     pm.sample_posterior_predictive(trace, extend_inferencedata=True)
# az.to_netcdf(trace, "outputs/trace_hierarchical.nc")

# ── ANOMALY SCORE FUNCTION ────────────────────────────────────────────────────
def bayesian_anomaly_scores(trace, df_eval):
    """
    Two-sided posterior predictive tail probability.
    For cell i with observed count y_i:
      score_i = 2 * min(P(Y_pred ≤ y_i), P(Y_pred ≥ y_i))
    Clipped to [0,1]. Score near 0 = anomalous. Score near 0.5 = typical.
    
    For NS cells: y_i is unobserved.
      score_i = P(Y_pred < 11) — how expected is the suppression itself?
      Low score = model expected a larger count → genuine anomaly signal.
    """
    ppc = trace.posterior_predictive["y_pred"].values  # shape (chains, draws, n_cells)
    ppc_flat = ppc.reshape(-1, ppc.shape[-1])          # (samples, n_cells)
    
    scores = np.zeros(len(df_eval))
    for i, (_, row) in enumerate(df_eval.iterrows()):
        samples = ppc_flat[:, i]
        if row["is_ns"]:
            # NS anomaly: was suppression expected?
            scores[i] = (samples < CENSORING_THRESHOLD).mean()
        else:
            y = int(row["Ntop_num"])
            p_lower = (samples <= y).mean()
            p_upper = (samples >= y).mean()
            scores[i] = 2 * min(p_lower, p_upper)
    
    return np.clip(scores, 0, 1)
