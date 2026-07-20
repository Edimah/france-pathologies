"""
Rung-1 analysis — produce the Post-1 figures.

Worked example: women 40-74, "Autres cancers" (cervical is NOT broken out in this
dataset; Cnam folds it into "Autres cancers"). Grain: GRANULAR cells (single
age-class x single sex x top), where the NS signal lives. Public ODbL data only
(Cnam Cartographie des pathologies, data.ameli.fr). No CRCDC data touched.

Comparison is censored-vs-naive of the SAME hierarchical model — NO neural net.
The ONLY thing that changes between the two fits is how NS (count < 11) cells
enter the likelihood:

  CENSORED : NS cells contribute the Binomial left-tail  log P(Y <= 10)  (exact
             censoring; pm.logcdf).  Small-rate prior on the log-rate keeps NUTS
             off the init cliff (see the cliff figure / section 5).
  NAIVE    : NS cells imputed at the censoring cap (count = 10) and treated as
             ordinary observations. The largest count consistent with "< 11" —
             the *least* biased naive fill, so the comparison is not rigged
             against the naive twin.

Outputs
  outputs/trace_censored.nc, outputs/trace_naive.nc      (saved traces)
  outputs/rung1_report.txt                               (R-hat, divergences, ECE)
  <blog>/assets/img/posterior-intervals-approach1.png
  <blog>/assets/img/reliability-diagram.png
  <blog>/assets/img/init-cliff.png
"""
import os
from pathlib import Path

_WRAP = Path(__file__).resolve().parent / "clang++_nold64.sh"
os.environ["PYTENSOR_FLAGS"] = f"cxx={_WRAP}"

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt
from scipy.stats import binom, betabinom

from data_loading_pattern import (
    load_effectifs, filter_cancers, filter_granular, WORKED_EXAMPLE_NIV2,
)

# ── config ────────────────────────────────────────────────────────────────────
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
BLOG_IMG = Path(os.environ.get("BLOG_IMG", "../website/assets/img")).expanduser()
BLOG_IMG.mkdir(parents=True, exist_ok=True)

THRESHOLD = 11                       # NS rule: count < 11 suppressed
NAIVE_FILL = THRESHOLD - 1           # = 10, largest count consistent with "< 11"
AGE_40_74 = [f"de {a} à {a+4} ans" for a in range(40, 75, 5)]
SEED = 42
DRAWS, TUNE, CHAINS = 1000, 1000, 4

# house style — colourblind-safe, consistent scheme
C_CENS = "#4393c3"   # censored model (blue)
C_NAIVE = "#fd8d3c"  # naive model   (orange)
C_GREY = "#4d4d4d"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150,
                     "font.size": 10, "axes.titlesize": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

rng = np.random.default_rng(SEED)
report = []
def emit(s=""):
    print(s, flush=True); report.append(s)

# ── data (Approach 1 subset) ──────────────────────────────────────────────────
df = load_effectifs()
auc = filter_granular(filter_cancers(df))
auc = auc[auc["patho_niv2"] == WORKED_EXAMPLE_NIV2].copy()
sub = auc[(auc["libelle_sexe"] == "femmes") &
          (auc["libelle_classe_age"].isin(AGE_40_74))].copy().reset_index(drop=True)

depts = sorted(sub["dept"].unique())
d2i = {d: i for i, d in enumerate(depts)}
N_DEPTS = len(depts)
dept_idx = sub["dept"].map(d2i).values
year0 = int(sub["annee"].min())
year_idx = (sub["annee"] - year0).values.astype(float)
pop = sub["Npop_num"].fillna(1).values.astype(int)
is_ns = sub["is_ns"].values
count = sub["Ntop_num"].fillna(0).values.astype(int)

emit("=" * 70)
emit("RUNG-1 ANALYSIS — women 40-74, 'Autres cancers', granular cells")
emit("=" * 70)
emit(f"rows={len(sub)}  depts={N_DEPTS}  years={year0}-{int(sub['annee'].max())}")
emit(f"NS cells={int(is_ns.sum())}  NS rate={is_ns.mean():.3%}")
emit(f"NS concentration: {int(is_ns.sum())} NS cells across "
     f"{sub.loc[is_ns,'dept'].nunique()} départements "
     f"(top: {sub.loc[is_ns,'dept'].value_counts().head(3).to_dict()})")
emit("NAIVE twin: NS imputed at cap count=10 (largest value consistent with <11).")
emit("")


# ── model builder ─────────────────────────────────────────────────────────────
def build(mode):
    """mode in {'censored','naive'}. Same priors/predictor; only NS handling differs.
    Small-rate prior mu ~ Normal(-4, 1): prevalence ~ 0, keeps init p small so the
    censored logcdf stays finite (off the init cliff)."""
    obs = ~is_ns
    with pm.Model() as m:
        mu = pm.Normal("mu_global", -4.0, 1.0)            # small-rate prior
        sigma_dept = pm.HalfNormal("sigma_dept", 0.5)
        # non-centred dept effects — avoids the funnel
        alpha_raw = pm.Normal("alpha_dept_raw", 0.0, 1.0, shape=N_DEPTS)
        alpha = pm.Deterministic("alpha_dept", alpha_raw * sigma_dept)
        beta = pm.Normal("beta_time", 0.0, 0.1)
        # Beta-Binomial: ANALYTIC overdispersion (concentration kappa) absorbs the
        # within-dept-year age/sub-cancer heterogeneity WITHOUT 19k latent cell
        # terms — the per-cell-eps version would not mix (R-hat 1.5, ESS 7-11).
        log_kappa = pm.Normal("log_kappa", 3.0, 1.0)
        kappa = pm.Deterministic("kappa", pt.exp(log_kappa))
        eta = mu + alpha[dept_idx] + beta * year_idx
        p = pm.math.sigmoid(eta)
        a, b = p * kappa, (1.0 - p) * kappa

        if mode == "censored":
            pm.BetaBinomial("y_obs", n=pop[obs], alpha=a[obs], beta=b[obs],
                            observed=count[obs])
            if is_ns.any():
                # exact log P(Y <= 10) = logsumexp_{k=0..10} logpmf(k); Beta-Binomial
                bb = pm.BetaBinomial.dist(n=pop[is_ns], alpha=a[is_ns], beta=b[is_ns])
                logps = pt.stack([pm.logp(bb, k) for k in range(THRESHOLD)])  # (11,n_ns)
                mx = pt.max(logps, axis=0)
                log_cdf10 = mx + pt.log(pt.sum(pt.exp(logps - mx), axis=0))
                pm.Potential("y_ns_censored", pt.sum(log_cdf10))
        elif mode == "naive":
            count_imp = count.copy()
            count_imp[is_ns] = NAIVE_FILL                 # impute at cap, treat as observed
            pm.BetaBinomial("y_obs", n=pop, alpha=a, beta=b, observed=count_imp)
        else:
            raise ValueError(mode)
    return m


def fit(mode):
    emit(f"── Fitting {mode.upper()} model ──")
    with build(mode):
        idata = pm.sample(draws=DRAWS, tune=1500, chains=CHAINS, cores=CHAINS,
                          target_accept=0.95, random_seed=SEED, progressbar=False,
                          idata_kwargs={"log_likelihood": False})
    ndiv = int(idata.sample_stats["diverging"].sum())
    summ = az.summary(idata, var_names=["mu_global", "sigma_dept", "kappa",
                                        "beta_time", "alpha_dept"])
    rhat_max = float(summ["r_hat"].max())
    ess_min = float(summ["ess_bulk"].min())
    emit(f"  divergences={ndiv}/{DRAWS*CHAINS}   max R-hat={rhat_max:.4f}   "
         f"min ESS(bulk)={ess_min:.0f}")
    worst = summ.sort_values("r_hat", ascending=False).head(5)
    emit("  worst params: " +
         ", ".join(f"{i}={float(r):.3f}(ess{int(float(e))})"
                   for i, r, e in zip(worst.index, worst["r_hat"], worst["ess_bulk"])))
    try:
        idata.to_netcdf(str(OUT / f"trace_{mode}.nc"), engine="h5netcdf")
        emit(f"  saved outputs/trace_{mode}.nc")
    except Exception as e:
        import pickle
        with open(OUT / f"trace_{mode}.pkl", "wb") as fh:
            pickle.dump(idata, fh)
        emit(f"  netcdf save failed ({type(e).__name__}); saved outputs/trace_{mode}.pkl")
    emit("")
    return idata


idata_c = fit("censored")
idata_n = fit("naive")


# ── posterior rate reconstruction (numpy, from small params) ──────────────────
def post_logit(idata, di, ti, thin=None):
    """Structural logit samples (S, ncells): mu + alpha_dept + beta*t, plus the
    Beta-Binomial concentration kappa (S,)."""
    po = idata.posterior
    mu = po["mu_global"].values.reshape(-1)
    beta = po["beta_time"].values.reshape(-1)
    alpha = po["alpha_dept"].values.reshape(-1, N_DEPTS)
    kap = po["kappa"].values.reshape(-1)
    if thin:
        sel = np.linspace(0, len(mu) - 1, thin).astype(int)
        mu, beta, alpha, kap = mu[sel], beta[sel], alpha[sel], kap[sel]
    eta = mu[:, None] + alpha[:, di] + beta[:, None] * ti[None, :]
    return eta, kap


def post_p(idata, di, ti, thin=None):
    """Structural dept-year prevalence sigmoid(mu+alpha+beta*t) — no cell noise.
    This is the population-level rate shown in the posterior-intervals figure."""
    eta, _ = post_logit(idata, di, ti, thin)
    return 1.0 / (1.0 + np.exp(-eta))


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE A — posterior intervals, real data: small-N vs large-N département
# ══════════════════════════════════════════════════════════════════════════════
emit("── Figure A: posterior intervals (real data) ──")
PANELS = [("976", "Mayotte (976) — small-N, 32% NS"),
          ("59", "Nord (59) — large-N, 0% NS")]
years = np.arange(year0, int(sub["annee"].max()) + 1)
ti = (years - year0).astype(float)

figA, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
for ax, (dcode, title) in zip(axes, PANELS):
    di = np.full(len(years), d2i[dcode])
    for idata, col, name in [(idata_c, C_CENS, "censored"),
                             (idata_n, C_NAIVE, "naive")]:
        ps = post_p(idata, di, ti) * 100          # (S, nyears) in %
        med = np.median(ps, 0)
        lo, hi = np.percentile(ps, [3, 97], 0)
        ax.fill_between(years, lo, hi, color=col, alpha=0.22, linewidth=0)
        ax.plot(years, med, color=col, lw=2, label=f"{name} (94% band)")
    # observed pooled non-NS prevalence for context
    dd = sub[(sub["dept"] == dcode) & (~is_ns)]
    emp = (dd.groupby("annee").apply(
        lambda g: 100 * g["Ntop_num"].sum() / g["Npop_num"].sum())
        .reindex(years))
    ax.scatter(years, emp.values, s=26, color=C_GREY, zorder=5,
               label="observed (pooled non-NS)")
    nns = int(sub[(sub["dept"] == dcode)]["is_ns"].sum())
    ax.set_title(f"{title}\n{nns} NS cells suppressed")
    ax.set_xlabel("year"); ax.set_ylabel("prevalence p(dept, year)  (%)")
    ax.legend(fontsize=8, frameon=True)
figA.suptitle("Posterior prevalence intervals — censored vs naive (Approach 1, "
              "women 40-74, «Autres cancers»)", fontsize=12)
figA.tight_layout(rect=[0, 0, 1, 0.95])
figA.savefig(BLOG_IMG / "posterior-intervals-approach1.png", bbox_inches="tight")
figA.savefig(OUT / "posterior-intervals-approach1.png", bbox_inches="tight")
plt.close(figA)

# quantify the divergence in the censored dept
di976 = np.full(len(years), d2i["976"])
w_c = np.diff(np.percentile(post_p(idata_c, di976, ti) * 100, [3, 97], 0), axis=0).mean()
w_n = np.diff(np.percentile(post_p(idata_n, di976, ti) * 100, [3, 97], 0), axis=0).mean()
m_c = np.median(post_p(idata_c, di976, ti)) * 100
m_n = np.median(post_p(idata_n, di976, ti)) * 100
emit(f"  Mayotte 94%-band width: censored={w_c:.3f}pp  naive={w_n:.3f}pp  "
     f"(censored/naive={w_c/w_n:.2f}x)")
emit(f"  Mayotte median p: censored={m_c:.3f}%  naive={m_n:.3f}%")
emit(f"  saved posterior-intervals-approach1.png")
emit("")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE B — reliability + ECE, SYNTHETIC-LABEL evaluation
# ══════════════════════════════════════════════════════════════════════════════
# Synthetic labels are the ONLY synthetic part. Model-free ground truth baseline:
#   p_base = count/pop (observed) ; = 5.5/pop (NS, midpoint of [0,10]).
# Inject: 30% of cells flagged anomalous -> logit(p_base) shifted by +/-SHIFT,
#   sign random; draw synthetic count ~ Binomial(pop, p_true); apply the NS rule
#   to the eval count too (so censoring is exercised at eval time, identically for
#   both models). The anomaly SCORE is a calibrated posterior probability that the
#   cell is anomalous, from each model's OWN Beta-Binomial predictive density:
#       P(anom|obs) = π·p1 / (π·p1 + (1-π)·p0)
#   p0 = predictive density under the null; p1 = 0.5[dens(+SHIFT)+dens(-SHIFT)].
#   The evaluator is given the injection parameters (π, SHIFT) — an ORACLE
#   alternative — so the diagram isolates the quality of each model's predictive
#   density (a proper probability, unlike a raw surprise/p-value score).
emit("── Figure B: reliability + ECE (synthetic-label evaluation) ──")
SHIFT, ANOM_FRAC, R_REP = 1.5, 0.30, 4
SCORE_DRAWS = 250
p_base = np.where(is_ns, 5.5 / np.maximum(pop, 1), count / np.maximum(pop, 1))
logit_base = np.log(np.clip(p_base, 1e-9, 1 - 1e-9) /
                    (1 - np.clip(p_base, 1e-9, 1 - 1e-9)))
eta_c, kap_c = post_logit(idata_c, dept_idx, year_idx, thin=SCORE_DRAWS)  # (S,N),(S,)
eta_n, kap_n = post_logit(idata_n, dept_idx, year_idx, thin=SCORE_DRAWS)


def pred_density(eta, kap, delta, y_eval, ns_eval):
    """Marginal Beta-Binomial predictive prob of the eval observation per cell,
    under a logit shift `delta`. Observed cell -> pmf(y); suppressed cell -> cdf(10)."""
    p = 1.0 / (1.0 + np.exp(-(eta + delta)))          # (S,N)
    a = p * kap[:, None]; b = (1.0 - p) * kap[:, None]
    d_obs = betabinom.pmf(y_eval[None, :], pop[None, :], a, b)
    d_ns = betabinom.cdf(THRESHOLD - 1, pop[None, :], a, b)
    return np.where(ns_eval[None, :], d_ns, d_obs).mean(0)   # (N,)


def score(eta, kap, y_eval, ns_eval):
    """Calibrated posterior P(anomaly | observation) in [0,1] from the model's
    Beta-Binomial predictive; oracle alternative (π=ANOM_FRAC, ±SHIFT)."""
    p0 = pred_density(eta, kap, 0.0, y_eval, ns_eval)
    p1 = 0.5 * (pred_density(eta, kap, SHIFT, y_eval, ns_eval) +
                pred_density(eta, kap, -SHIFT, y_eval, ns_eval))
    num = ANOM_FRAC * p1
    return num / (num + (1.0 - ANOM_FRAC) * p0 + 1e-300)


def ece_and_bins(scores, labels, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    conf, frac, size = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mk = (scores >= lo) & (scores < hi if hi < 1 else scores <= hi)
        if mk.sum():
            conf.append(scores[mk].mean()); frac.append(labels[mk].mean())
            size.append(mk.sum())
        else:
            conf.append((lo + hi) / 2); frac.append(np.nan); size.append(0)
    conf, frac, size = map(np.array, (conf, frac, size))
    ece = np.nansum(size / size.sum() * np.abs(frac - conf))
    return ece, conf, frac, size


sc_c, sc_n, lab_all = [], [], []
low_pop_mask = []                       # censored-prone: pop below subset median
pop_med = np.median(pop)
for r in range(R_REP):
    label = rng.random(len(sub)) < ANOM_FRAC
    sign = rng.choice([-1.0, 1.0], len(sub))
    logit_true = logit_base + label * sign * SHIFT
    p_true = 1.0 / (1.0 + np.exp(-logit_true))
    y_eval = rng.binomial(pop, p_true)
    ns_eval = y_eval < THRESHOLD
    sc_c.append(score(eta_c, kap_c, y_eval, ns_eval))
    sc_n.append(score(eta_n, kap_n, y_eval, ns_eval))
    lab_all.append(label)
    low_pop_mask.append(pop < pop_med)
sc_c = np.concatenate(sc_c); sc_n = np.concatenate(sc_n)
lab_all = np.concatenate(lab_all).astype(float)
low_pop_mask = np.concatenate(low_pop_mask)

# discrimination (AUC) alongside calibration (ECE)
def auc(scores, labels):
    order = np.argsort(scores)
    r = np.empty_like(order, dtype=float); r[order] = np.arange(len(scores))
    n1 = labels.sum(); n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (r[labels == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)
auc_c, auc_n = auc(sc_c, lab_all), auc(sc_n, lab_all)

ece_c, conf_c, frac_c, size_c = ece_and_bins(sc_c, lab_all)
ece_n, conf_n, frac_n, size_n = ece_and_bins(sc_n, lab_all)
# restricted to low-population (censoring-prone) cells — where any gap concentrates
ece_c_lp, *_ = ece_and_bins(sc_c[low_pop_mask], lab_all[low_pop_mask])
ece_n_lp, *_ = ece_and_bins(sc_n[low_pop_mask], lab_all[low_pop_mask])

figB, (axL, axR) = plt.subplots(1, 2, figsize=(12, 5.2))
# left: reliability diagram
axL.plot([0, 1], [0, 1], "--", color=C_GREY, lw=1.3, label="perfect calibration")
for conf, frac, size, col, name, ece in [
        (conf_c, frac_c, size_c, C_CENS, "censored", ece_c),
        (conf_n, frac_n, size_n, C_NAIVE, "naive", ece_n)]:
    ok = size > 0
    axL.plot(conf[ok], frac[ok], "-o", color=col, lw=1.8, ms=5,
             label=f"{name}  (ECE={ece:.3f})")
axL.set_xlabel("anomaly score (confidence)")
axL.set_ylabel("fraction truly anomalous (synthetic labels)")
axL.set_title("Reliability diagram")
axL.set_xlim(0, 1); axL.set_ylim(0, 1)
axL.legend(fontsize=8, frameon=True, loc="upper left")
# right: ECE bars, overall vs low-population
labels = ["all cells", "low-pop cells\n(censoring-prone)"]
x = np.arange(2); w = 0.36
axR.bar(x - w/2, [ece_c, ece_c_lp], w, color=C_CENS, label="censored")
axR.bar(x + w/2, [ece_n, ece_n_lp], w, color=C_NAIVE, label="naive")
for xi, (a, b) in zip(x, [(ece_c, ece_n), (ece_c_lp, ece_n_lp)]):
    axR.text(xi - w/2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=8)
    axR.text(xi + w/2, b, f"{b:.3f}", ha="center", va="bottom", fontsize=8)
axR.set_xticks(x); axR.set_xticklabels(labels)
axR.set_ylabel("Expected Calibration Error")
axR.set_title("ECE by cell population")
axR.legend(fontsize=8, frameon=True)
figB.suptitle("Calibration under SYNTHETIC injected anomalies "
              f"(±{SHIFT} logit shift, {int(ANOM_FRAC*100)}% of cells, "
              f"{R_REP} replicates) — labels are synthetic", fontsize=11)
figB.tight_layout(rect=[0, 0, 1, 0.95])
figB.savefig(BLOG_IMG / "reliability-diagram.png", bbox_inches="tight")
figB.savefig(OUT / "reliability-diagram.png", bbox_inches="tight")
plt.close(figB)
emit(f"  synthetic anomaly prevalence: {lab_all.mean():.1%}   "
     f"eval cells (pooled): {len(lab_all)}")
emit(f"  AUC (discrimination): censored={auc_c:.4f}   naive={auc_n:.4f}")
emit(f"  ECE  all cells:      censored={ece_c:.4f}   naive={ece_n:.4f}   "
     f"(naive-censored={ece_n-ece_c:+.4f})")
emit(f"  ECE  low-pop cells:  censored={ece_c_lp:.4f}   naive={ece_n_lp:.4f}   "
     f"(naive-censored={ece_n_lp-ece_c_lp:+.4f})")
verdict = ("naive is WORSE calibrated" if ece_n > ece_c + 1e-3 else
           "naive is NOT meaningfully worse (Δ within noise)" if abs(ece_n-ece_c) <= 1e-3
           else "censored is worse — unexpected")
emit(f"  VERDICT (overall): {verdict}")
lp_verdict = ("naive WORSE on censoring-prone cells" if ece_n_lp > ece_c_lp + 1e-3
              else "no meaningful gap even on censoring-prone cells")
emit(f"  VERDICT (low-pop): {lp_verdict}")
emit(f"  saved reliability-diagram.png")
emit("")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE C — the init cliff, exact via scipy.stats.binom.logcdf
# ══════════════════════════════════════════════════════════════════════════════
emit("── Figure C: init cliff (exact binom.logcdf) ──")
UNDERFLOW = -745.0                    # float64 log underflow (~log of tiny)
p_grid = np.logspace(-4, -1, 400)    # prevalence 0.01% .. 10%
figC, ax = plt.subplots(figsize=(8.2, 5.2))
NPOPS = [(2080, C_CENS, "Npop=2 080  (Mayotte NS-cell median — Approach 1)"),
         (20000, "#9970ab", "Npop=20 000"),
         (84660, C_NAIVE, "Npop=84 660  (subset max — Approach 2 regime)")]
for n, col, lab in NPOPS:
    lf = binom.logcdf(THRESHOLD - 1, n, p_grid)     # log P(Y <= 10), exact
    ax.plot(p_grid, lf, color=col, lw=2, label=lab)
ax.axhspan(UNDERFLOW*1.4, UNDERFLOW, color="grey", alpha=0.13)
ax.axhline(UNDERFLOW, color=C_GREY, ls=":", lw=1.2)
ax.text(1.1e-4, UNDERFLOW*1.08, "float64 underflow → logp = -inf → NUTS init fails",
        fontsize=8, color=C_GREY, va="top")
# init prevalence under the small-rate prior mean mu=-4
p_init = 1 / (1 + np.exp(4.0))
ax.axvline(p_init, color="k", ls="--", lw=1.3)
ax.text(p_init*1.05, -50, f"small-rate prior init\np₀=σ(-4)={p_init:.3f}",
        fontsize=8, va="top")
ax.set_xscale("log")
ax.set_xlabel("prevalence p at initialisation")
ax.set_ylabel("log F(c) = log P(Y ≤ 10 | Npop, p)")
ax.set_ylim(UNDERFLOW*1.35, 5)
ax.set_title("The init cliff: censored logcdf term vs prevalence\n"
             "small-rate prior keeps small-Npop NS cells finite; large Npop falls off")
ax.legend(fontsize=8, frameon=True, loc="lower left")
figC.tight_layout()
figC.savefig(BLOG_IMG / "init-cliff.png", bbox_inches="tight")
figC.savefig(OUT / "init-cliff.png", bbox_inches="tight")
plt.close(figC)
# report the exact values at the init point
for n, _, lab in NPOPS:
    emit(f"  logF(10) at p0={p_init:.3f}, Npop={n:>6}: "
         f"{binom.logcdf(THRESHOLD-1, n, p_init):.1f}"
         f"{'  → underflow' if binom.logcdf(THRESHOLD-1,n,p_init) < UNDERFLOW else '  (finite)'}")
emit(f"  saved init-cliff.png")
emit("")

(OUT / "rung1_report.txt").write_text("\n".join(report) + "\n")
emit("Wrote outputs/rung1_report.txt")
emit("DONE.")
