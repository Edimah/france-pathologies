"""
Task B — Model specification feasibility test for the granular "Autres cancers"
hierarchical anomaly model.

Compares two ways of avoiding the -inf-at-init underflow of the censored
Binomial logcdf term:

  Approach 1 — women-only, 40-74 age band. Predictor unchanged
               (logit p = μ + α_dept + β·t), μ ~ Normal(-4, 1).
  Approach 2 — full granular data, predictor extended with age + sex effects
               (logit p = μ + α_dept + γ_age + δ_sex + β·t).

For each: build, check initial logp finite, isolate the censoring term, and if
finite run a 50-draw feasibility sample. NO full inference.

Self-contained: sets the pytensor cxx wrapper that strips pytensor's broken
macOS '-ld64' linker flag, so the C backend compiles on this machine.
"""
import os
from pathlib import Path

# Must be set before pymc/pytensor import.
_WRAP = Path(__file__).resolve().parent / "clang++_nold64.sh"
os.environ["PYTENSOR_FLAGS"] = f"cxx={_WRAP}"

import numpy as np
import pandas as pd
import pymc as pm

from data_loading_pattern import (
    load_effectifs, filter_cancers, filter_granular, WORKED_EXAMPLE_NIV2,
)

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
CENSORING_THRESHOLD = 11
AGE_40_74 = [f"de {a} à {a+4} ans" for a in range(40, 75, 5)]   # 40-44 … 70-74

report_lines = []
def emit(s=""):
    print(s)
    report_lines.append(s)

# ── shared data ───────────────────────────────────────────────────────────────
df = load_effectifs()
auc = filter_granular(filter_cancers(df))
auc = auc[auc["patho_niv2"] == WORKED_EXAMPLE_NIV2].copy()


def build_model(sub, with_age_sex, mu_prior):
    """Return (model, cens_tensor, arrays-dict) for the given subset."""
    depts = sorted(sub["dept"].unique())
    dept_idx = sub["dept"].map({d: i for i, d in enumerate(depts)}).values
    year_idx = (sub["annee"] - sub["annee"].min()).values
    pop = sub["Npop_num"].fillna(1).values.astype(int)
    is_ns = sub["is_ns"].values
    count = sub["Ntop_num"].fillna(0).values.astype(int)

    ages = sorted(sub["libelle_classe_age"].unique())
    age_idx = sub["libelle_classe_age"].map({a: i for i, a in enumerate(ages)}).values
    sexes = sorted(sub["libelle_sexe"].unique())
    sex_idx = sub["libelle_sexe"].map({s: i for i, s in enumerate(sexes)}).values

    with pm.Model() as model:
        mu = pm.Normal("mu", mu=mu_prior[0], sigma=mu_prior[1])
        sigma_dept = pm.HalfNormal("sigma_dept", sigma=0.5)
        alpha = pm.Normal("alpha_dept", 0.0, sigma_dept, shape=len(depts))
        beta = pm.Normal("beta_time", 0.0, 0.1)
        eta = mu + alpha[dept_idx] + beta * year_idx
        if with_age_sex:
            sigma_age = pm.HalfNormal("sigma_age", sigma=0.5)
            gamma = pm.Normal("gamma_age", 0.0, sigma_age, shape=len(ages))
            delta = pm.Normal("delta_sex", 0.0, 0.5, shape=len(sexes))
            eta = eta + gamma[age_idx] + delta[sex_idx]
        p = pm.Deterministic("p", pm.math.sigmoid(eta))

        if (~is_ns).any():
            pm.Binomial("y_obs", n=pop[~is_ns], p=p[~is_ns], observed=count[~is_ns])

        cens_tensor = None
        if is_ns.any():
            y_ns = pm.Binomial.dist(n=pop[is_ns], p=p[is_ns])
            cens_tensor = pm.logcdf(y_ns, CENSORING_THRESHOLD - 1)
            pm.Potential("y_ns_censored", cens_tensor)

    info = dict(n_rows=len(sub), n_depts=len(depts), n_age=len(ages),
                n_sex=len(sexes), is_ns=is_ns, pop=pop, ns_rate=is_ns.mean())
    return model, cens_tensor, info


def test_approach(title, sub, with_age_sex, mu_prior):
    emit(title)
    if len(sub) == 0:
        emit("  Rows in model data: 0  → STOP (filter matched nothing)")
        emit("  Verdict: cannot test"); emit(); return
    model, cens_tensor, info = build_model(sub, with_age_sex, mu_prior)
    emit(f"  Rows in model data: {info['n_rows']}")
    emit(f"  NS rate: {info['ns_rate']:.1%}")
    if with_age_sex:
        emit(f"  N age levels: {info['n_age']}   N sex levels: {info['n_sex']}")
    emit(f"  Prior mu: Normal({mu_prior[0]}, {mu_prior[1]})")

    ip = model.initial_point()
    logp = float(model.compile_logp()(ip))
    emit(f"  Initial logp: {logp:.2f}  [{'finite' if np.isfinite(logp) else '-inf'}]")

    # isolate the censoring term at the initial point
    cens_finite = True
    if cens_tensor is not None:
        import pytensor
        _fn = pytensor.function(model.value_vars, cens_tensor,
                                on_unused_input="ignore")
        cens_vec = np.asarray(_fn(*[ip[v.name] for v in model.value_vars]))
        n_bad = int(np.sum(~np.isfinite(cens_vec)))
        cens_finite = n_bad == 0
        emit(f"  Censoring term finite: {'yes' if cens_finite else 'no'} "
             f"({n_bad}/{cens_vec.size} cells -inf)")
        if n_bad:
            bad_pop = info["pop"][info["is_ns"]][~np.isfinite(cens_vec)]
            emit(f"    underflow cells Npop: min={bad_pop.min()} "
                 f"max={bad_pop.max()} median={int(np.median(bad_pop))}")
            emit(f"    (these are large-pop NS cells: P(Y<=10) rounds to 0 → log=-inf)")
    else:
        emit("  Censoring term finite: n/a (no NS cells)")

    # tiny feasibility sample only if logp is usable
    if np.isfinite(logp) and cens_finite:
        try:
            idata = pm.sample(draws=50, tune=50, chains=1, cores=1,
                              progressbar=False, random_seed=0, model=model,
                              compute_convergence_checks=False)
            ndiv = int(idata.sample_stats.diverging.sum())
            has_nan = bool(np.isnan(
                idata.posterior["mu"].values).any())
            emit(f"  Tiny sample (50 draws): completed "
                 f"({ndiv} divergences, NaN={has_nan})")
            verdict = ("ready for full inference" if ndiv == 0 and not has_nan
                       else "samples but needs tuning (divergences/NaN)")
        except Exception as e:
            emit(f"  Tiny sample (50 draws): failed — {type(e).__name__}: {str(e)[:120]}")
            verdict = "needs further tuning (sampling failed)"
    else:
        emit("  Tiny sample (50 draws): skipped — non-finite logp would block NUTS init")
        verdict = "needs further tuning (prior raises p; -inf at init)"
    emit(f"  Verdict: {verdict}")
    emit()
    return verdict


emit("=" * 64)
sub1 = auc[(auc["libelle_sexe"] == "femmes") &
           (auc["libelle_classe_age"].isin(AGE_40_74))].copy()
v1 = test_approach("APPROACH 1 (women-only 40-74)", sub1,
                   with_age_sex=False, mu_prior=(-4.0, 1.0))

v2 = test_approach("APPROACH 2 (full granular + age+sex covariates)", auc,
                   with_age_sex=True, mu_prior=(-3.5, 1.0))

emit("=" * 64)
# recommendation
def ok(v): return v and v.startswith("ready")
if ok(v1) and ok(v2):
    rec = "Approach 1 — simpler, fewer parameters, and ready; keep Approach 2 in reserve."
elif ok(v1):
    rec = "Approach 1 — finite logp and clean tiny sample; Approach 2 not ready."
elif ok(v2):
    rec = "Approach 2 — only specification that samples cleanly."
else:
    rec = ("neither is turn-key — see censoring/prior notes above; the women-only "
           "subset is closest and needs only mild prior/init tuning.")
emit(f"RECOMMENDATION: {rec}")

(OUT / "model_test_report.txt").write_text("\n".join(report_lines) + "\n")
print("\nSaved outputs/model_test_report.txt")
