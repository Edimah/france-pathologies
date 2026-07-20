"""Smoke test: does the Beta-Binomial + censored-logsumexp model mix?
Short run on the censored model only. Mirrors 09_rung1_analysis build()."""
import os
from pathlib import Path
_WRAP = Path(__file__).resolve().parent / "clang++_nold64.sh"
os.environ["PYTENSOR_FLAGS"] = f"cxx={_WRAP}"
import numpy as np, pymc as pm, pytensor.tensor as pt, arviz as az
from data_loading_pattern import (load_effectifs, filter_cancers,
                                  filter_granular, WORKED_EXAMPLE_NIV2)

THRESHOLD = 11
AGE = [f"de {a} à {a+4} ans" for a in range(40, 75, 5)]
df = load_effectifs()
auc = filter_granular(filter_cancers(df))
auc = auc[auc["patho_niv2"] == WORKED_EXAMPLE_NIV2]
sub = auc[(auc["libelle_sexe"] == "femmes") & (auc["libelle_classe_age"].isin(AGE))].reset_index(drop=True)
depts = sorted(sub["dept"].unique()); d2i = {d: i for i, d in enumerate(depts)}
di = sub["dept"].map(d2i).values
ti = (sub["annee"] - sub["annee"].min()).values.astype(float)
pop = sub["Npop_num"].fillna(1).values.astype(int)
ns = sub["is_ns"].values; cnt = sub["Ntop_num"].fillna(0).values.astype(int)
obs = ~ns

with pm.Model() as m:
    mu = pm.Normal("mu_global", -4.0, 1.0)
    sd = pm.HalfNormal("sigma_dept", 0.5)
    ar = pm.Normal("alpha_dept_raw", 0.0, 1.0, shape=len(depts))
    al = pm.Deterministic("alpha_dept", ar * sd)
    be = pm.Normal("beta_time", 0.0, 0.1)
    lk = pm.Normal("log_kappa", 3.0, 1.0)
    ka = pm.Deterministic("kappa", pt.exp(lk))
    p = pm.math.sigmoid(mu + al[di] + be * ti)
    a, b = p * ka, (1 - p) * ka
    pm.BetaBinomial("y_obs", n=pop[obs], alpha=a[obs], beta=b[obs], observed=cnt[obs])
    bb = pm.BetaBinomial.dist(n=pop[ns], alpha=a[ns], beta=b[ns])
    lps = pt.stack([pm.logp(bb, k) for k in range(THRESHOLD)])
    mx = pt.max(lps, axis=0)
    lcdf = mx + pt.log(pt.sum(pt.exp(lps - mx), axis=0))
    pm.Potential("y_ns_censored", pt.sum(lcdf))

ip = m.initial_point()
print("initial logp:", float(m.compile_logp()(ip)), flush=True)
with m:
    idata = pm.sample(draws=300, tune=500, chains=2, cores=2, target_accept=0.9,
                      random_seed=0, progressbar=False,
                      idata_kwargs={"log_likelihood": False})
s = az.summary(idata, var_names=["mu_global", "sigma_dept", "kappa", "beta_time", "alpha_dept"])
rh = s["r_hat"].astype(float); es = s["ess_bulk"].astype(float)
print(f"SMOKE: divergences={int(idata.sample_stats['diverging'].sum())} "
      f"max R-hat={rh.max():.3f} min ESS={es.min():.0f} "
      f"| #rhat>1.1={int((rh>1.1).sum())} #rhat>1.05={int((rh>1.05).sum())}/{len(rh)}",
      flush=True)
print("kappa mean:", float(idata.posterior['kappa'].mean()), flush=True)
