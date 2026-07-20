"""
Blog series figures — all nine, in the Sage & Plum identity.

Reads the SAVED traces (outputs/trace_censored.pkl, trace_naive.pkl); it does not
refit, so PyMC/PyTensor are never imported and the clang++ workaround is not
needed here.

Every figure is written to BOTH outputs/ and the blog assets directory.
Numbers printed at the end are the ones that belong in the captions.

  Post A  redacted-table.png          ns-threshold-floor.png
  Post B  ns-rate-map.png
  Post C  shrinkage-dotplot.png       censoring-numberline.png
  Post D  mayotte-bars.png            posterior-intervals.png   reliability-diagram.png
  Post E  init-cliff.png

Data: Cnam Cartographie des pathologies, data.ameli.fr, ODbL.
"""
import os
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from scipy.stats import binom, betabinom

from blog_style import (
    apply_style, CMAP_SEQ,
    SAGE, PLUM, OCHRE, INK, MUTED, LINEN, SURFACE,
)
from data_loading_pattern import (
    load_effectifs, filter_cancers, filter_granular,
    DROM_CODES, WORKED_EXAMPLE_NIV2,
)

apply_style()

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
BLOG = Path(os.environ.get("BLOG_IMG", "../website/assets/img")).expanduser()
BLOG.mkdir(parents=True, exist_ok=True)

THRESHOLD = 11
AGE_40_74 = [f"de {a} à {a+4} ans" for a in range(40, 75, 5)]
SEED = 42
rng = np.random.default_rng(SEED)

notes = []
def note(s=""):
    print(s, flush=True); notes.append(s)


def save(fig, name):
    fig.savefig(BLOG / name, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    note(f"  saved {name}")


# ══════════════════════════════════════════════════════════════════════════════
# data
# ══════════════════════════════════════════════════════════════════════════════
CACHE = OUT / "auc_cache.pkl"        # pickle, not parquet: no pyarrow in this venv
if CACHE.exists():
    note(f"loading cached subset ({CACHE.name}) …")
    auc_all = pd.read_pickle(CACHE)
else:
    note("loading data (850 MB CSV — first run only, then cached) …")
    df = load_effectifs()
    gran = filter_granular(filter_cancers(df))
    auc_all = gran[gran["patho_niv2"] == WORKED_EXAMPLE_NIV2].copy()
    auc_all.to_pickle(CACHE)
    note(f"  cached to {CACHE.name}")

sub = auc_all[(auc_all["libelle_sexe"] == "femmes") &
              (auc_all["libelle_classe_age"].isin(AGE_40_74))].copy().reset_index(drop=True)

depts = sorted(sub["dept"].unique())
d2i = {d: i for i, d in enumerate(depts)}
N_DEPTS = len(depts)
dept_idx = sub["dept"].map(d2i).values
year0 = int(sub["annee"].min())
year_idx = (sub["annee"] - year0).values.astype(float)
pop = sub["Npop_num"].fillna(1).values.astype(int)
is_ns = sub["is_ns"].values
count = sub["Ntop_num"].fillna(0).values.astype(int)
years = np.arange(year0, int(sub["annee"].max()) + 1)

note(f"  rows={len(sub)}  depts={N_DEPTS}  years={year0}-{years[-1]}")
note(f"  NS cells={int(is_ns.sum())}  NS rate={is_ns.mean():.3%}")
note(f"  NS concentration: {sub.loc[is_ns,'dept'].value_counts().head(3).to_dict()}")
note("")

with open(OUT / "trace_censored.pkl", "rb") as fh:
    idata_c = pickle.load(fh)
with open(OUT / "trace_naive.pkl", "rb") as fh:
    idata_n = pickle.load(fh)


def post_logit(idata, di, ti, thin=None):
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
    eta, _ = post_logit(idata, di, ti, thin)
    return 1.0 / (1.0 + np.exp(-eta))


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — redacted table  (Post A, accessible)
# ══════════════════════════════════════════════════════════════════════════════
note("── Figure 1: redacted table ──")
# One pathology code, one département, one year, all seven age bands: the count
# falls as the band thins and then stops being published altogether. Chosen by
# scripts/11_diagnose_table.py as the only mixed (published + withheld) slice.
TBL_TOP, TBL_YEAR, TBL_DEPT = "CAN_AUT_SUR", 2022, "976"
tbl = sub[(sub["dept"] == TBL_DEPT) & (sub["annee"] == TBL_YEAR) &
          (sub["top"] == TBL_TOP)].sort_values("libelle_classe_age")
assert tbl["is_ns"].sum() > 0, "table slice must contain withheld rows"

rows = []
for _, r in tbl.iterrows():
    age = r["libelle_classe_age"].replace("de ", "").replace(" ans", "")
    rows.append((str(int(r["annee"])), age, f"{int(r['Npop_num']):,}".replace(",", " "),
                 None if r["is_ns"] else f"{int(r['Ntop_num'])}"))

fig1, ax = plt.subplots(figsize=(8.6, 0.52 * len(rows) + 1.9))
ax.set_axis_off()
xs = [0.03, 0.20, 0.46, 0.76]
headers = ["year", "age band", "women in band", "women with a cancer"]
top = len(rows)

for x, h in zip(xs, headers):
    ax.text(x, top + 0.55, h, fontsize=9.5, color=MUTED, va="center")
ax.plot([0.01, 0.99], [top + 0.22, top + 0.22], color=MUTED, lw=0.9)

for i, (yr, age, npop, cnt) in enumerate(rows):
    y = top - i - 0.5
    if i % 2 == 0:
        ax.add_patch(mpatches.Rectangle((0.01, y - 0.42), 0.98, 0.84,
                                        color=LINEN, alpha=0.55, zorder=0))
    ax.text(xs[0], y, yr, fontsize=10, va="center", color=INK)
    ax.text(xs[1], y, age, fontsize=10, va="center", color=INK)
    ax.text(xs[2], y, npop, fontsize=10, va="center", color=INK)
    if cnt is None:
        ax.add_patch(mpatches.FancyBboxPatch(
            (xs[3], y - 0.27), 0.135, 0.54,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=OCHRE, edgecolor="none", zorder=2))
        ax.text(xs[3] + 0.067, y, "NS", fontsize=10, va="center", ha="center",
                color=SURFACE, fontweight="bold", zorder=3)
    else:
        ax.text(xs[3] + 0.067, y, cnt, fontsize=10, va="center", ha="center", color=INK)

ax.set_xlim(0, 1); ax.set_ylim(-1.35, top + 1.15)
ax.text(0.01, -0.52,
        "NS  =  the count was too small to publish.  Not zero, not missing.",
        fontsize=9.5, color=OCHRE, va="center")
ax.text(0.01, -1.02,
        "published counts are rounded to the nearest ten — so 10 is the smallest one that appears",
        fontsize=8.5, color=MUTED, va="center")
fig1.suptitle(f"Mayotte, women, «Autres cancers» under surveillance, {TBL_YEAR}\n"
              "the three thinnest age bands carry no count at all",
              fontsize=11.5, y=1.02, color=INK)
save(fig1, "redacted-table.png")
note(f"  rows shown: {len(rows)}, of which NS: {sum(1 for r in rows if r[3] is None)}")
note("")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — the threshold floor  (Post A, technical)
# ══════════════════════════════════════════════════════════════════════════════
note("── Figure 2: what predicts a blank — size, or count? ──")
# The claim under test: suppression tracks the expected COUNT, not the size of
# the population. Tested directly — share of cells withheld across deciles of
# each. A reference rate per (year, code, age band, sex) is pooled nationally
# from the published cells, and expected count = population x that rate.
g = auc_all[auc_all["Npop_num"] > 0].copy()
keys = ["annee", "top", "libelle_classe_age", "libelle_sexe"]
pub = g[~g["is_ns"]]
ref = (pub.groupby(keys)[["Ntop_num", "Npop_num"]].sum()
          .assign(p_ref=lambda t: t["Ntop_num"] / t["Npop_num"])["p_ref"])
g = g.join(ref, on=keys)
g = g[g["p_ref"].notna()].copy()
g["expected"] = g["Npop_num"] * g["p_ref"]

def ns_share_by(col, nb=10):
    q = pd.qcut(g[col], nb, labels=False, duplicates="drop")
    d = g.groupby(q).agg(share=("is_ns", "mean"), mid=(col, "median"))
    return d

by_pop = ns_share_by("Npop_num")
by_exp = ns_share_by("expected")

fig2, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 4.7), sharey=True)
a1.plot(range(len(by_pop)), by_pop["share"] * 100, "-o", color=MUTED, lw=2, ms=6)
a1.set_title("by size of the population")
a1.set_xlabel("population, tenths from smallest to largest")
a1.set_ylabel("share of cells withheld (%)")

a2.plot(range(len(by_exp)), by_exp["share"] * 100, "-o", color=OCHRE, lw=2, ms=6)
a2.set_title("by expected number of cases")
a2.set_xlabel("expected count, tenths from smallest to largest")

for ax, d in ((a1, by_pop), (a2, by_exp)):
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels([str(i + 1) for i in range(len(d))])
    ax.grid(axis="y", lw=0.8)
    ax.set_axisbelow(True)
fig2.suptitle("A blank tracks the count, not the size of the population",
              fontsize=12.5, y=1.02, color=INK)
fig2.text(0.0, -0.06, "all «Autres cancers» cells — every age band, both sexes",
          fontsize=8.5, color=MUTED)
fig2.tight_layout()
save(fig2, "ns-threshold-floor.png")
note(f"  withheld share, smallest→largest population decile: "
     f"{by_pop['share'].iloc[0]:.1%} → {by_pop['share'].iloc[-1]:.1%}")
note(f"  withheld share, smallest→largest expected-count decile: "
     f"{by_exp['share'].iloc[0]:.1%} → {by_exp['share'].iloc[-1]:.1%}")
note(f"  cells used: {len(g):,}   overall withheld: {g['is_ns'].mean():.1%}")
note("")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — NS rate choropleth  (Post B)
# ══════════════════════════════════════════════════════════════════════════════
note("── Figure 3: NS rate map ──")
import geopandas as gpd
DROM_ORDER = ["971", "972", "973", "974", "976"]
DROM_NAME = {"971": "Guadeloupe", "972": "Martinique", "973": "Guyane",
             "974": "La Réunion", "976": "Mayotte"}
ns_rate = auc_all.groupby("dept")["is_ns"].mean()

gdf = gpd.read_file(Path("data/departements.geojson"))
def _unwrap(c):
    if isinstance(c, str):
        return c
    try:
        return str(c[0])
    except (TypeError, IndexError):
        return str(c)
gdf["code"] = gdf["dep_code"].apply(_unwrap)
gdf = gdf[gdf["code"].isin(ns_rate.index)].copy()
gdf["ns_rate"] = gdf["code"].map(ns_rate)
mainland = gdf[~gdf["code"].isin(DROM_CODES)].to_crs(epsg=2154)
norm = mcolors.Normalize(vmin=0.0, vmax=float(ns_rate.max()))

fig3 = plt.figure(figsize=(9.5, 11.0))
gs = fig3.add_gridspec(2, 5, height_ratios=[4.2, 1.0], hspace=0.06, wspace=0.16,
                       left=0.03, right=0.86, top=0.92, bottom=0.05)
axm = fig3.add_subplot(gs[0, :])
mainland.plot(column="ns_rate", cmap=CMAP_SEQ, norm=norm, ax=axm,
              edgecolor=SURFACE, linewidth=0.35,
              missing_kwds={"color": LINEN})
axm.set_axis_off()
axm.set_title("mainland France", fontsize=10, color=MUTED, pad=2)

for i, dcode in enumerate(DROM_ORDER):
    axd = fig3.add_subplot(gs[1, i])
    gg = gdf[gdf["code"] == dcode]
    gg.plot(column="ns_rate", cmap=CMAP_SEQ, norm=norm, ax=axd,
            edgecolor=SURFACE, linewidth=0.35)
    axd.set_axis_off()
    lat = gg.geometry.representative_point().y.mean()
    axd.set_aspect(1.0 / np.cos(np.radians(lat)))
    axd.set_title(f"{DROM_NAME[dcode]}\n{ns_rate[dcode]:.0%} withheld",
                  fontsize=8.5, color=INK, pad=3)

# name the mainland départements the captions refer to, so they can be found
for code in ["48", "23", "90"]:
    row = mainland[mainland["code"] == code]
    if len(row):
        c = row.geometry.representative_point().iloc[0]
        axm.annotate(f"{code} · {ns_rate[code]:.0%}", (c.x, c.y),
                     xytext=(14, 10), textcoords="offset points",
                     fontsize=8, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))

sm = ScalarMappable(norm=norm, cmap=CMAP_SEQ); sm.set_array([])
cax = fig3.add_axes([0.885, 0.22, 0.020, 0.50])
cb = fig3.colorbar(sm, cax=cax)
cb.set_label("share of cells withheld", fontsize=9.5, color=INK)
cb.set_ticks(np.arange(0, float(ns_rate.max()) + 0.01, 0.1))
cb.ax.set_yticklabels([f"{t:.0%}" for t in cb.get_ticks()])
cb.outline.set_visible(False)
fig3.suptitle("Where the blanks cluster — «Autres cancers»", fontsize=13, y=0.975, color=INK)
fig3.text(0.5, 0.947, "all cells: every age band, both sexes — 12.1% withheld nationally",
          ha="center", fontsize=9, color=MUTED)
save(fig3, "ns-rate-map.png")
top5 = ns_rate.sort_values(ascending=False).head(5)
note("  highest NS rate: " + ", ".join(f"{d}={v:.1%}" for d, v in top5.items()))
note(f"  national NS rate (this pathology, granular): {auc_all['is_ns'].mean():.1%}")
note("")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — shrinkage  (Post C, accessible)
# ══════════════════════════════════════════════════════════════════════════════
note("── Figure 4: shrinkage dot-plot ──")
raw = (sub[~is_ns].groupby("dept")
       .apply(lambda x: 100 * x["Ntop_num"].sum() / x["Npop_num"].sum(),
              include_groups=False))
ti_all = (years - year0).astype(float)
post_mean = {}
for dcode in depts:
    di = np.full(len(years), d2i[dcode])
    post_mean[dcode] = float(np.median(post_p(idata_c, di, ti_all))) * 100
post_mean = pd.Series(post_mean)
common = [d for d in depts if d in raw.index and np.isfinite(raw[d])]
national = float(np.median(post_p(
    idata_c, np.array([d2i[d] for d in common]), np.zeros(len(common))))) * 100

fig4, ax = plt.subplots(figsize=(7.4, 7.2))
for d in common:
    r, p = raw[d], post_mean[d]
    ax.plot([0, 1], [r, p], color=MUTED, lw=0.7, alpha=0.45, zorder=1)
ax.scatter(np.zeros(len(common)), [raw[d] for d in common], s=26, color=MUTED,
           alpha=0.75, zorder=3, label="each département on its own data")
ax.scatter(np.ones(len(common)), [post_mean[d] for d in common], s=26, color=SAGE,
           alpha=0.9, zorder=3, label="after partial pooling")
ax.axhline(national, color=OCHRE, ls="--", lw=1.5, zorder=2)
ax.text(1.06, national, "national level\n(used as prior, not as verdict)",
        fontsize=9, color=OCHRE, va="center")

# highlight a few territories in INK, not in a series colour: sage and plum are
# reserved for the two model fits throughout the series and must not double as
# a "this one is interesting" marker.
for d, dy in [("976", 0.0), ("973", 0.0), ("59", -0.055)]:
    if d in common:
        ax.plot([0, 1], [raw[d], post_mean[d]], color=INK, lw=1.7, zorder=4)
        ax.text(-0.05, raw[d] + dy, d, fontsize=9, color=INK, ha="right", va="center")

ax.set_xlim(-0.22, 1.62); ax.set_xticks([0, 1])
ax.set_xticklabels(["on its own", "with the others"])
ax.set_ylabel("prevalence (%)")
ax.set_title("Partial pooling pulls thin territories toward the national level —\n"
             "by an amount that depends on how much local data there is")
ax.legend(loc="upper left")
ax.spines["bottom"].set_visible(False)
save(fig4, "shrinkage-dotplot.png")
moves = pd.Series({d: post_mean[d] - raw[d] for d in common})
note(f"  national level = {national:.3f}%")
note(f"  largest pull: " + ", ".join(
    f"{d} {raw[d]:.2f}→{post_mean[d]:.2f}%" for d in moves.abs().nlargest(3).index))
note("")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — the number line  (Post C, accessible)
# ══════════════════════════════════════════════════════════════════════════════
note("── Figure 5: censoring number line ──")
fig5, (axA, axB) = plt.subplots(2, 1, figsize=(8.8, 3.9), sharex=True)
for ax in (axA, axB):
    ax.set_ylim(-1, 1); ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(-1.2, 26)
    ax.set_xticks(range(0, 26, 5))
    ax.axhline(0, color=MUTED, lw=1.0)

axA.scatter([20], [0], s=95, color=SAGE, zorder=4)
axA.annotate("the count is published as 20", (20, 0), (20, 0.62), fontsize=10,
             color=SAGE, ha="center",
             arrowprops=dict(arrowstyle="-", color=SAGE, lw=1.2))
axA.set_title("a published cell — one value", loc="left", color=INK)

axB.add_patch(mpatches.Rectangle((0, -0.30), 10, 0.60, facecolor=OCHRE,
                                 alpha=0.30, edgecolor=OCHRE, lw=1.3, zorder=2))
for k in range(0, 11):
    axB.scatter([k], [0], s=34, facecolor=SURFACE, edgecolor=OCHRE, lw=1.1, zorder=4)
axB.annotate("somewhere in here — every value still possible", (5, 0), (5, 0.66),
             fontsize=10, color=OCHRE, ha="center",
             arrowprops=dict(arrowstyle="-", color=OCHRE, lw=1.2))
axB.set_title("a withheld cell — eleven values, none of them ruled out",
              loc="left", color=INK)
axB.set_xlabel("count of women with a cancer in the cell")
fig5.tight_layout()
save(fig5, "censoring-numberline.png")
note("")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURES 6 & 7 — Mayotte correction  (Post D)
# ══════════════════════════════════════════════════════════════════════════════
note("── Figures 6 & 7: the correction ──")
PANELS = [("976", "Mayotte (976)"), ("59", "Nord (59)")]
ti = (years - year0).astype(float)

vals = {}
for dcode, _ in PANELS:
    di = np.full(len(years), d2i[dcode])
    vals[dcode] = {
        "cens": float(np.median(post_p(idata_c, di, ti))) * 100,
        "naive": float(np.median(post_p(idata_n, di, ti))) * 100,
        "ns": int(sub[sub["dept"] == dcode]["is_ns"].sum()),
        "nsrate": float(sub[sub["dept"] == dcode]["is_ns"].mean()),
    }

fig6, ax = plt.subplots(figsize=(7.6, 4.9))
x = np.arange(2); w = 0.30
nv = [vals[d]["naive"] for d, _ in PANELS]
cv = [vals[d]["cens"] for d, _ in PANELS]
ax.bar(x - w/2 - 0.012, nv, w, color=PLUM, label="blanks filled in at the cap")
ax.bar(x + w/2 + 0.012, cv, w, color=SAGE, label="blanks kept as a range")
for xi, (a, b) in zip(x, zip(nv, cv)):
    ax.text(xi - w/2 - 0.012, a, f"{a:.2f}%", ha="center", va="bottom", fontsize=10, color=INK)
    ax.text(xi + w/2 + 0.012, b, f"{b:.2f}%", ha="center", va="bottom", fontsize=10, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([f"{lab}\n{vals[d]['nsrate']:.0%} of cells withheld"
                    for d, lab in PANELS])
ax.set_ylabel("estimated prevalence (%)")
ax.set_ylim(0, max(nv + cv) * 1.30)
ax.set_title("Where cells are withheld the estimate moves; where none are, nothing moves")
ax.text(0.0, -0.20, "the worked example only — women 40 to 74",
        transform=ax.transAxes, fontsize=8.5, color=MUTED)
ax.legend(loc="upper right")
save(fig6, "mayotte-bars.png")
delta = (vals["976"]["naive"] - vals["976"]["cens"]) / vals["976"]["naive"]
note(f"  Mayotte: naive={vals['976']['naive']:.3f}%  censored={vals['976']['cens']:.3f}%  "
     f"→ {delta:.1%} downward correction  ({vals['976']['ns']} NS cells, "
     f"{vals['976']['nsrate']:.0%})")
note(f"  Nord:    naive={vals['59']['naive']:.3f}%  censored={vals['59']['cens']:.3f}%  "
     f"({vals['59']['ns']} NS cells)")

fig7, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
for ax, (dcode, lab) in zip(axes, PANELS):
    di = np.full(len(years), d2i[dcode])
    # One band is filled and the other outlined: where the two coincide (Nord)
    # two translucent fills would blend into a third colour and read as a third
    # series.
    for idata, col, name, filled in [
            (idata_c, SAGE, "blanks kept as a range", True),
            (idata_n, PLUM, "blanks filled in at the cap", False)]:
        ps = post_p(idata, di, ti) * 100
        med = np.median(ps, 0)
        lo, hi = np.percentile(ps, [3, 97], 0)
        if filled:
            ax.fill_between(years, lo, hi, color=col, alpha=0.22, lw=0)
        else:
            ax.plot(years, lo, color=col, lw=1.1, ls=(0, (4, 2)))
            ax.plot(years, hi, color=col, lw=1.1, ls=(0, (4, 2)))
        ax.plot(years, med, color=col, lw=2, label=name)
    dd = sub[(sub["dept"] == dcode) & (~is_ns)]
    emp = (dd.groupby("annee")
             .apply(lambda gg: 100 * gg["Ntop_num"].sum() / gg["Npop_num"].sum(),
                    include_groups=False)
             .reindex(years))
    ax.scatter(years, emp.values, s=24, color=MUTED, zorder=5,
               label="average of the published cells alone")
    ax.set_title(f"{lab} — {vals[dcode]['ns']} cells withheld")
    ax.set_xlabel("year"); ax.set_ylabel("prevalence (%)")
    ax.margins(y=0.22)
axes[0].legend(loc="lower right", fontsize=8.5)
fig7.tight_layout()
save(fig7, "posterior-intervals.png")
w_c = np.diff(np.percentile(post_p(idata_c, np.full(len(years), d2i["976"]), ti) * 100,
                            [3, 97], 0), axis=0).mean()
w_n = np.diff(np.percentile(post_p(idata_n, np.full(len(years), d2i["976"]), ti) * 100,
                            [3, 97], 0), axis=0).mean()
note(f"  Mayotte 94% band width: censored={w_c:.3f}pp  naive={w_n:.3f}pp "
     f"(ratio {w_c/w_n:.2f}×)")
note("")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 8 — reliability  (Post D, technical)
# ══════════════════════════════════════════════════════════════════════════════
note("── Figure 8: reliability diagram ──")
SHIFT, ANOM_FRAC, R_REP, SCORE_DRAWS = 1.5, 0.30, 4, 250
p_base = np.where(is_ns, 5.5 / np.maximum(pop, 1), count / np.maximum(pop, 1))
pc = np.clip(p_base, 1e-9, 1 - 1e-9)
logit_base = np.log(pc / (1 - pc))
eta_c, kap_c = post_logit(idata_c, dept_idx, year_idx, thin=SCORE_DRAWS)
eta_n, kap_n = post_logit(idata_n, dept_idx, year_idx, thin=SCORE_DRAWS)


def pred_density(eta, kap, delta, y_eval, ns_eval):
    p = 1.0 / (1.0 + np.exp(-(eta + delta)))
    a = p * kap[:, None]; b = (1.0 - p) * kap[:, None]
    d_obs = betabinom.pmf(y_eval[None, :], pop[None, :], a, b)
    d_ns = betabinom.cdf(THRESHOLD - 1, pop[None, :], a, b)
    return np.where(ns_eval[None, :], d_ns, d_obs).mean(0)


def score(eta, kap, y_eval, ns_eval):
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
            conf.append(scores[mk].mean()); frac.append(labels[mk].mean()); size.append(mk.sum())
        else:
            conf.append((lo + hi) / 2); frac.append(np.nan); size.append(0)
    conf, frac, size = map(np.array, (conf, frac, size))
    return np.nansum(size / size.sum() * np.abs(frac - conf)), conf, frac, size


sc_c, sc_n, lab_all, low_pop = [], [], [], []
pop_med = np.median(pop)
for _ in range(R_REP):
    label = rng.random(len(sub)) < ANOM_FRAC
    sign = rng.choice([-1.0, 1.0], len(sub))
    p_true = 1.0 / (1.0 + np.exp(-(logit_base + label * sign * SHIFT)))
    y_eval = rng.binomial(pop, p_true)
    ns_eval = y_eval < THRESHOLD
    sc_c.append(score(eta_c, kap_c, y_eval, ns_eval))
    sc_n.append(score(eta_n, kap_n, y_eval, ns_eval))
    lab_all.append(label); low_pop.append(pop < pop_med)
sc_c = np.concatenate(sc_c); sc_n = np.concatenate(sc_n)
lab_all = np.concatenate(lab_all).astype(float); low_pop = np.concatenate(low_pop)


def auc_of(scores, labels):
    order = np.argsort(scores)
    r = np.empty_like(order, dtype=float); r[order] = np.arange(len(scores))
    n1 = labels.sum(); n0 = len(labels) - n1
    return (r[labels == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)


auc_c, auc_n = auc_of(sc_c, lab_all), auc_of(sc_n, lab_all)
ece_c, conf_c, frac_c, size_c = ece_and_bins(sc_c, lab_all)
ece_n, conf_n, frac_n, size_n = ece_and_bins(sc_n, lab_all)
ece_c_lp, *_ = ece_and_bins(sc_c[low_pop], lab_all[low_pop])
ece_n_lp, *_ = ece_and_bins(sc_n[low_pop], lab_all[low_pop])

fig8, (axL, axR) = plt.subplots(1, 2, figsize=(11.4, 4.9))
axL.plot([0, 1], [0, 1], "--", color=MUTED, lw=1.2, label="perfect calibration")
for conf, frac, size, col, name, e in [
        (conf_n, frac_n, size_n, PLUM, "blanks filled in at the cap", ece_n),
        (conf_c, frac_c, size_c, SAGE, "blanks kept as a range", ece_c)]:
    ok = size > 0
    axL.plot(conf[ok], frac[ok], "-o", color=col, lw=1.9, ms=5.5,
             label=f"{name}  (ECE {e:.3f})")
axL.set_xlabel("score given to the cell")
axL.set_ylabel("share that really were anomalous")
axL.set_title("The two curves lie on top of each other")
axL.set_xlim(0, 1); axL.set_ylim(0, 1)
axL.legend(loc="upper left")

xb = np.arange(2); wb = 0.30
axR.bar(xb - wb/2 - 0.012, [ece_n, ece_n_lp], wb, color=PLUM)
axR.bar(xb + wb/2 + 0.012, [ece_c, ece_c_lp], wb, color=SAGE)
for xi, (a, b) in zip(xb, [(ece_n, ece_c), (ece_n_lp, ece_c_lp)]):
    axR.text(xi - wb/2 - 0.012, a, f"{a:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
    axR.text(xi + wb/2 + 0.012, b, f"{b:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
axR.set_xticks(xb)
axR.set_xticklabels(["all cells", "thin cells\n(where blanks occur)"])
axR.set_ylabel("expected calibration error")
axR.set_title("and the summary numbers agree")
save(fig8, "reliability-diagram.png")
note(f"  synthetic anomaly prevalence={lab_all.mean():.1%}  eval cells={len(lab_all):,}")
note(f"  AUC: censored={auc_c:.4f}  naive={auc_n:.4f}")
note(f"  ECE all cells: censored={ece_c:.4f}  naive={ece_n:.4f}  (Δ={ece_n-ece_c:+.4f})")
note(f"  ECE thin cells: censored={ece_c_lp:.4f}  naive={ece_n_lp:.4f}  "
     f"(Δ={ece_n_lp-ece_c_lp:+.4f})")
note("")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 9 — the init cliff  (Post E)
# ══════════════════════════════════════════════════════════════════════════════
note("── Figure 9: init cliff ──")
UNDERFLOW = -745.0
p_grid = np.logspace(-4, -1, 400)
fig9, ax = plt.subplots(figsize=(8.4, 5.2))
# Three population sizes are an ordered magnitude, not two competing models, so
# they take steps of the sequential ramp. Sage and plum stay reserved for the two
# fits and ochre for suppression, right across the series.
NPOPS = [(2080, CMAP_SEQ(0.42), "2 080 women  (typical withheld cell here)"),
         (20000, CMAP_SEQ(0.68), "20 000 women"),
         (84660, CMAP_SEQ(0.97), "84 660 women  (largest cell in the subset)")]
for n, col, lab in NPOPS:
    ax.plot(p_grid, binom.logcdf(THRESHOLD - 1, n, p_grid), color=col, lw=2, label=lab)
ax.axhspan(UNDERFLOW * 1.4, UNDERFLOW, color=LINEN, alpha=0.9, zorder=0)
ax.axhline(UNDERFLOW, color=MUTED, ls=":", lw=1.2)
ax.text(1.1e-4, UNDERFLOW * 1.06,
        "below this line the number is too small for the computer to hold —\n"
        "the sampler has nowhere to start", fontsize=8.5, color=MUTED, va="top")
p_init = 1 / (1 + np.exp(4.0))
ax.axvline(p_init, color=INK, ls="--", lw=1.3)
ax.text(p_init * 0.92, -300, f"where we start\nthe sampler\np₀ = {p_init:.3f}",
        fontsize=8.5, va="top", ha="right", color=INK)
ax.set_xscale("log")
ax.set_xlabel("prevalence assumed at the start")
ax.set_ylabel("log P(count ≤ 10)")
ax.set_ylim(UNDERFLOW * 1.35, 5)
ax.set_title("The cliff at initialisation")
ax.legend(loc="lower left")
save(fig9, "init-cliff.png")
for n, _, lab in NPOPS:
    v = binom.logcdf(THRESHOLD - 1, n, p_init)
    note(f"  Npop={n:>6}: log P(count≤10) at p₀ = {v:.1f}"
         f"{'  → underflow' if v < UNDERFLOW else '  (finite)'}")
note("")

(OUT / "blog_figures_report.txt").write_text("\n".join(notes) + "\n")
note("Wrote outputs/blog_figures_report.txt")
note("DONE.")
