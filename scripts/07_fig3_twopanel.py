"""
Task C — Rebuild the MNAR scatter as a clearer two-panel figure.

Panel 1 (left):  observed prevalence cloud vs population, per cancer, with a
                 per-cancer rolling-median trend and the NS-threshold floor line.
Panel 2 (right): distribution of NS cells over population (KDE), per cancer,
                 showing NS concentrates at small populations.

prev_num is a percentage (= 100 · Ntop/Npop), so the minimum observable
prevalence at count=11 is  y = 100 · 11 / Npop = 1100 / 10**log10(Npop).

Output: outputs/fig3b_mnar_twopanel.png
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from data_loading_pattern import (
    load_effectifs, filter_cancers, filter_granular, DROM_CODES, WORKED_EXAMPLE_NIV2,
)

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)

CANCERS = ["Autres cancers", "Cancer colorectal", "Cancer du sein de la femme"]
COLORS = {"Autres cancers": "#fd8d3c",            # orange (worked example)
          "Cancer colorectal": "#74c476",          # green
          "Cancer du sein de la femme": "#4393c3"}  # blue
LABEL = {"Autres cancers": "Autres cancers",
         "Cancer colorectal": "Cancer colorectal",
         "Cancer du sein de la femme": "Cancer du sein de la femme"}
MAX_SCATTER = 20000   # subsample observed cloud per cancer for legibility

# ── data ──────────────────────────────────────────────────────────────────────
df = load_effectifs()
g = filter_granular(filter_cancers(df))
g = g[g["Npop_num"] > 0].copy()
g["logpop"] = np.log10(g["Npop_num"])

x_lo, x_hi = np.log10(50), float(g["logpop"].max())
mainland_med = float(g[~g["dept"].isin(DROM_CODES)]["logpop"].median())

fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 6))

# ── Panel 1: observed prevalence cloud ────────────────────────────────────────
obs = g[~g["is_ns"]]
for c in CANCERS:
    d = obs[obs["patho_niv2"] == c]
    dd = d.sample(min(MAX_SCATTER, len(d)), random_state=0) if len(d) > MAX_SCATTER else d
    axL.scatter(dd["logpop"], dd["prev_num"], s=8, alpha=0.15,
                color=COLORS[c], edgecolors="none", rasterized=True, label=LABEL[c])
    # rolling median trend, binned by x
    bins = np.linspace(x_lo, x_hi, 22)
    idx = np.digitize(d["logpop"], bins)
    xs, ys = [], []
    for b in range(1, len(bins)):
        m = idx == b
        if m.sum() >= 20:
            xs.append((bins[b - 1] + bins[b]) / 2)
            ys.append(d["prev_num"][m].median())
    axL.plot(xs, ys, color=COLORS[c], lw=2.2, solid_capstyle="round")

# NS threshold floor: minimum observable prevalence (count = 11)
xx = np.linspace(x_lo, x_hi, 200)
axL.plot(xx, 100 * 11 / (10 ** xx), ls="--", color="grey", lw=1.6,
         label="NS threshold floor (count=11)")

axL.set_xlim(x_lo, x_hi)
axL.set_ylim(0, min(20, float(obs["prev_num"].quantile(0.999))))
axL.set_xlabel("log₁₀(reference population)")
axL.set_ylabel("Observed prevalence (%)")
axL.set_title("Observed prevalence by population size")

# ── Panel 2: NS cell distribution ─────────────────────────────────────────────
ns = g[g["is_ns"]]
for c in CANCERS:
    d = ns[ns["patho_niv2"] == c]
    if len(d) > 5:
        sns.kdeplot(x=d["logpop"], ax=axR, fill=True, alpha=0.4,
                    color=COLORS[c], linewidth=1.3, clip=(x_lo, x_hi), label=LABEL[c])
# reference: where cells live in general (observed). NS fills sit to its LEFT,
# i.e. NS concentrates at smaller populations than the typical cell.
sns.kdeplot(x=obs["logpop"], ax=axR, color="dimgrey", lw=1.6, ls="-",
            clip=(x_lo, x_hi), label="observed cells (reference)")
axR.axvline(mainland_med, color="black", lw=1.2, ls=":",
            label=f"mainland median log₁₀(pop) = {mainland_med:.2f}")
axR.set_xlim(x_lo, x_hi)
axR.set_xlabel("log₁₀(reference population)")
axR.set_ylabel("Density of NS cells")
axR.set_title("NS cell distribution by population size\n(NS = count < 11, not zero)")

# ── shared legend outside right ───────────────────────────────────────────────
handles, labels = [], []
for ax in (axL, axR):
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in labels:
            handles.append(h); labels.append(l)
fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.99, 0.5),
           frameon=False, fontsize=9)

fig.suptitle("MNAR structure: the NS threshold makes small populations invisible",
             fontsize=14, y=1.0)
fig.text(0.5, 0.935, "Left: observed cells only. Right: where NS cells concentrate.",
         ha="center", color="grey", fontsize=10)

fig.tight_layout(rect=[0, 0, 0.86, 0.93])
out = OUT / "fig3b_mnar_twopanel.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved", out)
print(f"x-range log10(pop): {x_lo:.2f}–{x_hi:.2f} | mainland median: {mainland_med:.2f}")
print(f"observed cells: {len(obs)} | NS cells: {len(ns)}")
