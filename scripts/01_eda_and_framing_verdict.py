"""
EDA + framing verdict.
Depends on data_loading_pattern.py being in the same directory (or scripts/).
Run after confirming schema with `python data_loading_pattern.py`.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from pathlib import Path
from data_loading_pattern import (
    load_effectifs, filter_cancers, filter_psych, filter_granular,
    DROM_CODES, CANCER_TARGETS_NIV2, WORKED_EXAMPLE_NIV2
)

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

# ── LOAD ─────────────────────────────────────────────────────────────────────
# The NS/MNAR signal lives in GRANULAR cells (single age-class × single sex):
# the all-ages/all-sexes aggregate has ≈0% NS. So every figure below operates
# on filter_granular(...) rather than the aggregate rows.
df = load_effectifs()
df_c = filter_granular(filter_cancers(df))     # cancers, granular cells, no '999'
df_p = filter_granular(filter_psych(df))       # psychiatric, granular cells, no '999'

print(f"Cancer granular rows: {len(df_c)} | NS rate: {df_c['is_ns'].mean():.1%}")
print(f"Psych  granular rows: {len(df_p)} | NS rate: {df_p['is_ns'].mean():.1%}")

# Verify patho_niv2 strings matched
found = df_c["patho_niv2"].unique()
print("\nActual patho_niv2 values in cancer filter:", found)
print("Expected:", CANCER_TARGETS_NIV2)
print("Worked example:", WORKED_EXAMPLE_NIV2)

# ── FIGURE 1: NS heatmap — département × pathology ──────────────────────────
# NS rate = fraction of granular cells (age × sex × year) censored, per dept × cancer.
agg = (
    df_c
    .groupby(["dept", "patho_niv2"])["is_ns"]
    .mean()
    .reset_index()
    .pivot(index="dept", columns="patho_niv2", values="is_ns")
    .fillna(0)
)

# Sort depts: DROM at bottom, mainland sorted by total NS rate
agg["is_drom"] = agg.index.isin(DROM_CODES)
agg = agg.sort_values(["is_drom", agg.columns[0]], ascending=[True, False])

fig, ax = plt.subplots(figsize=(8, 14))
plot_data = agg.drop(columns=["is_drom"])
sns.heatmap(
    plot_data,
    ax=ax,
    cmap="YlOrRd",
    vmin=0, vmax=1,
    linewidths=0.3,
    linecolor="white",
    cbar_kws={"label": "Fraction of years censored (NS)", "shrink": 0.4},
)
ax.set_title(
    "NS censoring rate by département and cancer type\n"
    "(1.0 = always suppressed, 0.0 = always observed)",
    fontsize=12, pad=12
)
ax.set_xlabel("")
ax.set_ylabel("Département code")
ax.tick_params(axis="y", labelsize=6)
# Annotate DROM region
drom_rows = [i for i, d in enumerate(plot_data.index) if d in DROM_CODES]
if drom_rows:
    ax.axhline(min(drom_rows), color="#2166ac", lw=2, label="DROM boundary")
plt.tight_layout()
plt.savefig(OUT / "fig1_ns_heatmap_dept_x_cancer.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig1")

# ── FIGURE 2: NS rate sorted bar — worked example ───────────────────────────
# Worked example is "Autres cancers" (contains cervical; cervical is not broken
# out in this dataset). df_c is already granular, so no extra age/sex masking.
# Filename kept as ..._col_du_col.png to match the agreed deliverable list.
col_label = WORKED_EXAMPLE_NIV2
df_col = df_c[df_c["patho_niv2"] == col_label]

ns_by_dept = (
    df_col.groupby("dept")["is_ns"]
    .mean()
    .reset_index()
    .rename(columns={"is_ns": "ns_rate"})
    .sort_values("ns_rate", ascending=True)
)
ns_by_dept["is_drom"] = ns_by_dept["dept"].isin(DROM_CODES)

fig, ax = plt.subplots(figsize=(8, 10))
colors = ["#d6604d" if d else "#4393c3" for d in ns_by_dept["is_drom"]]
ax.barh(range(len(ns_by_dept)), ns_by_dept["ns_rate"], color=colors, edgecolor="white", height=0.8)
ax.set_yticks(range(len(ns_by_dept)))
ax.set_yticklabels(ns_by_dept["dept"], fontsize=7)
ax.set_xlabel("NS censoring rate (fraction of years suppressed)")
ax.set_title(f"NS rate by département — {col_label}\n(red = DROM overseas territory)")
ax.axvline(ns_by_dept["ns_rate"].mean(), color="black", lw=1, ls="--", alpha=0.5, label="Mean")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "fig2_ns_rate_sorted_col_du_col.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig2")

# ── FIGURE 3: MNAR scatter — population vs observed prevalence ───────────────
# Granular cells: observed (non-NS) vs NS-censored, by population.
obs = df_c[~df_c["is_ns"]].copy()
ns_only = df_c[df_c["is_ns"]].copy()

fig, ax = plt.subplots(figsize=(9, 6))
cancer_markers = {"Cancer du sein de la femme": "o", "Cancer colorectal": "s", col_label: "^"}
cancer_colors  = {"Cancer du sein de la femme": "#4393c3", "Cancer colorectal": "#74c476", col_label: "#fd8d3c"}

for cancer, grp in obs.groupby("patho_niv2"):
    ax.scatter(
        np.log10(grp["Npop_num"] + 1),
        grp["prev_num"],
        s=18, alpha=0.35,
        marker=cancer_markers.get(cancer, "o"),
        color=cancer_colors.get(cancer, "grey"),
        label=f"{cancer} (observed)"
    )

# NS cells: plot at y=0 with a cross marker to show their population
for cancer, grp in ns_only.groupby("patho_niv2"):
    ax.scatter(
        np.log10(grp["Npop_num"] + 1),
        np.zeros(len(grp)) - 0.05,  # below axis
        s=14, alpha=0.5,
        marker="x",
        color=cancer_colors.get(cancer, "grey"),
        label=f"{cancer} (NS — count < 11)"
    )

ax.axhline(0, color="black", lw=0.5, ls=":")
ax.set_xlabel("log₁₀(Reference population)")
ax.set_ylabel("Observed prevalence (%)")
ax.set_title("MNAR structure: NS cells cluster at small populations\n"
             "(NS cells shown at y=−0.05 — not zero patients, hidden counts)")
ax.legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.savefig(OUT / "fig3_mnar_scatter_pop_vs_prev.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig3")

# ── FRAMING VERDICT ──────────────────────────────────────────────────────────
print("\n" + "="*60)
print("FRAMING VERDICT")
print("="*60)

for cancer in CANCER_TARGETS_NIV2:
    sub = df_c[df_c["patho_niv2"] == cancer]
    drom_ns   = sub[sub["is_drom"]]["is_ns"].mean()
    inland_ns = sub[~sub["is_drom"]]["is_ns"].mean()
    print(f"\n{cancer}")
    print(f"  DROM NS rate:    {drom_ns:.1%}")
    print(f"  Mainland NS rate:{inland_ns:.1%}")
    print(f"  Ratio:           {drom_ns/inland_ns:.1f}x" if inland_ns > 0 else "  Ratio: inf")

print("\nPsychiatric NS rate (granular):", df_p["is_ns"].mean().round(4))
print(f"\n→ Lead with CENSORING BOUNDARY (C) if DROM ratio > 2x for {WORKED_EXAMPLE_NIV2!r}.")
print("  Spatial (A) is a subplot, temporal (B) is a footnote.")
