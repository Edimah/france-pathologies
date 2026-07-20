"""
Pre-flight for the Rung-1 analysis: confirm the Approach-1 subset
(women 40-74, "Autres cancers", granular cells) is viable and pick the two
départements for the posterior-intervals figure (a small-N high-NS dept vs a
large-N low-NS dept). No MCMC. Public ODbL data only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from data_loading_pattern import (
    load_effectifs, filter_cancers, filter_granular, WORKED_EXAMPLE_NIV2,
    DROM_CODES,
)

AGE_40_74 = [f"de {a} à {a+4} ans" for a in range(40, 75, 5)]  # 40-44 … 70-74

df = load_effectifs()
auc = filter_granular(filter_cancers(df))
auc = auc[auc["patho_niv2"] == WORKED_EXAMPLE_NIV2].copy()
sub = auc[(auc["libelle_sexe"] == "femmes") &
          (auc["libelle_classe_age"].isin(AGE_40_74))].copy()

print("Age bands matched:", sorted(sub["libelle_classe_age"].unique()))
print(f"Subset rows: {len(sub)}   depts: {sub['dept'].nunique()}   "
      f"years: {sub['annee'].min()}-{sub['annee'].max()}")
print(f"Overall NS rate: {sub['is_ns'].mean():.3%}   "
      f"NS cells: {int(sub['is_ns'].sum())}")
print(f"Npop range: {sub['Npop_num'].min():.0f} - {sub['Npop_num'].max():.0f}")

# per-dept NS + population
by = (sub.groupby("dept")
         .agg(n_cells=("is_ns", "size"),
              ns=("is_ns", "sum"),
              med_pop=("Npop_num", "median"))
         .assign(ns_rate=lambda d: d["ns"] / d["n_cells"],
                 is_drom=lambda d: d.index.isin(DROM_CODES))
         .sort_values("ns_rate", ascending=False))
print("\nTop-8 depts by NS rate:")
print(by.head(8).to_string(float_format=lambda x: f"{x:.3f}"))
print("\nLargest-pop depts (lowest NS expected):")
print(by.sort_values("med_pop", ascending=False).head(5).to_string(
    float_format=lambda x: f"{x:.3f}"))

# candidate pick: highest-NS dept with smallest median pop vs largest-pop dept
small = by[by["ns"] > 0].sort_values(["ns_rate", "med_pop"],
                                     ascending=[False, True])
large = by.sort_values("med_pop", ascending=False)
print("\nSUGGESTED small-N/high-NS dept:", small.index[0] if len(small) else "none",
      "| large-N/low-NS dept:", large.index[0])
