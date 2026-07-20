"""Diagnostics for the redacted-table figure and the threshold claim.

Answers three questions before any prose is written about them:
  1. Are the published counts rounded? (they looked like multiples of 10)
  2. What is the smallest published count? (the monolith claims "below 11 is withheld")
  3. Which Mayotte rows are actually NS, and what distinguishes the duplicate rows?
"""
import numpy as np
import pandas as pd
from data_loading_pattern import (
    load_effectifs, filter_cancers, filter_granular, WORKED_EXAMPLE_NIV2,
)

AGE_40_74 = [f"de {a} à {a+4} ans" for a in range(40, 75, 5)]

df = load_effectifs()
gran = filter_granular(filter_cancers(df))
auc = gran[gran["patho_niv2"] == WORKED_EXAMPLE_NIV2].copy()

print("=" * 72)
print("Q1 — are published counts rounded?")
v = auc["Ntop_num"].dropna()
print(f"  n published = {len(v):,}")
print(f"  multiples of 10 : {(v % 10 == 0).mean():.1%}")
print(f"  multiples of 5  : {(v % 5 == 0).mean():.1%}")
print(f"  smallest 12 distinct values: {sorted(v.unique())[:12]}")

print()
print("Q2 — the same, on the whole dataset (all pathologies)")
v2 = df["Ntop_num"].dropna()
print(f"  n published = {len(v2):,}")
print(f"  multiples of 10 : {(v2 % 10 == 0).mean():.1%}")
print(f"  smallest 12 distinct values: {sorted(v2.unique())[:12]}")

print()
print("Q3 — Npop rounded too?")
p = auc["Npop_num"].dropna()
print(f"  multiples of 10 : {(p % 10 == 0).mean():.1%}")
print(f"  smallest 8 distinct: {sorted(p.unique())[:8]}")

print()
print("=" * 72)
print("Q4 — what distinguishes duplicate (year, age, dept) rows?")
sub = auc[(auc["libelle_sexe"] == "femmes") &
          (auc["libelle_classe_age"].isin(AGE_40_74))].copy()
may = sub[sub["dept"] == "976"]
print(f"  Mayotte women 40-74 rows: {len(may)}   NS: {int(may['is_ns'].sum())}")
print(f"  distinct 'top' codes: {sorted(may['top'].dropna().unique())}")
print(f"  distinct patho_niv3 : {sorted(may['patho_niv3'].dropna().astype(str).unique())[:6]}")

print()
print("  NS count by top code:")
print(may.groupby("top")["is_ns"].agg(["size", "sum"]).to_string())

print()
print("=" * 72)
print("Q5 — a clean single-top slice for the redacted table (one year, Mayotte)")
for topcode in sorted(may["top"].dropna().unique()):
    s = may[(may["top"] == topcode) & (may["annee"] == 2022)].sort_values("libelle_classe_age")
    n_ns = int(s["is_ns"].sum())
    print(f"  top={topcode}  year=2022  rows={len(s)}  NS={n_ns}")
    if 0 < n_ns < len(s):
        print("    ↳ MIXED — good candidate for the figure")
        for _, r in s.iterrows():
            cnt = "NS" if r["is_ns"] else str(int(r["Ntop_num"]))
            print(f"      {r['libelle_classe_age']:<20} Npop={int(r['Npop_num']):>7}  Ntop={cnt}")
