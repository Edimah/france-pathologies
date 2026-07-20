"""
Data loading — actual schema from effectifs_pathologies.csv
Header confirmed from CSV inspection:
  annee;patho_niv1;patho_niv2;patho_niv3;top;cla_age_5;sexe;region;dept;
  Ntop;Npop;prev;Niveau_prioritaire;libelle_classe_age;libelle_sexe;tri

Key observations:
  - Separator: semicolon (;)
  - Ntop (patient count) and prev (prevalence) are empty strings where NS
    i.e. the cell is empty, not the string "NS" — verify with: df["Ntop"].isna()
  - Npop: reference population (what was called popul in docs)
  - sexe: numeric code (1=hommes, 2=femmes, 9=tous sexes — verify)
  - libelle_sexe: human-readable ("hommes", "femmes", "ensemble" — verify exact strings)
  - dept: département code string ("01", "971", etc.)
  - top: internal pathology code (e.g. "MCV_MVA_IND")
  - tri: sort key (float)

Reproducibility:
  Source: Cnam Cartographie des pathologies, data.ameli.fr
  Licence: ODbL — https://opendatacommons.org/licenses/odbl/
  Download: https://data.ameli.fr/api/explore/v2.1/catalog/datasets/effectifs/exports/csv
            ?lang=fr&timezone=Europe%2FParis&delimiter=%3B
  Snapshot: [fill in your download date]
  SHA256: run `sha256sum data/effectifs_pathologies.csv` and record here
"""

from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path(__file__).parent.parent / "data" / "effectifs_pathologies.csv"

# Confirmed from screenshot — no renaming needed, already machine-readable
ACTUAL_COLS = [
    "annee", "patho_niv1", "patho_niv2", "patho_niv3",
    "top", "cla_age_5", "sexe", "region", "dept",
    "Ntop", "Npop", "prev",
    "Niveau_prioritaire", "libelle_classe_age", "libelle_sexe", "tri"
]

# Filter targets — verified against the real CSV (Step 1).
# NOTE: cervical cancer ("Cancer du col de l'utérus") does NOT exist in this
# dataset at any level; the Cnam Cartographie folds it into "Autres cancers",
# which is therefore the worked-example stand-in. Breast is "Cancer du sein
# de la femme" (not "Cancer du sein").
CANCER_TARGETS_NIV2 = [
    "Cancer du sein de la femme",
    "Cancer colorectal",
    "Autres cancers",
]
WORKED_EXAMPLE_NIV2 = "Autres cancers"   # contains cervical; primary worked example

# filter_psych uses .str.contains("psychiatri"); the real patho_niv1 is
# "Maladies psychiatriques" (kept here for reference only).
PSYCH_NIV1 = "Maladies psychiatriques"

DROM_CODES = {"971", "972", "973", "974", "976"}
NATIONAL_AGG_DEPT = "999"   # national aggregate row, not a real département


def load_effectifs(path=DATA_PATH):
    """
    Load effectifs_pathologies.csv and add derived columns.
    
    NS encoding: empty cell (not the string "NS").
    Ntop and prev are empty → pandas reads as NaN.
    is_ns = True where Ntop is NaN (count suppressed as < 11).
    """
    df = pd.read_csv(
        path,
        sep=";",
        low_memory=False,
        dtype={"dept": str, "region": str},  # keep leading zeros
    )

    # NS detection: empty Ntop = suppressed count
    # Verify assumption: assert no rows have Ntop == "NS" (string)
    df["is_ns"] = df["Ntop"].isna()

    # Numeric conversions
    df["Ntop_num"] = pd.to_numeric(df["Ntop"], errors="coerce")
    df["Npop_num"] = pd.to_numeric(df["Npop"], errors="coerce")
    # prev may use comma as decimal separator in some locales
    df["prev_num"] = pd.to_numeric(
        df["prev"].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

    # Territory flags
    df["is_drom"] = df["dept"].isin(DROM_CODES)

    return df


def filter_cancers(df):
    """Cancer worked-example set: breast, colorectal, 'Autres cancers'
    (the bucket containing cervical). Excludes the '999' national aggregate."""
    return df[
        df["patho_niv2"].isin(CANCER_TARGETS_NIV2)
        & (df["dept"] != NATIONAL_AGG_DEPT)
    ].copy()


def filter_psych(df):
    """Psychiatric pathologies contrast. Excludes the '999' national aggregate."""
    return df[
        df["patho_niv1"].str.contains("psychiatri", case=False, na=False)
        & (df["dept"] != NATIONAL_AGG_DEPT)
    ].copy()


def filter_granular(df):
    """Granular cells only: a single age-class AND a single sex.

    The NS/MNAR signal lives here (≈38% censored). The all-ages/all-sexes
    aggregate has ≈0% NS because pooling everyone makes counts large.
    'tous âges' / 'tous sexes' rows are dropped.
    """
    age_agg = df["libelle_classe_age"].str.lower().str.contains("tous", na=False)
    sex_agg = df["libelle_sexe"].str.lower().str.contains("tous", na=False)
    return df[~age_agg & ~sex_agg].copy()


def filter_all_ages_all_sexes(df):
    """Aggregate rows only: libelle_classe_age='tous âges', libelle_sexe='ensemble'."""
    # Verify exact strings with: df["libelle_sexe"].unique()
    return df[
        (df["libelle_classe_age"].str.lower().str.contains("tous", na=False)) &
        (df["libelle_sexe"].str.lower().str.contains("ensemble|tous", na=False))
    ].copy()


if __name__ == "__main__":
    df = load_effectifs()
    print("Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nDtypes:\n", df.dtypes)
    print("\nNS rate overall:", df["is_ns"].mean().round(4))
    print("\nUnique patho_niv1:\n", sorted(df["patho_niv1"].dropna().unique()))
    print("\nUnique libelle_sexe:", df["libelle_sexe"].unique())
    print("\nUnique libelle_classe_age (sample):", df["libelle_classe_age"].unique()[:8])
    print("\nYear range:", df["annee"].min(), "–", df["annee"].max())
    print("Dept count:", df["dept"].nunique())
    
    # Check NS encoding assumption
    ntop_strings = df["Ntop"].dropna().astype(str).unique()
    print("\nSample Ntop non-null values:", ntop_strings[:5])
    print("Any 'NS' string present:", any("NS" in str(v).upper() for v in ntop_strings))
