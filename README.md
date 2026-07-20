# france-pathologies

French health data withholds any count below 11. This repository works out what that does to an estimate, and whether a standard calibration check notices.

The data is the Cnam Cartographie des pathologies, published on data.ameli.fr under ODbL. The worked example is women aged 40 to 74, pathology group "Autres cancers", at département level. Cervical cancer is not broken out in this dataset; Cnam folds it into that group.

It supports a five-post series at https://edimah.github.io/blog/.

## Result

Withheld cells are not spread evenly. Across expected-count deciles the withheld share runs from 92.6 per cent to 0. Across population deciles it runs only from 13.1 per cent to 0.8, and not in order. Suppression tracks the count, not the size of the population.

Two fits of one hierarchical model differ in a single line. One fills each withheld cell in at the cap of 10. The other keeps it as a range and contributes the left tail of the count distribution. In Mayotte, where 32 per cent of cells are withheld, the estimate moves from 1.252 to 1.042 per cent. In Nord, where none are, it does not move.

A global calibration check does not register this. Expected calibration error is 0.044 for both fits, and detection performance is the same. The correction is real and local. The average is taken over about a hundred départements that carry no withheld cells.

Note a limit. Every published count is rounded to the nearest ten, so an observed count is only known to within five. The model does not carry that second layer of censoring.

## Data

Not tracked. The CSV is 851 MB. Download it to `data/effectifs_pathologies.csv`:

    https://data.ameli.fr/api/explore/v2.1/catalog/datasets/effectifs/exports/csv?lang=fr&timezone=Europe%2FParis&use_labels=true&delimiter=%3B

Département geometry goes in `data/departements.geojson`, from OpenDataSoft georef-france-departement. The simplified gregoiredavid file omits the DROM and cannot be used.

Withheld cells are empty in the CSV, not the string "NS". Full notes in `00_sourcing_notes.md`.

## Setup

    python3 -m venv .venv
    .venv/bin/pip install pymc arviz pandas numpy scipy matplotlib seaborn geopandas

Run everything from the project root:

    PYTHONPATH=scripts .venv/bin/python scripts/10_blog_figures.py

On macOS 15 and later, PyTensor appends a linker flag that clang rejects. `scripts/clang++_nold64.sh` strips it. Any script that fits a model sets this itself; you do not need to.

## Scripts

`data_loading_pattern.py` loads the CSV and flags withheld cells. Start here.

`blog_style.py` holds the Sage and Plum palette. It is the only place a colour is defined.

`01_eda_and_framing_verdict.py` explores the data and tests the framing.
`02_hierarchical_bayes.py` first hierarchical model.
`03_neural_foil.py` an autoencoder comparison, abandoned. Kept for the record.
`05_choropleth_ns_rate.py` map of withheld share by département.
`06_model_spec_test.py` compares two ways of avoiding an infinite log-probability at initialisation.
`07_fig3_twopanel.py` and `08_fig3c_stratum.py` earlier figures on population and suppression.
`09a_preflight.py` checks the subset is viable. `09b_smoke.py` checks the model mixes.
`09_rung1_analysis.py` fits both models and writes the traces. About four minutes each, four chains.
`10_blog_figures.py` builds all nine published figures. Reads the saved traces, does not refit.
`11_diagnose_table.py` answers whether counts are rounded and finds a usable table slice.

Set `BLOG_IMG` to have the figures written somewhere other than the default website path.

## Outputs

Not tracked, except the text reports. `blog_figures_report.txt` and `rung1_report.txt` record the numbers behind the published figures and should agree with each other.

The first run of `10_blog_figures.py` caches its subset to `outputs/auc_cache.pkl`. Later runs skip the 851 MB read. Delete the cache if the source data changes.

## Licence

Data: ODbL, Cnam, data.ameli.fr. Derived work is share-alike. Code: no licence set yet.
