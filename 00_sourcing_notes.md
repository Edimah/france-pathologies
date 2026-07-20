# Sourcing notes — internal reference

## Download URL (primary)
https://data.ameli.fr/api/explore/v2.1/catalog/datasets/effectifs/exports/csv?lang=fr&timezone=Europe%2FParis&use_labels=true&delimiter=%3B

## API (filtered, e.g. cancers only)
https://data.ameli.fr/api/explore/v2.1/catalog/datasets/effectifs/records?where=patho_niv1%3D%22Cancers%22&limit=100&offset=0

## Known schema (inferred from embed URL parameters + documentation)
Columns:
- annee              : int,   2015–2023
- patho_niv1         : str,   top-level group ("Cancers", "Pathologies psychiatriques", ...)
- patho_niv2         : str,   sub-pathology ("Cancer du sein", "Cancer colorectal", "Cancer du col de l'utérus", ...)
- patho_niv3         : str,   further sub-level if any
- libelle_sexe       : str,   "Hommes" | "Femmes" | "tous sexes"
- libelle_classe_age : str,   e.g. "0-4 ans", "5-9 ans", ..., "tous âges"
- dept               : str,   département code (e.g. "971" for Guadeloupe, "75" for Paris)
- reg                : str,   région code
- ntop               : str,   effectif (patient count) — "NS" when < 11 (MNAR censoring)
- prev               : float, prevalence (%) — also "NS" when censored
- popul              : int,   reference population

## NS censoring rule
- Statutory: loi du 7 juin 1951 (secret statistique)
- Threshold: count < 11 → "NS" (not "0", not missing — MNAR)
- This is the methodological centrepiece

## Licence
ODbL (Open Database Licence) — derived analysis republishable with:
1. Attribution to Cnam / data.ameli.fr
2. Share-alike (derivatives under ODbL)
In-post note required.

## Three CRCDC cancers to filter
- patho_niv2 LIKE "Cancer du sein"
- patho_niv2 LIKE "Cancer colorectal"  
- patho_niv2 LIKE "Cancer du col de l'utérus"

## Psychiatric contrast
- patho_niv1 = "Pathologies psychiatriques"
