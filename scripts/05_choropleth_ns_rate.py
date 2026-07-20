"""
Task A — Choropleth of NS censoring rate by département for "Autres cancers"
(granular grain: single age-class x single sex cells, dept '999' excluded).

Mainland France is drawn in Lambert-93 (EPSG:2154) for a correct shape; the five
DROM are inset as small panels in a row below, each coloured on the same scale.

Geometry: data/departements.geojson (OpenDataSoft georef-france-departement;
the gregoiredavid simplified file omits all DROM, so it cannot be used here).
Output: outputs/fig1b_choropleth_ns_rate_autres_cancers.png
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
import geopandas as gpd

from data_loading_pattern import (
    load_effectifs, filter_cancers, filter_granular,
    DROM_CODES, WORKED_EXAMPLE_NIV2,
)

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
GEO = Path("data/departements.geojson")

DROM_ORDER = ["971", "972", "973", "974", "976"]
DROM_NAME = {"971": "Guadeloupe", "972": "Martinique", "973": "Guyane",
             "974": "La Réunion", "976": "Mayotte"}
CMAP, VMIN, VMAX = "YlOrRd", 0.0, 1.0

# ── NS rate per département ───────────────────────────────────────────────────
df = load_effectifs()
df_g = filter_granular(filter_cancers(df))            # granular cells, no '999'
sub = df_g[df_g["patho_niv2"] == WORKED_EXAMPLE_NIV2]
ns_rate = sub.groupby("dept")["is_ns"].mean()
print(f"NS rate computed for {ns_rate.size} départements "
      f"(min {ns_rate.min():.2f}, max {ns_rate.max():.2f})")
for d in DROM_ORDER:
    assert d in ns_rate.index, f"DROM {d} missing from health data!"
    print(f"  {d} {DROM_NAME[d]:12} NS={ns_rate[d]:.3f}")

# ── Geometry ──────────────────────────────────────────────────────────────────
gdf = gpd.read_file(GEO)
# dep_code arrives as a 1-element list/array (e.g. ['12']) -> unwrap to string
def _unwrap_code(c):
    if isinstance(c, str):
        return c
    try:
        return str(c[0])          # list, tuple, or numpy array
    except (TypeError, IndexError):
        return str(c)
gdf["code"] = gdf["dep_code"].apply(_unwrap_code)
gdf = gdf[gdf["code"].isin(ns_rate.index)].copy()      # keep only depts we have data for
gdf["ns_rate"] = gdf["code"].map(ns_rate)

missing = [d for d in DROM_ORDER if d not in set(gdf["code"])]
if missing:
    raise SystemExit(f"STOP — DROM geometries missing: {missing}")

mainland = gdf[~gdf["code"].isin(DROM_CODES)].to_crs(epsg=2154)   # Lambert-93
norm = mcolors.Normalize(vmin=VMIN, vmax=VMAX)

# ── Figure layout: mainland on top, 5 DROM insets in a row below ──────────────
fig = plt.figure(figsize=(11, 12.5))
gs = fig.add_gridspec(2, 5, height_ratios=[4.2, 1.0],
                      hspace=0.08, wspace=0.18,
                      left=0.04, right=0.88, top=0.92, bottom=0.05)

ax_main = fig.add_subplot(gs[0, :])
mainland.plot(column="ns_rate", cmap=CMAP, norm=norm, ax=ax_main,
              edgecolor="white", linewidth=0.3,
              missing_kwds={"color": "lightgrey", "label": "no data"})
ax_main.set_axis_off()
ax_main.set_title("France métropolitaine", fontsize=10, pad=2)

# Label larger metropolitan départements only (skip small ones to avoid overlap)
areas = mainland.geometry.area
thresh = areas.quantile(0.55)
for _, r in mainland[areas >= thresh].iterrows():
    c = r.geometry.representative_point()
    ax_main.annotate(r["code"], (c.x, c.y), ha="center", va="center",
                     fontsize=5.5, color="#333333")

# DROM insets
for i, d in enumerate(DROM_ORDER):
    axd = fig.add_subplot(gs[1, i])
    g = gdf[gdf["code"] == d]
    g.plot(column="ns_rate", cmap=CMAP, norm=norm, ax=axd,
           edgecolor="white", linewidth=0.3)
    axd.set_axis_off()
    # latitude-aware aspect so small insets are not vertically squashed
    mean_lat = g.geometry.representative_point().y.mean()
    axd.set_aspect(1.0 / np.cos(np.radians(mean_lat)))
    axd.set_title(f"{DROM_NAME[d]}\n({d})  NS={ns_rate[d]:.2f}", fontsize=8, pad=3)

# ── Shared colorbar ───────────────────────────────────────────────────────────
sm = ScalarMappable(norm=norm, cmap=CMAP); sm.set_array([])
cax = fig.add_axes([0.90, 0.20, 0.022, 0.55])
cb = fig.colorbar(sm, cax=cax)
cb.set_label("NS censoring rate — Autres cancers (granular cells)", fontsize=10)

fig.suptitle("NS censoring rate by département — Autres cancers\n"
             "(fraction of age×sex×year cells suppressed)",
             fontsize=13, y=0.975)

out = OUT / "fig1b_choropleth_ns_rate_autres_cancers.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved", out)
