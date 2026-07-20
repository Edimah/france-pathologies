"""
Blog visual identity — "Sage & Plum".

Single source of truth for the colours and the figure style of the blog series.
Every figure script imports from here; nothing re-declares a hex code.

Palette validated with the dataviz skill validator
(`validate_palette.js "#2F8A55,#93498B,#B07A2E" --mode light`) — all six checks
pass: lightness band, chroma floor, CVD separation (worst adjacent ΔE 10.9
deutan), normal-vision floor (worst 21.3), contrast vs surface.

Note on saturation: the softer pastel versions of these hues FAIL the chroma
floor (they read as grey) and the colourblind-separation check. So the marks
carry the saturation and the surfaces stay calm — near-white canvas, linen
bands, thin marks, no top/right spines. That is the M2-thesis look.

Figures are rendered on a near-white canvas rather than transparent, so they
read as cards on both the light and the dark version of the site.
"""
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt

# ── the identity ──────────────────────────────────────────────────────────────
SAGE = "#2F8A55"   # model of interest — the censored fit
PLUM = "#93498B"   # the comparison    — the naive fit
OCHRE = "#B07A2E"  # reserved status colour: suppression / NS / alert
INK = "#3A3A3A"    # text, axes, annotation
MUTED = "#7A756E"  # secondary text, reference lines
LINEN = "#EFEAE3"  # bands, fills, "no data"
SURFACE = "#FCFCFB"  # figure canvas

# semantic aliases used by the figure scripts
C_CENS = SAGE
C_NAIVE = PLUM
C_NS = OCHRE
C_OBS = SAGE

# sequential ramp for magnitude (choropleth): one hue, light → dark
CMAP_SEQ = LinearSegmentedColormap.from_list(
    "sage_seq",
    ["#F6F4EF", "#D3E3D5", "#A9CBB2", "#77B18C", "#46976A", "#1F6B42"],
)


def apply_style():
    """Set the house rcParams. Call once at the top of a figure script."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "regular",
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "grid.color": LINEN,
        "grid.linewidth": 0.9,
    })
