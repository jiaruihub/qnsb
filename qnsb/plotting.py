"""Figure style and export that meet the AAAI-27 Author Kit.

* Figures are drawn at their printed width (7.0 in full width, 3.3 in one
  column) and every text element is at least 9 pt there.
* Text becomes outlines: Matplotlib writes SVG with text as paths and cairosvg
  converts it to PDF, so the PDF embeds no fonts at all (no Type 3, no CID or
  Identity-H fonts).  ``check_pdf_fonts`` verifies this with ``pdffonts``.
* Series differ in marker and line style as well as colour, so the figures
  read in grayscale.  Colours are a validated categorical palette (CVD and
  normal-vision separation checked) and a one-hue ramp for ordered series.

cairosvg needs the cairo library (``brew install cairo`` on macOS, ``libcairo2``
on Linux).  Without it ``save`` falls back to Matplotlib's PDF backend and warns
that the result embeds TrueType fonts.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import warnings

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

FULL_WIDTH = 7.0
COLUMN_WIDTH = 3.3
TEXT_PT = 9.0

# categorical slots, in fixed order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
GRAY = "#666666"
LIGHT_GRAY = "#b3b3b3"
# one-hue ramp, light to dark, for ordered series (e.g. horizons)
BLUE_RAMP = ("#7fb0ea", "#4f8fe0", "#2a66bd", "#173f78")
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
LINESTYLES = ("-", "--", "-.", ":", (0, (5, 1.5, 1, 1.5)), (0, (1, 1)))


def style():
    plt.rcParams.update({
        "svg.fonttype": "path",
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": TEXT_PT,
        "axes.titlesize": TEXT_PT,
        "axes.labelsize": TEXT_PT,
        "xtick.labelsize": TEXT_PT,
        "ytick.labelsize": TEXT_PT,
        "legend.fontsize": TEXT_PT,
        "legend.title_fontsize": TEXT_PT,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#4d4d4d",
        "axes.labelcolor": "#191919",
        "xtick.color": "#4d4d4d",
        "ytick.color": "#4d4d4d",
        "xtick.labelcolor": "#191919",
        "ytick.labelcolor": "#191919",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "savefig.dpi": 300,
    })


def _convert(svg, pdf):
    code = "import sys, cairosvg; cairosvg.svg2pdf(url=sys.argv[1], write_to=sys.argv[2])"
    env = dict(os.environ)
    extra = "/opt/homebrew/lib:/usr/local/lib"
    env["DYLD_FALLBACK_LIBRARY_PATH"] = (
        env.get("DYLD_FALLBACK_LIBRARY_PATH", "") + ":" + extra).strip(":")
    res = subprocess.run([sys.executable, "-c", code, svg, pdf], env=env,
                         capture_output=True, text=True)
    return res.returncode == 0


def check_pdf_fonts(pdf):
    """List the fonts a PDF embeds and flag any the Author Kit forbids."""
    if shutil.which("pdffonts") is None:
        return None, []
    out = subprocess.run(["pdffonts", pdf], capture_output=True, text=True).stdout
    lines = out.splitlines()[2:]
    bad = [ln for ln in lines if "Type 3" in ln or "CID" in ln or "Identity-H" in ln]
    return lines, bad


def save(fig, path):
    """Write ``path`` (.pdf) with outlined text, plus a .png preview."""
    base, _ = os.path.splitext(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    svg = base + ".svg"
    fig.savefig(svg, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(base + ".png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    if _convert(svg, base + ".pdf"):
        os.remove(svg)
    else:
        warnings.warn("cairosvg/cairo unavailable: writing a Matplotlib PDF, which "
                      "embeds TrueType fonts and does not meet the Author Kit")
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fonts, bad = check_pdf_fonts(base + ".pdf")
    if bad:
        warnings.warn(f"{base}.pdf embeds fonts the Author Kit forbids: {bad}")
    return base + ".pdf"
