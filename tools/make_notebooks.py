"""Turns the lesson source files (percent format) into Colab notebooks.

Each source file uses '# %% [markdown]' and '# %%' to start cells.
A Colab badge and the standard setup cell are added automatically.
"""
import glob, os, re, sys
import nbformat as nbf

REPO = "hpmadival/Statistics-for-WRE"
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lesson-sources")
OUT = os.path.join(os.path.dirname(__file__), "..", "notebooks")

SETUP = '''# Setup cell: run this first. It installs and loads the tools and tells Python where the course data is.
import os, sys, warnings
if "google.colab" in sys.modules:   # statistics libraries that Colab does not have
    os.system("pip -q install pymannkendall lmoments3 pyhomogeneity hydroeval > /dev/null 2>&1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

# The course data is stored in the GitHub repository, so it works on any computer.
DATA = os.environ.get("COURSE_DATA", "https://raw.githubusercontent.com/%s/main/data/")

# Publication-style figures: Times New Roman, bold axis titles, colour-blind-safe colours.
if "google.colab" in sys.modules:
    os.system("apt-get -qq install -y ttf-mscorefonts-installer > /dev/null 2>&1")
    from matplotlib import font_manager
    font_manager._load_fontmanager(try_read_cache=False)
COLOURS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10,
    "axes.labelsize": 12, "axes.labelweight": "bold", "axes.titlesize": 12, "axes.titleweight": "bold",
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.prop_cycle": mpl.cycler(color=COLOURS), "legend.frameon": False,
    "figure.dpi": 110, "date.converter": "concise", "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
from scipy import stats
print("Setup done. Data folder:", DATA)''' % REPO


def parse(path):
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^# %%(.*)$", text, flags=re.M)
    cells = []
    for i in range(1, len(parts), 2):
        kind, body = parts[i].strip(), parts[i + 1].strip("\n")
        if kind == "[markdown]":
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
            cells.append(nbf.v4.new_markdown_cell(body.strip()))
        elif body.strip():
            cells.append(nbf.v4.new_code_cell(body.strip()))
    return cells


def build(path):
    name = os.path.basename(path).replace(".py", ".ipynb")
    cells = parse(path)
    badge = (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
             f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name})")
    first = cells[0]
    first.source = first.source.replace("\n", "\n\n" + badge + "\n", 1) if "\n" in first.source else first.source + "\n\n" + badge
    setup_needed = "NOSETUP" not in open(path).read()[:300]
    if setup_needed:
        cells.insert(1, nbf.v4.new_code_cell(SETUP))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {"colab": {"provenance": [], "toc_visible": True},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}
    os.makedirs(OUT, exist_ok=True)
    nbf.write(nb, os.path.join(OUT, name))
    return name


if __name__ == "__main__":
    files = sorted(glob.glob(SRC + "/*.py")) if len(sys.argv) < 2 else sys.argv[1:]
    for f in files:
        print("built", build(f))
