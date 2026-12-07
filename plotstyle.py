"""Gaya grafik bersama: satu warna tetap per kelas (urutan tidak pernah berubah)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import CLASSES, DISPLAY_EN, DISPLAY_ID

# palet kategorikal tervalidasi (8 slot, urutan tetap)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLASS_COLOR = dict(zip(CLASSES, PALETTE))
MODEL_COLOR = {"SVM": PALETTE[0], "kNN": PALETTE[1], "Naive Bayes": PALETTE[2], "CNN": PALETTE[6]}
DATASET_COLOR = {"d1": PALETTE[0], "d2": PALETTE[1]}
DATASET_NAME = {"d1": "Dataset 1 (potongan foto jalanan)", "d2": "Dataset 2 (foto satu kendaraan)"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 140, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def label(c):
    return f"{DISPLAY_EN[c]} ({DISPLAY_ID[c]})"
