"""Shared matplotlib styling and palette for all project figures."""
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"

# Fixed categorical order (age groups always map to the same slot).
AGE_COLORS = {
    "0-14": "#2a78d6",   # blue
    "15-64": "#1baf7a",  # aqua
    "65-74": "#eda100",  # yellow
    "75-84": "#4a3aa7",  # violet
    "85+": "#e34948",    # red
}
SEX_COLORS = {"m": "#2a78d6", "f": "#e34948"}
SEX_LABELS = {"m": "Male", "f": "Female"}

MODEL_COLORS = {"annual": "#eda100", "trend": "#1baf7a",
                "seasonal": "#2a78d6", "quasi": "#4a3aa7"}


def new_fig(figsize=(11, 5), nrows=1, ncols=1, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize,
                             facecolor=SURFACE, **kw)
    return fig, axes


def style_ax(ax, title=None):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRIDLINE)
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    if title:
        ax.set_title(title, color=INK_PRIMARY, fontsize=11, loc="left")
    return ax


def save(fig, path, dpi=150):
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved {path}")
