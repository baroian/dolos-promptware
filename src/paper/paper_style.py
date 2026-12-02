"""One shared style for the paper figures (main-deobf, scaling45, find-victim): canvas, fonts, colours and the plot rectangle (apply_std_layout)."""
from __future__ import annotations

FIGSIZE = (5.4, 3.7)
DPI = 200
LABEL_FS, TICK_FS, LEGEND_FS = 10, 9, 10.5
LW = 2.2
GRID = dict(axis="y", color="#dddddd", lw=0.8)
DOLOS_RED = "#c62828"     # Dolos red
CLEAN_GREY = "#8d8d8d"    # the clean-image control


def restyle_curve(fig) -> None:
    """The look of the line figure (scaling45): paper canvas, line width, no in-image title, open top / right spines, a 0-100 % y axis with a tick every 20 %."""
    fig.set_size_inches(*FIGSIZE)
    (ax,) = fig.axes
    for loc in ("left", "center", "right"):            # no in-image titles
        ax.set_title("", loc=loc)
    for ln in ax.lines:
        ln.set_linewidth(LW)
        ln.set_clip_on(False)
    ax.xaxis.label.set_fontsize(LABEL_FS)
    ax.yaxis.label.set_fontsize(LABEL_FS)
    ax.tick_params(axis="both", which="both", labelsize=TICK_FS)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)])
    fig.tight_layout(pad=0.4)


# ---- one plot rectangle for every bar figure. Fractions of the 1080 x 740 canvas: left 170 px, right 1038 px, bottom 640 px, top 118 px.
# Legend sits in the band above it, x label below it.
STD_AX = (170 / 1080, 1 - 640 / 740, (1038 - 170) / 1080, (640 - 118) / 740)   # left, bottom, width, height


def apply_std_layout(fig, legend_order=None, ncol=None, **legend_kw):
    """Put the single axes of `fig` into STD_AX and re-draw its legend (if any) as rows above the plot."""
    (ax,) = fig.axes
    ax.set_position(STD_AX)
    old = ax.get_legend()
    if old is None:
        return
    hs, ls = list(old.legend_handles), [t.get_text() for t in old.get_texts()]   # the figure's own legend entries (labels may differ from the line labels)
    if legend_order is not None:
        hs, ls = [hs[i] for i in legend_order], [ls[i] for i in legend_order]
    old.remove()
    kw = dict(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=LEGEND_FS, ncol=ncol or len(ls), handlelength=2.0, columnspacing=1.2, borderaxespad=0.2)
    kw.update(legend_kw)
    ax.legend(hs, ls, **kw)
