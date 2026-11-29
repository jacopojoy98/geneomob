"""Figures and tables for `curves` (in-domain learning curves).

  fig_curves_<task>     one panel per dataset: the task metric against the
                        number of training trajectories (log scale), one line
                        per encoder (band: +-1 std over seeds), and the
                        task's baselines refitted on the same budgets (grey)
  fig_curves_summary    GEO against GPE at every budget, every task and
                        dataset: signed relative change (+ = GEO better)
  tex_curves            every number, one table per task, and how much data
                        GPE needs to match GEO
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .builders_compare import _change_pct, _pct, _tx
from .builders_suite import UNITS
from .style import WIDTH_2COL, color_for

METRIC = {"similarity": ("KP@10", True), "tul": ("acc@1", True),
          "eta": ("MAE", False), "mode": ("macro_F1", True),
          "anomaly": ("AUROC, latent kNN", True)}
TITLE = {"similarity": "trajectory similarity", "tul": "trajectory-user linking",
         "eta": "travel-time estimation", "mode": "transport-mode detection",
         "anomaly": "anomaly detection"}
_ORANGE, _BLUE = "#D55E00", "#0072B2"
CURVE_STYLE = {
    "gpe": dict(color=_ORANGE, ls=":", marker="o", mfc="white", lw=1.4),
    "gpe_ts": dict(color="#E69F00", ls="--", marker="^", mfc="white", lw=1.2),
    "geo": dict(color=_BLUE, ls="-", marker="s", lw=1.8),
    "geo_ts": dict(color="#56B4E9", ls="-", marker="D", lw=1.5),
}
BASE_LS = ["--", (0, (1, 1.5)), "-."]
# (reference, compared): matched channels first, then GEO with every channel
# against GPE as published (the comparison of the transfer and robustness
# figures), then both with time and speed
PAIRS = (("gpe", "geo"), ("gpe", "geo_ts"), ("gpe_ts", "geo_ts"))


def metric_of(res, task):
    m = (res.get("metrics") or {}).get(task)
    return tuple(m) if m else METRIC[task]


def get(cell, task):
    """(mean, std) of the task's headline metric in one result cell."""
    if not cell:
        return np.nan, np.nan
    if task == "anomaly":
        d = cell.get("latent_knn") or {}
        return d.get("all", np.nan), d.get("all_std", 0.0)
    m = METRIC[task][0]
    return cell.get(m, np.nan), cell.get(m + "_std", 0.0)


def points(cell):
    """[(budget key, n_train)], strictly increasing in n_train: a budget at or
    above the number of available trajectories duplicates 'all'."""
    out = []
    for k, b in cell["by_budget"].items():
        n = int(b.get("n_train") or 0)
        if not n:
            continue
        if out and n <= out[-1][1]:
            if n == out[-1][1]:
                out[-1] = (k, n)               # keep the later (e.g. 'all') label
            continue
        out.append((k, n))
    return out


def redundant(cell, keys):
    """Budget columns that only repeat the whole training split (a budget at
    or above the number of available trajectories): blanked in the tables and
    the summary, where the 'all' column (or the first such budget) holds it."""
    full = []
    for k in keys:
        bb = cell["by_budget"].get(k) or {}
        n, avail = bb.get("n_train"), bb.get("n_available")
        full.append(bool(n and avail and n >= avail))
    keep = "all" if "all" in keys and full[keys.index("all")] else next(
        (k for k, f in zip(keys, full) if f), None)
    return {k for k, f in zip(keys, full) if f and k != keep}


def _baseline_value(b, task):
    if task == "anomaly":
        return None
    v = b.get(METRIC[task][0]) if isinstance(b, dict) else b
    return v if isinstance(v, (int, float)) and np.isfinite(v) else None


# --------------------------------------------------------------------------
# 1. learning curves, one figure per task
# --------------------------------------------------------------------------
def _fig_task(res, task):
    names = [n for n, by in res["datasets"].items() if task in by]
    m, hi = metric_of(res, task)
    ncol = min(len(names), 4)
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, squeeze=False,
                             figsize=(WIDTH_2COL if ncol > 1 else 4.4,
                                      1.9 * nrow + (0.95 if ncol > 1 else 1.25)))
    handles = {}
    for idx, name in enumerate(names):
        ax = axes[idx // ncol][idx % ncol]
        cell = res["datasets"][name][task]
        pts = points(cell)
        x = np.array([n for _, n in pts], dtype=float)
        for i, (key, label) in enumerate(res["encoders"].items()):
            ys = [get(cell["by_budget"][k]["results"].get(key), task) for k, _ in pts]
            y = np.array([v for v, _ in ys], dtype=float)
            e = np.array([s for _, s in ys], dtype=float)
            if not np.isfinite(y).any():
                continue
            st = dict(CURVE_STYLE.get(key) or dict(color=color_for(label, i), ls="-",
                                                   marker="o", lw=1.3))
            mfc = st.pop("mfc", st["color"])
            ln, = ax.plot(x, y, ms=3.6, mfc=mfc, mec=st["color"], mew=0.9, zorder=3,
                          label=label, **st)
            handles.setdefault(label, ln)
            if np.isfinite(e).any() and np.nanmax(e) > 0:
                ax.fill_between(x, y - e, y + e, color=st["color"], alpha=0.13, lw=0,
                                zorder=1)
        bnames = []
        for k, _ in pts:
            for bname in (cell["by_budget"][k].get("baselines") or {}):
                if bname not in bnames:
                    bnames.append(bname)
        for bi, bname in enumerate(bnames):
            bv = [_baseline_value((cell["by_budget"][k].get("baselines") or {})
                                  .get(bname), task) for k, _ in pts]
            y = np.array([np.nan if v is None else v for v in bv], dtype=float)
            if not np.isfinite(y).any():
                continue
            lab = f"baseline: {bname}"
            ln, = ax.plot(x, y, color="0.45", lw=0.9, ls=BASE_LS[bi % len(BASE_LS)],
                          zorder=2, label=lab)
            handles.setdefault(lab, ln)
        if task == "anomaly":
            ax.axhline(0.5, color="0.6", lw=0.6, ls=":", zorder=0)
        ax.set_xscale("log")
        ax.set_xticks(x)
        texts = [("all\n" if k == "all" else "") + f"{n:,}".replace(",", " ")
                 for k, n in pts]
        align = ["center"] * len(x)
        for i in range(1, len(x)):        # two ticks too close on the log axis
            if x[i] / x[i - 1] < 1.9:
                if i < 2 or x[i - 1] / x[i - 2] >= 3.0:
                    align[i - 1], align[i] = "right", "left"   # push apart
                else:
                    texts[i - 1] = ""                          # no room: drop one
        for lab, ha in zip(ax.set_xticklabels(texts, fontsize=5.6), align):
            lab.set_ha(ha)
        ax.minorticks_off()
        ax.tick_params(axis="y", labelsize=6)
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(name, fontsize=7.5)
        if idx % ncol == 0:
            arrow = r"$\uparrow$" if hi else r"$\downarrow$"
            ax.set_ylabel(f"{m}{UNITS.get(m, '')} {arrow}", fontsize=6.5)
        if idx // ncol == nrow - 1:
            ax.set_xlabel("training trajectories", fontsize=6.3)
    for idx in range(len(names), nrow * ncol):
        axes[idx // ncol][idx % ncol].axis("off")
    ns = len(res.get("seeds") or [0])
    what = (f"({res.get('kind', '')}, trained from scratch in domain"
            + (f"; {ns} seeds, band $\\pm$1 std)" if ns > 1 else ")"))
    one = ncol == 1
    fig.suptitle(f"Learning curves, {TITLE.get(task, task)}" + ("\n" if one else " ")
                 + what, fontsize=7.6 if one else 8.3)
    H = fig.get_figheight()
    fig.texts[-1].set_y(1 - 0.06 / H)
    fig.texts[-1].set_va("top")
    fig.tight_layout()
    nleg = len(handles)
    lcol = 2 if one else 3
    rows_leg = int(np.ceil(nleg / lcol))
    t_h = 0.40 if one else 0.24              # height of the title block
    fig.subplots_adjust(top=1 - (t_h + 0.2 + 0.14 * rows_leg) / H)
    fig.legend(list(handles.values()), list(handles), loc="upper center",
               ncol=min(nleg, lcol), fontsize=5.6 if one else 6.1, frameon=False,
               bbox_to_anchor=(0.5, 1 - t_h / H), handlelength=3.0)
    return fig


# --------------------------------------------------------------------------
# 2. summary heat map: GEO vs GPE at every budget
# --------------------------------------------------------------------------
def summary_cells(res, pair):
    """rows [(task, dataset)], column labels, M (signed % change), S (whether
    the gap exceeds the larger of the two stds)."""
    a, b = pair
    cols = [str(x) for x in res.get("budgets", [])] + (["all"] if res.get("include_all") else [])
    rows, M, S = [], [], []
    for task in res.get("tasks", []):
        hi = metric_of(res, task)[1]
        for name, by in res["datasets"].items():
            cell = by.get(task)
            if not cell:
                continue
            skip = redundant(cell, cols)
            ra = [None if c in skip else cell["by_budget"].get(c, {}).get("results", {}).get(a)
                  for c in cols]
            rb = [None if c in skip else cell["by_budget"].get(c, {}).get("results", {}).get(b)
                  for c in cols]
            if not any(ra) or not any(rb):
                continue
            row, sig = [], []
            for ca, cb in zip(ra, rb):
                (va, sa), (vb, sb) = get(ca, task), get(cb, task)
                ok = np.isfinite(va) and np.isfinite(vb)
                row.append(_change_pct(va, vb, hi) if ok else np.nan)
                sig.append(bool(ok and abs(vb - va) > max(sa or 0.0, sb or 0.0)))
            rows.append((task, name))
            M.append(row)
            S.append(sig)
    return rows, cols, np.array(M, dtype=float), np.array(S, dtype=bool)


def fig_curves_summary(res):
    pairs = [p for p in PAIRS if p[0] in res["encoders"] and p[1] in res["encoders"]]
    if not pairs:
        return None
    blocks = [(p,) + summary_cells(res, p) for p in pairs]
    blocks = [bl for bl in blocks if bl[1]]
    if not blocks:
        return None
    clip = 30.0
    h = sum(0.22 * len(bl[1]) + 0.7 for bl in blocks) + 0.5
    fig, axes = plt.subplots(len(blocks), 1, squeeze=False, figsize=(WIDTH_2COL, h))
    cm = plt.get_cmap("RdBu").copy()
    cm.set_bad("0.93")
    for i, (pair, rows, cols, M, S) in enumerate(blocks):
        ax = axes[i][0]
        im = ax.imshow(np.clip(M, -clip, clip), cmap=cm, vmin=-clip, vmax=clip,
                       aspect="auto")
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                if np.isfinite(M[r, c]):
                    ax.text(c, r, _pct(M[r, c]) + ("*" if S[r, c] else ""),
                            ha="center", va="center", fontsize=5.8,
                            color="white" if abs(M[r, c]) > 0.6 * clip else "black",
                            fontweight="bold" if S[r, c] else "normal")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([f"{c} traj." if c != "all" else "all" for c in cols],
                           fontsize=6)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{TITLE.get(t, t)} · {n}" for t, n in rows], fontsize=6)
        for r in range(1, len(rows)):
            if rows[r][0] != rows[r - 1][0]:
                ax.axhline(r - 0.5, color="black", lw=0.7)
        ax.grid(False)
        la, lb = res["encoders"][pair[0]], res["encoders"][pair[1]]
        ax.set_title(f"{lb} against {la}", fontsize=7.4)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.ax.tick_params(labelsize=5.5)
        cb.set_label("change (%), + = GEO better", fontsize=5.8)
    fig.suptitle("Learning curves, summary: GEO against GPE at every training budget\n"
                 "(* and bold: the gap is larger than one standard deviation over seeds)",
                 fontsize=8)
    fig.tight_layout()
    return ("fig_curves_summary", fig)


def fig_curves(res):
    figs = [(f"fig_curves_{task}", _fig_task(res, task))
            for task in res.get("tasks", [])
            if any(task in by for by in res["datasets"].values())]
    s = fig_curves_summary(res)
    if s:
        figs.append(s)
    return figs


# --------------------------------------------------------------------------
# data GPE needs to match GEO
# --------------------------------------------------------------------------
def matching_budget(xs, ys, target, hi):
    """Smallest budget (log-linear interpolation of the curve xs, ys) at which
    the curve reaches `target`; inf if it never does, nan if undefined."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys) & (xs > 0)
    xs, ys = xs[ok], ys[ok]
    if not len(xs) or not np.isfinite(target):
        return np.nan
    good = (ys >= target) if hi else (ys <= target)
    if good[0]:
        return float(xs[0])
    for i in range(1, len(xs)):
        if good[i]:
            y0, y1 = ys[i - 1], ys[i]
            f = 1.0 if y1 == y0 else (target - y0) / (y1 - y0)
            return float(np.exp(np.log(xs[i - 1]) + f * (np.log(xs[i]) - np.log(xs[i - 1]))))
    return float("inf")


def tex_curves(res):
    out = []
    cols_all = None
    for task in res.get("tasks", []):
        names = [n for n, by in res["datasets"].items() if task in by]
        if not names:
            continue
        m, hi = metric_of(res, task)
        keys = [str(x) for x in res.get("budgets", [])] + (["all"] if res.get("include_all") else [])
        cols_all = keys
        lines = [r"\begin{table}[t]", r"\centering",
                 rf"\caption{{Learning curves, {_tx(TITLE.get(task, task))} "
                 rf"({_tx(res.get('kind', ''))}, {_tx(m)}, "
                 rf"{'higher' if hi else 'lower'} is better): trained from scratch on "
                 r"that many training trajectories, same test set throughout; mean "
                 r"$\pm$ one standard deviation over seeds. Baselines (italic) are "
                 r"refitted on the same budgets.}",
                 r"\small", r"\begin{tabular}{ll" + "r" * len(keys) + "}", r"\toprule",
                 "Dataset & Method & " + " & ".join(_tx(k) for k in keys) + r" \\",
                 r"\midrule"]
        for name in names:
            cell = res["datasets"][name][task]
            skip = redundant(cell, keys)
            first = True
            for key, label in res["encoders"].items():
                vals = [(np.nan, np.nan) if k in skip else
                        get((cell["by_budget"].get(k) or {}).get("results", {}).get(key), task)
                        for k in keys]
                if not any(np.isfinite(v) for v, _ in vals):
                    continue
                txt = [("--" if not np.isfinite(v) else f"{v:.3f}"
                        + (rf"{{\scriptsize$\pm${s:.3f}}}" if s and np.isfinite(s) else ""))
                       for v, s in vals]
                lines.append((_tx(name) if first else "") + f" & {_tx(label)} & "
                             + " & ".join(txt) + r" \\")
                first = False
            bnames = []
            for k in keys:
                for bname in ((cell["by_budget"].get(k) or {}).get("baselines") or {}):
                    if bname not in bnames:
                        bnames.append(bname)
            for bname in bnames:
                vals = [None if k in skip else
                        _baseline_value(((cell["by_budget"].get(k) or {}).get("baselines")
                                         or {}).get(bname), task) for k in keys]
                if not any(v is not None for v in vals):
                    continue
                lines.append(rf" & \textit{{{_tx(bname)}}} & "
                             + " & ".join("--" if v is None else f"{v:.3f}" for v in vals)
                             + r" \\")
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"
        lines += [r"\end{tabular}", r"\end{table}", ""]
        out.append("\n".join(lines))
    # how much data GPE needs to reach GEO's score at each budget
    pairs = [p for p in PAIRS if p[0] in res["encoders"] and p[1] in res["encoders"]]
    if pairs and cols_all is not None:
        a, b = pairs[0]
        keys = [str(x) for x in res.get("budgets", [])]
        lines = [r"\begin{table}[t]", r"\centering",
                 rf"\caption{{Training data that {_tx(res['encoders'][a])} needs to "
                 rf"reach the score of {_tx(res['encoders'][b])} trained on the budget "
                 r"of the column, as a multiple of that budget (log-linear "
                 r"interpolation of its learning curve; $>$: not reached within the "
                 r"budgets tried; $\leq$1: GPE is as good with the same data).}",
                 r"\small", r"\begin{tabular}{ll" + "r" * len(keys) + "}", r"\toprule",
                 "Task & Dataset & " + " & ".join(_tx(k) for k in keys) + r" \\",
                 r"\midrule"]
        for task in res.get("tasks", []):
            hi = metric_of(res, task)[1]
            for name, by in res["datasets"].items():
                cell = by.get(task)
                if not cell:
                    continue
                pts = points(cell)
                xs = [n for _, n in pts]
                ya = [get(cell["by_budget"][k]["results"].get(a), task)[0] for k, _ in pts]
                txt = []
                skip = redundant(cell, keys)
                for k in keys:
                    bb = cell["by_budget"].get(k)
                    if not bb or not bb.get("n_train") or k in skip:
                        txt.append("--")
                        continue
                    yb = get(bb["results"].get(b), task)[0]
                    need = matching_budget(xs, ya, yb, hi)
                    n0 = bb["n_train"]
                    if not np.isfinite(need):
                        txt.append(f"$>${max(xs) / n0:.1f}" if need == float("inf")
                                   and xs else "--")
                    else:
                        r_ = need / n0
                        txt.append(r"$\leq$1" if r_ <= 1.0 else f"{r_:.1f}")
                lines.append(f"{_tx(TITLE.get(task, task))} & {_tx(name)} & "
                             + " & ".join(txt) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        out.append("\n".join(lines))
    return "\n".join(out)
