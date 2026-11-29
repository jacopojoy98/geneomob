"""Figures and tables for `frames` (frame against encoding).

  fig_frames_<task>[_<model>]   rows = test dataset, columns = condition (in
                                domain, whole city moved, trips moved one by
                                one, zero-shot from the other datasets, and
                                few-shot budgets). In each panel the encodings
                                side by side, each in raw lon/lat (hollow,
                                left) and in GEO's frame (filled, right).
  fig_frames_summary            the GEO-vs-GPE gap split into a frame part
                                (same encoding, raw lon/lat -> GEO frame) and
                                an encoding part (same coordinates, GPE ->
                                GEO), per task and condition, averaged over
                                datasets
  tex_frames                    every number, one table per task
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .builders_compare import TASK_NAME, _change_pct, _pct, _tx
from .builders_suite import UNITS
from .style import WIDTH_2COL

RAW, FRAME = "raw lon/lat", "GEO frame"
BASE_ROW = "length+departure linear"        # travel-time baseline
ENC_COLOR = {"GPE": "#D55E00", "XY": "#009E73", "GEO": "#0072B2",
             "GEO location only": "#56B4E9"}
ENC_MARKER = {"GPE": "o", "XY": "^", "GEO": "s", "GEO location only": "D"}
COND_TITLE = {"in_domain": "in domain", "city_moved": "city moved\n(worst)",
              "trips_moved": "trips moved\n(worst)",
              "zero_shot": "zero-shot\n(mean over sources)"}


def _split(rname):
    enc, _, coords = rname.rpartition(" · ")
    return enc, coords


def _encodings(res):
    out = []
    for rname in res.get("rows", []):
        e = _split(rname)[0]
        if e not in out:
            out.append(e)
    return out


def _items(res):
    for tname, by_kind in res["results"].items():
        for kind, r in by_kind.items():
            yield tname, kind, r


def _zs_block(r, tname):
    """Zero-shot cells by pair; travel time: calibrated on a few target trips
    (raw zero-shot minutes mostly measure how different the cities' trip
    durations are)."""
    if tname == "eta" and r.get("calibrated"):
        return r["calibrated"], True
    return r.get("zero_shot") or {}, False


def _conditions(res, r):
    conds = [c for c in ("in_domain", "city_moved", "trips_moved")
             if any(c in cell for rows in r["by_dataset"].values()
                    for cell in rows.values())]
    if any(v for v in (r.get("zero_shot") or {}).values()):
        conds.append("zero_shot")
    budgets = []
    for rows in r["by_dataset"].values():
        for cell in rows.values():
            for b in (cell.get("few_shot") or {}):
                if b not in budgets:
                    budgets.append(b)
    conds += [f"few:{b}" for b in sorted(budgets, key=float)]
    return conds


def _cond_title(cond, tname, r):
    if cond.startswith("few:"):
        return f"few-shot\n({cond[4:]} trajectories)"
    if cond == "zero_shot" and tname == "eta" and r.get("calibrated"):
        return "zero-shot, calibrated\n(mean over sources)"
    return COND_TITLE[cond]


def value(r, tname, cond, dst, rname):
    """(mean, std over seeds) of `rname` under `cond`, tested on `dst`."""
    m = r["metric"]
    if cond == "zero_shot":
        zs, _ = _zs_block(r, tname)
        cells = [v[rname] for k, v in zs.items()
                 if k.split("→")[-1] == dst and rname in v]
        if not cells:
            return np.nan, np.nan
        return (float(np.mean([c[m] for c in cells])),
                float(np.mean([c.get(m + "_std", 0.0) for c in cells])))
    cell = (r["by_dataset"].get(dst) or {}).get(rname) or {}
    c = (cell.get("few_shot") or {}).get(cond[4:]) if cond.startswith("few:") \
        else cell.get(cond)
    if not c or m not in c:
        return np.nan, np.nan
    return float(c[m]), float(c.get(m + "_std", 0.0))


# --------------------------------------------------------------------------
# 1. per task: every row under every condition
# --------------------------------------------------------------------------
def _fig_task(res, tname, kind, r):
    names = r["datasets"]
    conds = _conditions(res, r)
    encs = _encodings(res)
    m, hi = r["metric"], r["higher_is_better"]
    fig, axes = plt.subplots(len(names), len(conds), squeeze=False,
                             figsize=(WIDTH_2COL, 1.45 * len(names) + 1.05))
    dx = 0.17
    for i, dst in enumerate(names):
        for j, cond in enumerate(conds):
            ax = axes[i][j]
            for k, e in enumerate(encs):
                col, mk = ENC_COLOR.get(e, "0.3"), ENC_MARKER.get(e, "o")
                (vr, sr), (vf, sf) = (value(r, tname, cond, dst, f"{e} · {RAW}"),
                                      value(r, tname, cond, dst, f"{e} · {FRAME}"))
                ax.plot([k - dx, k + dx], [vr, vf], color=col, lw=0.8, alpha=0.55,
                        zorder=1)
                ax.errorbar([k - dx], [vr], yerr=[sr if np.isfinite(sr) else 0.0],
                            fmt=mk, ms=3.8, color=col, mfc="white", mec=col, mew=0.9,
                            capsize=1.3, elinewidth=0.7, zorder=3)
                ax.errorbar([k + dx], [vf], yerr=[sf if np.isfinite(sf) else 0.0],
                            fmt=mk, ms=3.8, color=col, mec=col, mew=0.9,
                            capsize=1.3, elinewidth=0.7, zorder=3)
            base = ((r.get("baselines") or {}).get(dst) or {}).get(BASE_ROW)
            if isinstance(base, dict) and m in base and not cond.startswith("few:"):
                ax.axhline(base[m], color="0.35", lw=0.8, ls=(0, (1, 1.5)), zorder=0)
            ax.set_xlim(-0.6, len(encs) - 0.4)
            ax.set_xticks(range(len(encs)))
            ax.set_xticklabels([e.replace(" location only", "\nloc. only") for e in encs],
                               fontsize=5.8)
            ax.tick_params(axis="y", labelsize=5.6)
            ax.grid(axis="y", color="0.9", lw=0.5)
            ax.set_axisbelow(True)
            ax.margins(y=0.15)
            if i == 0:
                ax.set_title(_cond_title(cond, tname, r), fontsize=6.6)
            if j == 0:
                arrow = r"$\uparrow$" if hi else r"$\downarrow$"
                ax.set_ylabel(f"{dst}\n{m}{UNITS.get(m, '')} {arrow}", fontsize=6.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=ENC_COLOR.get(e, "0.3"), marker=ENC_MARKER.get(e, "o"),
                ls="none", ms=4, label=e) for e in encs]
    h += [Line2D([], [], color="0.3", marker="o", mfc="white", ls="none", ms=4,
                 label="raw lon/lat (no frame)"),
          Line2D([], [], color="0.3", marker="o", ls="none", ms=4,
                 label="GEO's frame (re-fitted without labels)")]
    if r.get("baselines"):
        h.append(Line2D([], [], color="0.35", lw=0.8, ls=(0, (1, 1.5)),
                        label="line on path length + departure"))
    ns = len(res.get("seeds") or [0])
    t = TASK_NAME.get(tname, tname).replace(" (control)", "")
    fig.suptitle(f"Frame against encoding, {t} ({kind})"
                 + (f"  ({ns} seeds, bars $\\pm$1 std)" if ns > 1 else ""),
                 fontsize=8.5)
    H = fig.get_figheight()
    fig.texts[-1].set_y(1 - 0.06 / H)
    fig.texts[-1].set_va("top")
    fig.tight_layout()
    fig.subplots_adjust(top=1 - 0.92 / H)
    fig.legend(handles=h, loc="upper center", ncol=len(h), fontsize=6.1,
               frameon=False, bbox_to_anchor=(0.5, 1 - 0.24 / H),
               handletextpad=0.3, columnspacing=1.2)
    return fig


# --------------------------------------------------------------------------
# 2. summary: frame part and encoding part of the GEO-vs-GPE gap
# --------------------------------------------------------------------------
def contrasts(encs):
    """[(label, (reference row, compared row))]: positive = the second is better."""
    out = []
    for e in encs:
        out.append((f"frame, {e}:  GEO frame vs raw",
                    (f"{e} · {RAW}", f"{e} · {FRAME}")))
    if "GPE" in encs and "GEO" in encs:
        out += [("encoding, raw lon/lat:  GEO vs GPE", (f"GPE · {RAW}", f"GEO · {RAW}")),
                ("encoding, GEO frame:  GEO vs GPE", (f"GPE · {FRAME}", f"GEO · {FRAME}")),
                ("GEO vs GPE as published", (f"GPE · {RAW}", f"GEO · {FRAME}"))]
    return out


def contrast_cells(res, tname, r, conds, pairs):
    """mean signed change (%) over datasets and how many datasets agree."""
    hi = r["higher_is_better"]
    M = np.full((len(pairs), len(conds)), np.nan)
    pos = np.zeros_like(M, dtype=int)
    cnt = np.zeros_like(M, dtype=int)
    for a, (_, (ra, rb)) in enumerate(pairs):
        for c, cond in enumerate(conds):
            ch = []
            for dst in r["datasets"]:
                va, _ = value(r, tname, cond, dst, ra)
                vb, _ = value(r, tname, cond, dst, rb)
                if np.isfinite(va) and np.isfinite(vb):
                    ch.append(_change_pct(va, vb, hi))
            ch = [x for x in ch if np.isfinite(x)]
            if ch:
                M[a, c] = float(np.mean(ch))
                pos[a, c] = sum(x > 0 for x in ch)
                cnt[a, c] = len(ch)
    return M, pos, cnt


def fig_frames_summary(res):
    blocks = list(_items(res))
    if not blocks:
        return None
    encs = _encodings(res)
    pairs = [p for p in contrasts(encs) if all(x in res.get("rows", []) for x in p[1])]
    if not pairs:
        return None
    clip = 50.0
    fig, axes = plt.subplots(len(blocks), 1, squeeze=False,
                             figsize=(WIDTH_2COL, (0.28 * len(pairs) + 0.95) * len(blocks)
                                      + 0.5))
    cm = plt.get_cmap("RdBu").copy()
    cm.set_bad("0.93")
    for b, (tname, kind, r) in enumerate(blocks):
        ax = axes[b][0]
        conds = _conditions(res, r)
        M, pos, cnt = contrast_cells(res, tname, r, conds, pairs)
        im = ax.imshow(np.clip(M, -clip, clip), cmap=cm, vmin=-clip, vmax=clip,
                       aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isfinite(M[i, j]):
                    continue
                v = M[i, j]
                txt = (">+999%" if v > 999 else _pct(v)) + f"  {pos[i, j]}/{cnt[i, j]}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=5.6,
                        color="white" if abs(v) > 0.6 * clip else "black")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([_cond_title(c, tname, r).replace("\n", " ") for c in conds],
                           fontsize=5.8, rotation=12, ha="right")
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels([p[0] for p in pairs], fontsize=6)
        for y in range(1, len(pairs)):        # rule between frame and encoding rows
            if pairs[y][0].startswith("encoding") and pairs[y - 1][0].startswith("frame"):
                ax.axhline(y - 0.5, color="black", lw=0.8)
        ax.grid(False)
        t = TASK_NAME.get(tname, tname).replace(" (control)", "")
        ax.set_title(f"{t} ({kind}, {r['metric']})", fontsize=7.4)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.ax.tick_params(labelsize=5.5)
        cb.set_label("change (%), + = better", fontsize=5.8)
    fig.suptitle("Frame against encoding: where the gap between GEO and GPE comes from\n"
                 "(mean over test datasets; k/n = datasets where the change is positive)",
                 fontsize=8)
    fig.tight_layout()
    return ("fig_frames_summary", fig)


def fig_frames(res):
    figs = []
    multi = len(res.get("kinds", [])) > 1
    for tname, kind, r in _items(res):
        sfx = tname + (f"_{kind}" if multi else "")
        figs.append((f"fig_frames_{sfx}", _fig_task(res, tname, kind, r)))
    s = fig_frames_summary(res)
    if s:
        figs.append(s)
    return figs


# --------------------------------------------------------------------------
# table
# --------------------------------------------------------------------------
def tex_frames(res):
    out = []
    for tname, kind, r in _items(res):
        m, hi = r["metric"], r["higher_is_better"]
        conds = _conditions(res, r)
        heads = [_cond_title(c, tname, r).replace("\n", " ") for c in conds]
        lines = [r"\begin{table}[t]", r"\centering",
                 rf"\caption{{Frame against encoding, {_tx(tname)} ({kind}, {_tx(m)}, "
                 rf"{'higher' if hi else 'lower'} is better). Each encoding of position "
                 r"on raw longitude/latitude or in GEO's frame (re-fitted without "
                 r"labels). City / trips moved: worst score over every translation "
                 r"and rotation of the whole test city / of every test trip on its "
                 r"own. Zero-shot: mean over the other datasets as sources"
                 + (" (calibrated on a few labelled target trips)"
                    if tname == "eta" and r.get("calibrated") else "")
                 + r". Few-shot: trained from scratch on that many trajectories. "
                 r"Best per column and dataset in bold.}",
                 r"\small", r"\begin{tabular}{ll" + "r" * len(conds) + "}",
                 r"\toprule",
                 "Test dataset & Encoding & " + " & ".join(_tx(h) for h in heads) + r" \\",
                 r"\midrule"]
        rows = res.get("rows", [])
        for n in r["datasets"]:
            vals = {(rn, c): value(r, tname, c, n, rn) for rn in rows for c in conds}
            best = {}
            for c in conds:
                xs = [vals[rn, c][0] for rn in rows if np.isfinite(vals[rn, c][0])]
                best[c] = (max(xs) if hi else min(xs)) if xs else None
            for i, rn in enumerate(rows):
                cells = []
                for c in conds:
                    v, s = vals[rn, c]
                    if not np.isfinite(v):
                        cells.append("--")
                        continue
                    txt = f"{v:.3f}"
                    if best[c] is not None and abs(v - best[c]) < 5e-4:
                        txt = rf"\textbf{{{txt}}}"
                    if np.isfinite(s) and s > 0:
                        txt += rf"{{\scriptsize$\pm${s:.3f}}}"
                    cells.append(txt)
                lines.append((_tx(n) if i == 0 else "") + f" & {_tx(rn)} & "
                             + " & ".join(cells) + r" \\")
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"
        lines += [r"\end{tabular}", r"\end{table}", ""]
        out.append("\n".join(lines))
    return "\n".join(out)
