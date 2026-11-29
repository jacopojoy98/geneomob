"""Turn results JSON into manuscript figures.

    python -m geomob.figures results/ -o figures/
    python -m geomob.figures results/audit.json -o figures/ --format pdf png

File type is detected from content, not filename, so renamed or merged result
files still work. Every figure is written as PDF (for \\includegraphics) and
PNG (for quick viewing), and a `figures.tex` snippet is emitted with a ready
figure environment and caption for each one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import builders as B
from .style import save, use_paper_style

# Detection rules: (predicate on the parsed JSON, builder, default figure name)
RULES = [
    (lambda d: d.get("frames") is True and "results" in d, "frames", None),
    (lambda d: d.get("curves") is True and "datasets" in d, "curves", None),
    (lambda d: d.get("transfer") is True and "results" in d, "transfer_suite", None),
    (lambda d: d.get("relocate") is True and "datasets" in d, "relocate", None),
    (lambda d: d.get("robust") is True and "datasets" in d, "robust", None),
    (lambda d: "tasks" in d and "backbones" in d, "downstream", None),
    (lambda d: "parts" in d and "datasets" in d, "gpe_suite", None),
    (lambda d: "encoders" in d and "latitude" in d, "audit", None),
    (lambda d: "geo_rmse" in d or ("models" in d and "sizes" in d),
     "expa", None),
    (lambda d: "test_1_lattice_period" in d, "tokens", None),
    (lambda d: "models" in d and "majority_baseline" in d, "tul", None),
    (lambda d: "cells" in d and "kinds" in d, "arch", None),
    (lambda d: "runs" in d and "expected" in d, "anomaly", None),
    (lambda d: "grid" in d and "time_kinds" in d, "lambda", None),
    (lambda d: "rows" in d and "n_nodes" in d, "roadnet", None),
    (lambda d: any(isinstance(v, dict) and "zero_shot" in v
                   for v in d.values()), "transfer", None),
    (lambda d: any(isinstance(v, dict) and "MRR" in v for v in d.values()),
     "similarity", None),
    (lambda d: any(isinstance(v, dict) and "radius_of_gyration" in v
                   for v in d.values()), "probe", None),
]

CAPTIONS = {
    "fig_relocate":
        "Relocated-city test. Each model is trained once on the city where it "
        "is; the test city is then moved as a rigid body to another latitude, "
        "turned about its centre, or shifted east, which leaves every distance "
        "and angle on the ground unchanged. Nothing is retrained. Colour is the "
        "encoding (GPE orange, GEO blue); line style is the frame: dotted with "
        "hollow markers keeps the coordinates of the training city, solid with "
        "filled markers re-fits the frame (origin and axes) on the moved city "
        "without labels. The leftmost point of each panel is the city in place; "
        "bands are $\\pm$1 standard deviation over seeds. GPE in the re-fitted "
        "frame is a diagnostic that separates the effect of the frame from that "
        "of the encoding.",
    "fig_relocate_similarity":
        "Relocated-city test on trajectory similarity, the control task: "
        "queries and database move together, so the ground-truth ranking is "
        "unchanged and only a model that reads absolute position can change "
        "its answer. Encoding and line style as in the main relocation figure.",
    "fig_relocate_all":
        "Relocated-city test with every variant (appendix). Besides the four "
        "main lines: GEO with only the origin re-fitted (axes kept), and GPE "
        "with its bounding box remapped onto the moved city, an ablation that "
        "aligns GPE's coordinate range without changing its encoding.",
    "fig_relocate_summary":
        "Relocated-city test, summary. For each task (row) and dataset "
        "(column), every method's score with the city in place (filled) and "
        "its worst score over all moves (hollow), with the relative change; "
        "red marks a loss above 5\\%. A method that does not depend on where "
        "the city is has the two points on top of each other.",
    "fig_ablation_indomain":
        "Channel ablation in domain. Each cell is the change of the task "
        "metric when one channel is removed from GEO (rows starting with "
        "a minus sign) or when GEO keeps only that channel, relative to GEO "
        "with every channel, in percent and signed so that negative means "
        "worse: red rows are channels the task relies on. Every variant "
        "computes the full token and drops the columns of the removed "
        "channels, so the remaining channels are exactly those of the full "
        "model. The speed channel is split into speed proper and the step "
        "duration (the sampling interval of the device). Second line: one "
        "standard deviation over seeds of the paired change. n/a: the task's "
        "GEO has no such channel (no speed for travel-time estimation, no "
        "time or speed for similarity).",
    "fig_ablation_robust":
        "Channel ablation under translations and rotations. Left: change "
        "on the untransformed test set; right: change of the worst score "
        "over every transformation. When the whole city is moved, every GEO "
        "variant re-fits its frame and is invariant by construction, so the "
        "two sides agree; when trips are moved one by one, the right side "
        "shows which channels survive without a common frame.",
    "fig_ablation_transfer":
        "Channel ablation across datasets. Left: change in domain (trained "
        "and tested on the same dataset); right: change zero-shot (trained "
        "on the source, applied to the target with the frame re-fitted and "
        "no target labels). A channel that helps in domain but hurts "
        "zero-shot is one the model uses to memorise the training city.",
    "fig_transfer_suite":
        "Transfer across datasets. Rows are target datasets, panels are "
        "source datasets. Left of the vertical rule: the model trained on the "
        "target itself (in domain), the reference. Right of it: the model "
        "trained on the source, applied to the target without any target "
        "label (zero-shot), then fine-tuned on growing budgets of the "
        "target's training data (numbers of trajectories, or a share of the "
        "training split). For travel time, \"calib.\" is the zero-shot model "
        "with its predictions mapped to minutes by a line fitted on a few "
        "labelled target trips. GPE (orange, dotted, hollow) is the published "
        "method on raw longitude and latitude; GEO (blue, solid, filled) uses "
        "every channel the task allows, in a frame at the city anchor "
        "(re-fitted only when the city changes), with steps read in units of "
        "the corpus' median step. Every training keeps its best epoch on a "
        "validation part of its own budget. Bands and error bars: $\\pm$1 "
        "standard deviation over seeds. Panels titled \"all others\" train "
        "one model on every other dataset at once (each read in its own "
        "frame) and transfer it to the target. Grey dotted line (travel "
        "time): a least-squares line on path length and departure time "
        "fitted on the whole target.",
    "fig_transfer_suite_eta_rank":
        "Transfer across datasets, travel-time estimation in rank correlation "
        "(Spearman) between predicted and true travel times: whether a model "
        "puts the trips of the target city in the right order, independently "
        "of the scale of its predictions (which zero-shot cannot know). "
        "Layout as in the travel-time figure.",
    "fig_transfer_suite_all":
        "Transfer across datasets with the from-scratch baseline (appendix). "
        "Rows are the target dataset, columns the source. Solid lines: source "
        "model fine-tuned on growing budgets of the target; dotted lines "
        "with hollow markers: a fresh model trained on the same budget, so "
        "the gap between the two is what the source contributed. Thin dashed "
        "lines: trained on the whole target.",
    "fig_transfer_suite_matrix":
        "Zero-shot transfer: the share of the in-domain score that each method "
        "keeps when trained on the source (row) and applied to the target "
        "(column) without target labels; 100 means nothing is lost. For "
        "lower-is-better metrics the ratio is in-domain over zero-shot; travel "
        "time uses the calibrated zero-shot model. The row \"all others\" is "
        "the model trained on every other dataset at once. Right: GEO minus "
        "GPE in percentage points (blue: GEO keeps more).",
    "fig_transfer_suite_summary":
        "Transfer across datasets, summary. For every source-target pair "
        "(row) and task (column): each method's score when trained on the "
        "target itself (dot) and when trained on the source and applied "
        "zero-shot (ring), with the relative change; red marks a loss above "
        "5\\%.",
    "fig_frames":
        "Frame against encoding. Each encoding of position (colour: GPE, the "
        "coordinates themselves (XY), GEO's lattice) is fed either raw "
        "longitude and latitude (hollow, left) or coordinates in GEO's frame, "
        "re-fitted on each city without labels (filled, right); spatial "
        "channels only (travel time: plus the path length). Rows are test "
        "datasets; columns are conditions: in domain; the whole test city "
        "translated or rotated (worst over the sweep); every test trip moved "
        "on its own (worst over the sweep), where no frame can follow; the "
        "model trained on each other dataset and applied without labels (mean "
        "over sources; travel time calibrated on a few labelled trips); and "
        "trained from scratch on a few trajectories. The vertical gap between "
        "the two markers of an encoding is the effect of the frame; the gaps "
        "between filled markers are the effect of the encoding. Travel time: "
        "the dotted grey line is a least-squares line on path length and "
        "departure time. Bars: $\\pm$1 standard deviation over seeds.",
    "fig_frames_summary":
        "Where the gap between GEO and GPE comes from. Each cell is the "
        "relative change of the task metric (signed so that positive is "
        "better) for one contrast (row) under one condition (column), "
        "averaged over test datasets; $k/n$: the number of datasets where it "
        "is positive. Rows above the rule change only the coordinates (raw "
        "longitude and latitude to GEO's frame) for a fixed encoding; rows "
        "below it change only the encoding for fixed coordinates; the last "
        "row is GEO against GPE as published. Colours saturate at "
        "$\\pm$50\\%.",
    "fig_curves":
        "Learning curves in domain. Each encoder is trained from scratch on "
        "the number of training trajectories on the horizontal axis (log "
        "scale) and tested on the same test set throughout; every run keeps "
        "its best epoch on a validation part of its own budget and takes at "
        "least a fixed number of optimisation steps. Grey lines are the "
        "task's baselines refitted on the same budgets (travel time: least "
        "squares on path length and departure time; mode detection: "
        "hand-crafted kinematic features with logistic regression; "
        "trajectory-user linking: majority class and chance). Bands: "
        "$\\pm$1 standard deviation over seeds.",
    "fig_curves_summary":
        "Sample efficiency, summary: the relative change of GEO against GPE "
        "(positive = GEO better) for every task and dataset (row) at every "
        "training budget (column). An asterisk and bold type mark gaps larger "
        "than one standard deviation over seeds. Colours saturate at "
        "$\\pm$30\\%.",
    "fig_robust":
        "Robustness to rigid motions. Each model is trained once; the test set "
        "is then translated, rotated, or both, which changes no distance, "
        "angle, duration or speed on the ground. GPE (orange, dotted, hollow) "
        "is the published method: fixed frequencies on raw longitude and "
        "latitude, spatial channels only. GEO (blue, solid, filled) uses every "
        "channel (location, displacement, time and speed, where the task "
        "allows) and, when the whole city is moved, re-fits its frame on the "
        "moved data without labels. The leftmost point of each panel is the "
        "untransformed test set; bands are $\\pm$1 standard deviation over "
        "seeds. Nothing is retrained.",
    "fig_robust_summary":
        "Robustness to rigid motions, summary. For each task (column) and "
        "dataset and model (row), every method's score on the untransformed "
        "test set (dot) and its worst score over all translations, rotations "
        "and their combinations (ring), with the relative change; red marks a "
        "loss above 5\\%.",
    "fig_paired":
        "GEO against GPE with matched channels, one row per setting (dataset, "
        "task, sequence model, metric). The point is the mean relative "
        "improvement of GEO over seeds, the bar its 95\\% interval; filled "
        "points are significant in a paired $t$-test over seeds after Holm "
        "correction across all settings.",
    "fig_by_dataset":
        "The same task on every dataset, one panel per dataset. Bars are the "
        "encoders, hatching the sequence model; grey lines are the task's "
        "baselines fitted on the same training split. Each panel has its own "
        "scale: compare encoders within a panel, not heights across panels.",
    "fig_similarity_by_dataset":
        "Local trajectory-similarity metrics for each dataset separately "
        "(the averages over datasets are in the GPE-layout table).",
    "fig_cd":
        "Critical-difference diagram. Methods are ranked within each block "
        "(one dataset, task, sequence model and metric; rank 1 is best) and "
        "placed at their average rank. Methods joined by a thick bar are not "
        "significantly different (Nemenyi test, $\\alpha=0.05$); the CD bar "
        "shows the rank gap needed for significance. Blocks that share a "
        "dataset are not independent, so the test is indicative.",
    "fig_equivariance_error":
        "Encoder equivariance error under translation and rotation, measured "
        "against the analytic representation where one exists and against the "
        "best-fit orthogonal representation otherwise. GPE is already exactly "
        "translation-equivariant; the displacement channel adds exact rotation "
        "equivariance.",
    "fig_latitude":
        "Distortion of each code when the same trip, with its metric shape "
        "preserved, is relocated to a different latitude. Dotted lines re-fit "
        "the encoder's local frame, which is available to metric codes and not "
        "to angular ones.",
    "fig_noise":
        "Stability of each code under positional noise. Encoders whose finest "
        "wavelength falls below the GPS error floor decorrelate.",
    "fig_experiment_a":
        "Downstream-task error against training-set size, and equivariance "
        "error of the prediction and of the attribution map under rotation of "
        "the input. Backbone, head and optimisation are identical across rows; "
        "only the tokenizer changes. Greyed rows never beat the constant "
        "predictor and are not usable as a comparison.",
    "fig_experiment_a_destination":
        "Destination prediction: given the observed prefix of a trip, predict "
        "the remaining displacement. The target rotates with the input, so the "
        "required behaviour is equivariance, $\\rho=R_\\theta$. Left: error "
        "against training-set size, with the constant predictor marked. Right: "
        "relative error of the prediction and of the attribution map under "
        "rotation. Backbone, head and optimisation are identical across rows; "
        "only the tokenizer changes.",
    "fig_experiment_a_eta":
        "Arrival-time estimation: given the observed prefix of a trip, predict "
        "the remaining travel time. The target is unchanged by rotation, so "
        "the required behaviour is invariance, $\\rho=I$. Otherwise identical "
        "in setup to the destination task, and reported alongside it because a "
        "construction tested on only one symmetry type is under-tested.",
    "fig_architectures_": None,
    "fig_token_identity":
        "Discrete-token preservation under translation. An equivariant code "
        "preserves its token exactly when the translation is a lattice period "
        "(left) and is not expected to otherwise (right).",
    "fig_equivariant_codebook":
        "Equivariance of the discrete tokens. Left: measured agreement with "
        "the permutation predicted by $\\rho(v)$, against translation "
        "magnitude; translations that are multiples of the cell size are exact "
        "by construction. Right: agreement of the induced index map on points "
        "it was not fitted on, which distinguishes a group action from an "
        "empirical coincidence.",
    "fig_gauge_defect":
        "Deviation of the separable-warp regime from its first-order gauge "
        "prediction, against the predicted quadratic law. Below the shaded "
        "region the measurement is limited by the resolution of the "
        "interpolant rather than by the construction.",
    "fig_probe":
        "Held-out probe $R^2$ for mobility statistics recovered from pooled "
        "tokens. Each channel loses what it was designed to lose and the "
        "concatenation recovers both.",
    "fig_similarity":
        "Trajectory-similarity performance under the odd/even self-similarity "
        "protocol.",
    "fig_transfer":
        "Transfer to an unseen corpus under three regimes. The claim under "
        "test is that re-fitting only the geography-dependent scale field "
        "closes most of the gap between zero-shot and full fine-tuning.",
    "fig_architectures":
        "Tokenizer performance across sequence architectures. A stable "
        "ordering across backbones indicates that the effect belongs to the "
        "representation rather than to an interaction with one model.",
    "fig_roadnetwork":
        "Road-network vertex features evaluated by HR@10 against "
        "network-aware ground-truth distances. Concatenated rows split the "
        "dimension between the two feature sources so that the comparison is "
        "not a capacity increase.",
    "fig_anomaly":
        "Anomaly detection AUROC by type. Rows below the rule are one-line "
        "statistical detectors, included as a guard: where one of them matches "
        "the tokenizer, that column says nothing about the representation.",
    "fig_anomaly_orientation":
        "Orientation control. A 45-degree rotation breaks alignment with a "
        "square street grid while a 90-degree rotation preserves it, and both "
        "displace absolute positions equally, so only a positive gap between "
        "them is evidence of genuine orientation sensitivity.",
    "fig_lambda":
        "Left: retrieval fidelity against the spatial/temporal blending weight "
        "of the ground truth. Right: relative drift of the embedding when every "
        "timestamp is shifted by one week, a period of the cyclic group.",
    "fig_downstream_tul":
        "Trajectory-user linking with each encoding fed to an LSTM or a "
        "Transformer. Dashed lines are the majority-class and random baselines.",
    "fig_downstream_eta":
        "Travel-time estimation. Recordings are cut into trips at stays (at "
        "least five minutes within 100 m), so that waiting time is not part of "
        "a trip; paths are resampled at a fixed arc-length step and the time "
        "channel carries only the departure time, so neither the number of "
        "points nor the timestamps reveal the duration. Every encoder also "
        "receives the path length, which mean pooling would otherwise hide. "
        "Dashed lines: a constant and a least-squares line on path length "
        "and departure time, fitted on the same training trips.",
    "fig_downstream_mode":
        "Transportation-mode detection on the labelled GeoLife users, "
        "user-disjoint split, with a hand-crafted kinematic baseline.",
    "fig_downstream_mode_per_class":
        "Per-class F1 for mode detection.",
    "fig_downstream_anomaly":
        "Anomaly detection AUROC per injected type, for an autoencoder trained "
        "on clean trajectories only. Rows below the rule are one-line "
        "statistical detectors.",
    "fig_gpe_local":
        "Local trajectory-similarity metrics averaged over datasets, per "
        "backbone (layout of GPE Tables 4 and 8).",
    "fig_gpe_global":
        "Zero-shot cross-dataset MRR: train on the row, test on the column; "
        "the diagonal is the local result.",
    "fig_gpe_time":
        "Training time, split into position fitting and model training.",
    "fig_gpe_dims":
        "Local MRR as the embedding size varies.",
    "fig_gpe_road":
        "Road-network HR@10 with vertex features from node2vec, GPE, GEO or "
        "their half-dimension concatenation, supervised inside an ST2Vec-style "
        "model.",
    "fig_tul":
        "Trajectory-user linking accuracy, reported against the majority-class "
        "baseline.",
}


TABLES: list[str] = []      # LaTeX tables collected while building figures


def build_from(path: Path):
    """Return (name, figure) pairs for one results file."""
    data = json.loads(Path(path).read_text())
    stem = Path(path).stem
    for pred, kind, _ in RULES:
        try:
            if not pred(data):
                continue
        except Exception:
            continue
        if kind == "frames":
            from . import builders_frames as F
            TABLES.append(F.tex_frames(data))
            return F.fig_frames(data)
        if kind == "curves":
            from . import builders_curves as K
            TABLES.append(K.tex_curves(data))
            return K.fig_curves(data)
        if kind == "transfer_suite":
            from . import builders_ablation as A
            from . import builders_transfer as T
            TABLES.append(T.tex_transfer(data))
            TABLES.append(A.tex_ablation(A.transfer_panels(data),
                                         "Channel ablation across datasets,"))
            return T.fig_transfer(data) + A.fig_ablation_transfer(data)
        if kind == "robust":
            from . import builders_ablation as A
            from . import builders_compare as C
            TABLES.append(C.tex_robust(data))
            TABLES.append(A.tex_ablation(A.robust_panels(data),
                                         "Channel ablation under rigid motions,"))
            return C.fig_robust(data) + A.fig_ablation_robust(data)
        if kind == "relocate":
            from . import builders_compare as C
            TABLES.append(C.tex_relocate(data))
            return C.fig_relocate(data)
        if kind == "downstream":
            from . import builders_suite as S
            TABLES.append(S.tex_downstream(data))
            return S.fig_downstream(data)
        if kind == "gpe_suite":
            from . import builders_suite as S
            TABLES.append(S.tex_gpe_suite(data))
            return S.fig_gpe_suite(data)
        if kind == "audit":
            return (B.fig_equivariance_error(data) + B.fig_latitude(data)
                    + B.fig_noise(data))
        if kind == "expa":
            return B.fig_experiment_a(data)
        if kind == "tokens":
            return (B.fig_token_identity(data) + B.fig_gauge_defect(data)
                    + B.fig_equivariant_codebook(data))
        if kind == "tul":
            return B.fig_tul(data)
        if kind == "arch":
            return B.fig_architectures(data)
        if kind == "anomaly":
            return B.fig_anomaly(data)
        if kind == "lambda":
            return B.fig_lambda(data)
        if kind == "roadnet":
            return B.fig_roadnetwork(data)
        if kind == "transfer":
            return B.fig_transfer(data, name=f"fig_{stem}")
        if kind == "similarity":
            return B.fig_similarity(data, name=f"fig_{stem}")
        if kind == "probe":
            return B.fig_probe(data)
    return []


def caption_for(name: str) -> str:
    """Longest-prefix lookup, so content-tagged names still find a caption.

    Figure names carry a discriminator (`fig_experiment_a_destination`,
    `fig_roadnetwork_osm`) so that two runs of the same experiment do not
    overwrite each other; captions are keyed on the base name.
    """
    hits = [k for k in CAPTIONS if name.startswith(k)]
    return CAPTIONS[max(hits, key=len)] if hits else name.replace("_", " ")


def write_tex(names, out_dir: Path, width=r"\linewidth"):
    lines = ["% Generated by geomob.figures -- paste into the manuscript.",
             "% Requires \\usepackage{graphicx}.", ""]
    for n in names:
        cap = caption_for(n)
        lines += [r"\begin{figure}[t]", r"  \centering",
                  rf"  \includegraphics[width={width}]{{figures/{n}.pdf}}",
                  rf"  \caption{{{cap}}}", rf"  \label{{{n.replace('_', ':')}}}",
                  r"\end{figure}", ""]
    (out_dir / "figures.tex").write_text("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="geomob.figures",
        description="Build manuscript figures from experiment results JSON.")
    p.add_argument("inputs", nargs="+",
                   help="results .json files, or a directory of them")
    p.add_argument("-o", "--out-dir", default="figures")
    p.add_argument("--format", nargs="+", default=["pdf", "png"])
    p.add_argument("--font", default="serif", choices=["serif", "sans-serif"])
    p.add_argument("--base-font-size", type=float, default=8.0)
    p.add_argument("--no-tex", action="store_true",
                   help="skip writing the figures.tex snippet")
    args = p.parse_args(argv)

    use_paper_style(font=args.font, base=args.base_font_size)
    out = Path(args.out_dir)

    files = []
    for i in args.inputs:
        q = Path(i)
        files += sorted(q.glob("*.json")) if q.is_dir() else [q]

    # Build everything first, then resolve name clashes, so that a batch
    # containing two runs of the same experiment writes both rather than
    # silently overwriting one with the other.
    pending = []
    for f in files:
        try:
            figs = build_from(f)
        except Exception as e:  # a malformed file should not kill the batch
            print(f"  ! {f.name}: {type(e).__name__}: {e}")
            continue
        if not figs:
            print(f"  - {f.name}: no figure builder matched")
            continue
        pending += [(f, name, fig) for name, fig in figs]

    # cross-file comparison: per-dataset panels and critical-difference
    # diagrams need every results file of the batch at once
    try:
        from . import builders_compare as C
        parsed = []
        for f in files:
            try:
                parsed.append(json.loads(Path(f).read_text()))
            except Exception:
                pass
        cfigs, ctabs = C.build(parsed, out)
        pending += [(Path("comparison"), name, fig) for name, fig in cfigs]
        TABLES.extend(t for t in ctabs if t)
    except Exception as e:  # never lose the per-file figures to this
        import traceback
        traceback.print_exc()
        print(f"  ! comparison figures: {type(e).__name__}: {e}")

    seen: dict[str, int] = {}
    for _, name, _ in pending:
        seen[name] = seen.get(name, 0) + 1

    written, used = [], set()
    for f, name, fig in pending:
        final = name
        if seen[name] > 1:                       # disambiguate by source file
            final = f"{name}__{f.stem}"
            while final in used:
                final += "_x"
            print(f"    (name clash on '{name}' -> '{final}')")
        used.add(final)
        paths = save(fig, out, final, formats=tuple(args.format))
        written.append(final)
        print(f"  + {f.name} -> {', '.join(p.name for p in paths)}")

    if TABLES:
        (out / "tables.tex").write_text(
            "% Generated by geomob.figures -- requires \\usepackage{booktabs}.\n\n"
            + "\n".join(t for t in TABLES if t))
        print(f"wrote {sum(1 for t in TABLES if t)} table group(s) to {out}/tables.tex")
    if written and not args.no_tex:
        write_tex(written, out)
        print(f"\nwrote {len(written)} figures to {out}/ "
              f"and a LaTeX snippet in {out}/figures.tex")
    return written


if __name__ == "__main__":
    main()
