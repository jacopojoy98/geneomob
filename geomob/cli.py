"""Command-line entry point.

    python -m geomob.cli selfcheck  # verify the install is complete and current
    python -m geomob.cli config --write geomob.toml   # hyperparameter template
    python -m geomob.cli gpe_suite --config geomob.toml
    python -m geomob.cli datasets   --paths geolife=/data/Geolife
    python -m geomob.cli run_all    --paths geolife=/data/Geolife porto=/data/porto.csv
    python -m geomob.cli audit      --dataset synthetic
    python -m geomob.cli tokens     --dataset porto --path /data/porto.csv
    python -m geomob.cli probe      --dataset synthetic
    python -m geomob.cli exp_a      --device cpu
    python -m geomob.cli benchmark  --dataset porto --epochs 5
    python -m geomob.cli transfer   --src tdrive --dst porto
    python -m geomob.cli transfer   --src porto --dst-lat 0     # latitude test

`audit`, `tokens` and `probe` need only numpy; the rest need torch.
"""
from __future__ import annotations

import argparse

if not hasattr(argparse, "BooleanOptionalAction"):   # Python < 3.9
    class _BooleanOptionalAction(argparse.Action):
        """--flag / --no-flag (backport of argparse.BooleanOptionalAction)."""

        def __init__(self, option_strings, dest, default=None, type=None,
                     choices=None, required=False, help=None, metavar=None):
            opts = []
            for o in option_strings:
                opts.append(o)
                if o.startswith("--"):
                    opts.append("--no-" + o[2:])
            super().__init__(option_strings=opts, dest=dest, nargs=0,
                             default=default, type=type, choices=choices,
                             required=required, help=help, metavar=metavar)

        def __call__(self, parser, namespace, values, option_string=None):
            if option_string in self.option_strings:
                setattr(namespace, self.dest, not option_string.startswith("--no-"))

        def format_usage(self):
            return " | ".join(self.option_strings)

    argparse.BooleanOptionalAction = _BooleanOptionalAction
import sys


def _csv_kw(dataset, args):
    """Loader options that only apply to a raw CSV corpus."""
    if dataset != "csv":
        return {}
    return {"group_col": getattr(args, "group_col", None),
            "gap_min": getattr(args, "gap_min", 10.0)}


def main(argv=None):
    p = argparse.ArgumentParser(prog="geomob")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--dataset", default="synthetic",
                        help="synthetic, synthetic_hard, csv, porto, tdrive, "
                             "geolife, roma, ais")
        sp.add_argument("--path", default=None,
                        help="file or directory for the dataset; required for "
                             "--dataset csv")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--out", default=None)

    sub.add_parser("selfcheck", help="check every module imports (catches "
                                     "old / partially copied installs)")

    dst = sub.add_parser("datasets", help="which datasets are found, and where")
    dst.add_argument("--paths", nargs="*", default=[],
                     help="name=path pairs; otherwise DATA_<NAME> env vars")
    dst.add_argument("--load", action="store_true",
                     help="actually load each found dataset (slower, but "
                          "catches empty / malformed data)")
    dst.add_argument("--max-traj", type=int, default=2000)

    ra = sub.add_parser("run_all", help="gpe_suite + downstream + synthetic "
                                        "anomaly + figures on the available data")
    ra.add_argument("--paths", nargs="*", default=[],
                    help="name=path pairs; otherwise DATA_<NAME> env vars")
    ra.add_argument("--datasets", nargs="+",
                    default=["tdrive", "porto", "roma", "ais", "geolife"])
    ra.add_argument("--steps", nargs="+",
                    default=["gpe_suite", "downstream", "relocate",
                             "anomaly_synth", "figures"],
                    choices=["gpe_suite", "downstream", "relocate", "robust",
                             "anomaly_synth", "figures"],
                    help="robust is available but not in the default list")
    ra.add_argument("--out-dir", default="results")
    ra.add_argument("--fig-dir", default="figures")
    ra.add_argument("--quick", action="store_true",
                    help="tiny sizes / 1 epoch: checks the pipeline end to end")
    ra.add_argument("--seeds", type=int, nargs="+", default=[0])
    ra.add_argument("--device", default="cpu")

    insp = sub.add_parser("inspect", help="corpus stats + recommended "
                                          "hyperparameters for your CSV")
    insp.add_argument("--path", required=True)
    insp.add_argument("--group-col", default=None)
    insp.add_argument("--min-len", type=int, default=20)
    insp.add_argument("--gap-min", type=float, default=10.0)
    insp.add_argument("--out", default=None)

    figs = sub.add_parser("figures", help="build manuscript figures from "
                                          "results JSON")
    figs.add_argument("inputs", nargs="+")
    figs.add_argument("-o", "--out-dir", default="figures")
    figs.add_argument("--format", nargs="+", default=["pdf", "png"])
    figs.add_argument("--font", default="serif",
                      choices=["serif", "sans-serif"])

    arch = sub.add_parser("architectures",
                          help="GPE Sec 5.5: tokenizer x backbone ablation")
    arch.add_argument("--dataset", default="synthetic_hard")
    arch.add_argument("--path", default=None)
    arch.add_argument("--which", nargs="+",
                      default=["gpe", "geo_spatial", "grid", "xy"])
    arch.add_argument("--kinds", nargs="+",
                      default=["lstm", "transformer", "gnn"],
                      choices=["lstm", "transformer", "gnn"])
    arch.add_argument("--n-train", type=int, default=2000)
    arch.add_argument("--n-test", type=int, default=600)
    arch.add_argument("--epochs", type=int, default=3)
    arch.add_argument("--transfer-lat", type=float, default=None)
    arch.add_argument("--split", default="user", choices=["user", "trip"])
    arch.add_argument("--group-col", default=None)
    arch.add_argument("--gap-min", type=float, default=10.0)
    arch.add_argument("--device", default="cpu")
    arch.add_argument("--seed", type=int, default=0)
    arch.add_argument("--out", default=None)

    road = sub.add_parser("roadnetwork",
                          help="GPE Sec 5.5: vertex features on a road network")
    road.add_argument("--dataset", default="synthetic_hard")
    road.add_argument("--path", default=None)
    road.add_argument("--graph-path", default=None,
                      help="OSM .graphml or place name (needs osmnx); "
                           "otherwise the network is induced from the trips")
    road.add_argument("--cell-m", type=float, default=200.0)
    road.add_argument("--dim", type=int, default=128)
    road.add_argument("--n-train", type=int, default=1500)
    road.add_argument("--n-test", type=int, default=200)
    road.add_argument("--epochs", type=int, default=4)
    road.add_argument("--k", type=int, default=10)
    road.add_argument("--measures", nargs="+",
                      default=["TP", "DITA", "LCRS", "NetERP"],
                      choices=["TP", "DITA", "LCRS", "NetERP"])
    road.add_argument("--split", default="user", choices=["user", "trip"])
    road.add_argument("--group-col", default=None)
    road.add_argument("--gap-min", type=float, default=10.0)
    road.add_argument("--device", default="cpu")
    road.add_argument("--seed", type=int, default=0)
    road.add_argument("--out", default=None)

    def eta_opts(sp):
        """Travel-time protocol options, the same on every command with ETA."""
        sp.add_argument("--eta-length-feature", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="travel time: give every encoder the path length (one "
                             "extra column, log(1 + km)); the sequence models average "
                             "over tokens and would otherwise not see it")
        sp.add_argument("--eta-split-stops-min", type=float, default=5.0,
                        help="travel time: cut trajectories where the object stays "
                             "within --eta-stop-radius-m for at least this many "
                             "minutes, so a trip is a trip (0 = off)")
        sp.add_argument("--eta-stop-radius-m", type=float, default=100.0,
                        help="travel time: radius of a stop (metres)")

    ds = sub.add_parser(
        "downstream",
        help="encoders x backbones on TUL / ETA / mode / anomaly (GeoLife)")
    ds.add_argument("--dataset", default="geolife")
    ds.add_argument("--path", default=None)
    ds.add_argument("--tasks", nargs="+", default=["tul", "eta", "mode", "anomaly"],
                    choices=["similarity", "tul", "eta", "mode", "anomaly"],
                    help="similarity (GPE's local protocol) runs only when listed")
    ds.add_argument("--encoders", nargs="+",
                    default=["gpe", "gpe_ts", "geo", "geo_ts"],
                    choices=["gpe", "gpe_ts", "geo", "geo_ts"])
    ds.add_argument("--backbones", nargs="+", default=["lstm", "transformer"],
                    choices=["lstm", "transformer", "gnn"])
    ds.add_argument("--seeds", type=int, nargs="+", default=[0])
    ds.add_argument("--epochs", type=int, default=10)
    ds.add_argument("--bs", type=int, default=64)
    ds.add_argument("--lr", type=float, default=1e-3)
    ds.add_argument("--max-traj", type=int, default=20000)
    ds.add_argument("--min-trips", type=int, default=10,
                    help="TUL: users with fewer trajectories are dropped")
    ds.add_argument("--eta-step-m", type=float, default=30.0)
    ds.add_argument("--mode-split", default="user", choices=["user", "trip"])
    ds.add_argument("--anomaly-rate", type=float, default=0.28)
    ds.add_argument("--severity", type=float, default=1.0)
    ds.add_argument("--eta-max-min", type=float, default=180.0,
                    help="ETA: trips longer than this (minutes) are dropped")
    ds.add_argument("--z-dim", type=int, default=16,
                    help="anomaly: autoencoder bottleneck size")
    ds.add_argument("--k", type=int, default=10,
                    help="anomaly: neighbours for the latent kNN score")
    ds.add_argument("--sim-n-test", type=int, default=2000,
                    help="similarity: number of test trajectories")
    ds.add_argument("--ablations", default="none", choices=["none", "drop", "only", "both"],
                    help="channel ablation of GEO with every channel (geo_ts): drop = "
                         "leave one channel out, only = one channel alone; results "
                         "go under 'ablation' in the results file")
    eta_opts(ds)
    ds.add_argument("--device", default="cpu")
    ds.add_argument("--out", default=None)

    gs = sub.add_parser("gpe_suite",
                        help="every facet of GPE's evaluation (Tables 4, 6, 8, 9)")
    gs.add_argument("--datasets", nargs="+",
                    default=["tdrive", "porto", "roma", "ais", "geolife"])
    gs.add_argument("--paths", nargs="*", default=[],
                    help="name=path pairs; otherwise DATA_<NAME> env vars are used")
    gs.add_argument("--parts", nargs="+",
                    default=["local_global", "dims", "arch", "road"],
                    choices=["local_global", "dims", "arch", "road"])
    gs.add_argument("--encoders", nargs="+", default=["gpe", "geo"],
                    choices=["gpe", "geo", "xy", "grid", "fourier", "space2vec"])
    gs.add_argument("--kinds", nargs="+", default=["lstm", "transformer", "gnn"],
                    choices=["lstm", "transformer", "gnn"])
    gs.add_argument("--n-train", type=int, default=None)
    gs.add_argument("--n-test", type=int, default=5000)
    gs.add_argument("--split", default="gpe", choices=["gpe", "user", "trip"])
    gs.add_argument("--max-traj", type=int, default=20000)
    gs.add_argument("--epochs", type=int, default=5)
    gs.add_argument("--bs", type=int, default=128)
    gs.add_argument("--lr", type=float, default=1e-3)
    gs.add_argument("--dims", type=int, nargs="+", default=[32, 64, 128, 256])
    gs.add_argument("--road-dataset", default=None)
    gs.add_argument("--road-n-train", type=int, default=300)
    gs.add_argument("--road-n-test", type=int, default=150)
    gs.add_argument("--road-epochs", type=int, default=6)
    gs.add_argument("--road-lambda", type=float, default=0.5)
    gs.add_argument("--cell-m", type=float, default=200.0)
    gs.add_argument("--graph-path", default=None)
    gs.add_argument("--seeds", type=int, nargs="+", default=[0])
    gs.add_argument("--device", default="cpu")
    gs.add_argument("--out", default=None)

    anom = sub.add_parser("anomaly",
                          help="channel-aligned anomaly detection")
    anom.add_argument("--dataset", default="synthetic_hard")
    anom.add_argument("--path", default=None)
    anom.add_argument("--which", nargs="+",
                      default=["geo_c4", "geo_speed", "geo_full", "geo_spatial",
                               "disp_only", "radial_only", "time_only", "gpe",
                               "grid"])
    anom.add_argument("--rate", type=float, default=0.28)
    anom.add_argument("--severities", type=float, nargs="+",
                      default=[1.0, 0.5, 0.25])
    anom.add_argument("-k", type=int, default=10)
    anom.add_argument("--n-train", type=int, default=2000)
    anom.add_argument("--n-test", type=int, default=1000)
    anom.add_argument("--split", default="user", choices=["user", "trip"])
    anom.add_argument("--group-col", default=None)
    anom.add_argument("--gap-min", type=float, default=10.0)
    anom.add_argument("--seed", type=int, default=0)
    anom.add_argument("--out", default=None)

    lam = sub.add_parser("lambda",
                         help="ST2Vec-style lambda sweep over the "
                              "spatial/temporal ground truth")
    lam.add_argument("--dataset", default="synthetic_hard")
    lam.add_argument("--path", default=None)
    lam.add_argument("--measure", default="TP",
                     choices=["TP", "DITA", "LCRS", "NetERP"])
    lam.add_argument("--lambdas", type=float, nargs="+",
                     default=[1.0, 0.75, 0.5, 0.25, 0.0])
    lam.add_argument("--time-kinds", nargs="+",
                     default=["none", "raw", "time2vec", "cyclic"],
                     choices=["none", "raw", "time2vec", "cyclic"])
    lam.add_argument("--temporal-mode", default="cyclic",
                     choices=["cyclic", "absolute"])
    lam.add_argument("--shift-test-h", type=float, default=168.0)
    lam.add_argument("--n-train", type=int, default=400)
    lam.add_argument("--n-test", type=int, default=200)
    lam.add_argument("--cell-m", type=float, default=200.0)
    lam.add_argument("--epochs", type=int, default=8)
    lam.add_argument("-k", type=int, default=10)
    lam.add_argument("--split", default="user", choices=["user", "trip"])
    lam.add_argument("--group-col", default=None)
    lam.add_argument("--gap-min", type=float, default=10.0)
    lam.add_argument("--device", default="cpu")
    lam.add_argument("--seed", type=int, default=0)
    lam.add_argument("--out", default=None)

    tul = sub.add_parser("tul", help="trajectory-user linking (any corpus with "
                                     "user ids); see also `downstream`")
    tul.add_argument("--dataset", default="csv")
    tul.add_argument("--path", default=None)
    tul.add_argument("--which", nargs="+",
                     default=["gpe", "geo_spatial", "geo_full", "grid"])
    tul.add_argument("--split", default="day", choices=["day", "trip"])
    tul.add_argument("--epochs", type=int, default=15)
    tul.add_argument("--group-col", default=None)
    tul.add_argument("--gap-min", type=float, default=10.0)
    tul.add_argument("--device", default="cpu")
    tul.add_argument("--seed", type=int, default=0)
    tul.add_argument("--out", default=None)

    common(sub.add_parser("audit"))
    common(sub.add_parser("tokens"))
    common(sub.add_parser("probe"))

    a = sub.add_parser("exp_a", help="equivariance + sample efficiency on a "
                                     "real downstream task")
    a.add_argument("--dataset", default="synthetic")
    a.add_argument("--path", default=None)
    a.add_argument("--task", default="destination",
                   choices=["destination", "eta"])
    a.add_argument("--which", nargs="+",
                   default=["gpe", "geo_spatial", "grid", "xy", "fourier",
                            "space2vec"])
    a.add_argument("--prefix", type=float, default=0.7,
                   help="fraction of each trip that is observed")
    a.add_argument("--n-test", type=int, default=600)
    a.add_argument("--kind", default="lstm", choices=["lstm", "transformer"])
    a.add_argument("--split", default="user", choices=["user", "trip"])
    a.add_argument("--group-col", default=None)
    a.add_argument("--gap-min", type=float, default=10.0)
    a.add_argument("--device", default="cpu")
    a.add_argument("--epochs", type=int, default=10)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default=None)
    a.add_argument("--sizes", type=int, nargs="+",
                   default=[200, 500, 1000, 2000])

    b = sub.add_parser("benchmark")
    common(b)
    b.add_argument("--which", nargs="+",
                   default=["gpe", "geo_spatial", "xy", "grid"])
    b.add_argument("--kind", default="lstm", choices=["lstm", "transformer"])
    b.add_argument("--epochs", type=int, default=5)
    b.add_argument("--n-train", type=int, default=4000)
    b.add_argument("--n-test", type=int, default=1000)
    b.add_argument("--device", default="cpu")

    g = sub.add_parser("transfer")
    g.add_argument("--src", default="synthetic")
    g.add_argument("--dst", default="synthetic")
    g.add_argument("--src-path", default=None)
    g.add_argument("--dst-path", default=None)
    g.add_argument("--dst-lat", type=float, default=None)
    g.add_argument("--dst-scale", type=float, default=None)
    g.add_argument("--which", nargs="+",
                   default=["gpe", "geo_spatial", "xy", "grid"])
    g.add_argument("--epochs", type=int, default=5)
    g.add_argument("--ft-epochs", type=int, default=2)
    g.add_argument("--n-train", type=int, default=4000)
    g.add_argument("--n-test", type=int, default=1000)
    g.add_argument("--n-finetune", type=int, default=500)
    g.add_argument("--device", default="cpu")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default=None)

    for sp in (b, g):
        sp.add_argument("--group-col", default=None)
        sp.add_argument("--gap-min", type=float, default=10.0)
        sp.add_argument("--split", default="user",
                        choices=["user", "trip"],
                        help="how to hold out test data on a CSV corpus; "
                             "'user' (default) prevents a person's repeated "
                             "commutes leaking across the split")

    se = sub.add_parser(
        "search", help="hyperparameter search for the GEO encoder, scored on "
                       "a validation split (values to try: [search_space] in "
                       "the config file)")
    se.add_argument("--objective", default="similarity",
                    choices=["similarity", "tul", "eta", "mode"],
                    help="what a trial is scored on: trajectory similarity "
                         "(any dataset) or a GeoLife downstream task")
    se.add_argument("--metric", default=None,
                    help="similarity: KP@10 (default), MRR, MP, MR, global_MRR; "
                         "tul: acc@1 (default), acc@5, macro_F1; eta: MAE "
                         "(default), RMSE, MAPE; mode: macro_F1 (default), acc@1")
    se.add_argument("--method", default="grid", choices=["grid", "random"],
                    help="grid = every combination; random = n_trials of them")
    se.add_argument("--n-trials", type=int, default=20,
                    help="number of combinations when method = random")
    se.add_argument("--datasets", nargs="+",
                    default=["tdrive", "porto", "roma", "ais", "geolife"],
                    help="similarity objective: corpora to average over "
                         "(missing ones are skipped)")
    se.add_argument("--paths", nargs="*", default=[],
                    help="name=path pairs; otherwise [paths] / DATA_<NAME>")
    se.add_argument("--encoder", default=None,
                    choices=["geo", "geo_ts"],
                    help="default: geo for similarity, geo_ts (with time and "
                         "speed) for the downstream objectives")
    se.add_argument("--kind", default="lstm",
                    choices=["lstm", "transformer", "gnn"])
    se.add_argument("--epochs", type=int, default=3,
                    help="training epochs per trial (keep small: this is "
                         "multiplied by the number of trials)")
    se.add_argument("--bs", type=int, default=128)
    se.add_argument("--lr", type=float, default=1e-3)
    se.add_argument("--n-train", type=int, default=4000,
                    help="similarity: training trajectories per dataset per trial")
    se.add_argument("--n-val", type=int, default=1000,
                    help="similarity: validation trajectories trials are scored on")
    se.add_argument("--n-test", type=int, default=5000,
                    help="similarity: size of the gpe_suite test set to hold "
                         "out untouched (use the same value as [gpe_suite] n_test)")
    se.add_argument("--max-traj", type=int, default=20000)
    se.add_argument("--seeds", type=int, nargs="+", default=[0])
    se.add_argument("--search-seed", type=int, default=0,
                    help="which random subset is drawn when method = random")
    se.add_argument("--device", default="cpu")
    se.add_argument("--out-dir", default="results/search")
    se.add_argument("--no-resume", action="store_true",
                    help="ignore trials already recorded in out_dir/trials.jsonl")

    rl = sub.add_parser(
        "relocate", help="relocated-city test: train once, then move the test "
                         "city to other latitudes, turn it, shift it")
    rl.add_argument("--datasets", nargs="+",
                    default=["tdrive", "porto", "roma", "ais", "geolife"])
    rl.add_argument("--paths", nargs="*", default=[],
                    help="name=path pairs; otherwise [paths] / DATA_<NAME>")
    rl.add_argument("--tasks", nargs="+", default=["similarity", "eta", "mode"],
                    choices=["similarity", "eta", "mode"],
                    help="similarity is the control; eta and mode are the "
                         "supervised tasks whose answer does not depend on "
                         "where the city is (mode needs GeoLife labels)")
    rl.add_argument("--channels", default="spatial", choices=["spatial", "ts"],
                    help="spatial = GPE vs GEO as in gpe_suite; ts = both with "
                         "time and speed added (eta and mode only)")
    rl.add_argument("--kinds", nargs="+", default=["lstm"],
                    choices=["lstm", "transformer", "gnn"])
    rl.add_argument("--latitudes", type=float, nargs="*",
                    default=[0.0, 20.0, 40.0, 60.0, 70.0],
                    help="latitudes (degrees north) the test city is moved to")
    rl.add_argument("--angles", type=float, nargs="*",
                    default=[0.0, 15.0, 30.0, 45.0, 60.0, 90.0],
                    help="rotations (degrees) of the test city about its centre")
    rl.add_argument("--shifts-km", type=float, nargs="*",
                    default=[0.0, 1.0, 10.0, 100.0, 1000.0],
                    help="eastward shifts (km) of the test city")
    rl.add_argument("--n-train", type=int, default=None)
    rl.add_argument("--n-test", type=int, default=2000)
    rl.add_argument("--max-traj", type=int, default=20000)
    rl.add_argument("--epochs", type=int, default=5)
    rl.add_argument("--bs", type=int, default=128)
    rl.add_argument("--lr", type=float, default=1e-3)
    rl.add_argument("--seeds", type=int, nargs="+", default=[0])
    eta_opts(rl)
    rl.add_argument("--device", default="cpu")
    rl.add_argument("--out", default=None)

    rb = sub.add_parser(
        "robust", help="GEO with every channel vs GPE as published, on a test "
                       "set that is translated, rotated, or both (optionally "
                       "after a GEO hyperparameter search on validation)")
    rb.add_argument("--datasets", nargs="+",
                    default=["tdrive", "porto", "roma", "ais", "geolife"])
    rb.add_argument("--paths", nargs="*", default=[],
                    help="name=path pairs; otherwise [paths] / DATA_<NAME>")
    rb.add_argument("--tasks", nargs="+", default=["similarity", "eta", "mode"],
                    choices=["similarity", "eta", "mode"])
    rb.add_argument("--kinds", nargs="+", default=["lstm"],
                    choices=["lstm", "transformer", "gnn"])
    rb.add_argument("--scope", default="city", choices=["city", "trip"],
                    help="city = the whole test city moved as one rigid body, "
                         "GEO re-fits its frame without labels; trip = every "
                         "test trajectory moved on its own, random direction, "
                         "GEO keeps the training frame")
    rb.add_argument("--shifts-km", type=float, nargs="*",
                    default=[1.0, 10.0, 100.0, 1000.0],
                    help="translations (km); empty = no translation sweep")
    rb.add_argument("--angles", type=float, nargs="*",
                    default=[15.0, 30.0, 45.0, 90.0],
                    help="rotations (degrees); empty = no rotation sweep")
    rb.add_argument("--combined", nargs="*",
                    default=["1:15", "10:30", "100:45", "1000:90"],
                    help="rotation AND translation, as km:degrees pairs; "
                         "empty = no combined sweep")
    rb.add_argument("--direction-deg", type=float, default=0.0,
                    help="city scope: direction of the translations "
                         "(degrees from east)")
    rb.add_argument("--ablations", default="none", choices=["none", "drop", "only", "both"],
                    help="also train GEO with channels removed: drop = leave one "
                         "out, only = one channel alone (one training per variant)")
    rb.add_argument("--diagnostics", action="store_true",
                    help="add GEO with its frame NOT re-fitted, and GPE in "
                         "GEO's frame (one extra training)")
    rb.add_argument("--similarity-extras", default="speed",
                    choices=["none", "speed", "time", "time_speed"],
                    help="GEO's channels on top of location + displacement for "
                         "similarity (time is off by default: the two halves "
                         "of a trip share their timestamps)")
    rb.add_argument("--n-train", type=int, default=None)
    rb.add_argument("--n-test", type=int, default=2000)
    rb.add_argument("--max-traj", type=int, default=20000)
    rb.add_argument("--epochs", type=int, default=5)
    rb.add_argument("--bs", type=int, default=128)
    rb.add_argument("--lr", type=float, default=1e-3)
    rb.add_argument("--seeds", type=int, nargs="+", default=[0])
    eta_opts(rb)
    rb.add_argument("--device", default="cpu")
    rb.add_argument("--out", default=None)
    rb.add_argument("--search", action="store_true",
                    help="tune GEO first, per dataset x task x model, on a "
                         "validation split under the same transformations "
                         "(values to try: [search_space])")
    rb.add_argument("--search-method", default="grid", choices=["grid", "random"])
    rb.add_argument("--n-trials", type=int, default=20,
                    help="number of combinations when search_method = random")
    rb.add_argument("--search-seed", type=int, default=0)
    rb.add_argument("--search-epochs", type=int, default=None,
                    help="epochs per search trial (default: --epochs)")
    rb.add_argument("--search-seeds", type=int, nargs="+", default=[0],
                    help="seeds averaged inside each search trial")
    rb.add_argument("--select-on", default="mean",
                    choices=["mean", "in_place", "worst"],
                    help="validation score that picks the winner: mean over "
                         "in place + every transformation, in place only, or "
                         "the worst of them")
    rb.add_argument("--val-frac", type=float, default=0.2,
                    help="share of the training split used for validation")
    rb.add_argument("--search-dir", default=None,
                    help="where trials.jsonl / search_results.csv / best_*.toml "
                         "go (default: <out>_search)")
    rb.add_argument("--no-resume", action="store_true",
                    help="ignore search trials already in trials.jsonl")

    ts = sub.add_parser(
        "transfer_suite", help="train on one dataset, test on another: GEO with "
                               "every channel vs GPE as published, zero-shot, "
                               "fine-tuned and from scratch")
    ts.add_argument("--datasets", nargs="+",
                    default=["tdrive", "porto", "roma", "ais", "geolife"])
    ts.add_argument("--paths", nargs="*", default=[],
                    help="name=path pairs; otherwise [paths] / DATA_<NAME>")
    ts.add_argument("--tasks", nargs="+", default=["similarity", "eta"],
                    choices=["similarity", "eta", "mode"],
                    help="mode needs mode labels on two datasets (GeoLife alone "
                         "has them)")
    ts.add_argument("--kinds", nargs="+", default=["lstm"],
                    choices=["lstm", "transformer", "gnn"])
    ts.add_argument("--fractions", type=float, nargs="*", default=[50, 200, 1000, 1.0],
                    help="target training budgets for fine-tuning and for the "
                         "from-scratch baseline: a number of trajectories if > 1, "
                         "a share of the training split if <= 1 (zero-shot is "
                         "always run)")
    ts.add_argument("--frame-origin", default="anchor",
                    choices=["anchor", "median", "mean"],
                    help="origin of GEO's frame in this suite. anchor: the city "
                         "centre, so two datasets of the same city (T-Drive, "
                         "GeoLife) share origin and orientation; median / mean: "
                         "fitted on each corpus")
    ts.add_argument("--no-early-stopping", action="store_true",
                    help="train for exactly the given epochs instead of keeping "
                         "the best epoch on a validation part of each budget")
    ts.add_argument("--stop-val-frac", type=float, default=0.1,
                    help="share of each budget held out for early stopping "
                         "(at least 8, at most 1000 trajectories)")
    ts.add_argument("--min-steps", type=int, default=200,
                    help="minimum number of optimisation steps per training "
                         "(more epochs for small budgets; 0 = off)")
    ts.add_argument("--ft-shrink", type=float, default=1.0,
                    help="shrink-and-perturb before fine-tuning: multiply the "
                         "source weights by this (e.g. 0.5; 1 = off)")
    ts.add_argument("--ft-noise", type=float, default=0.0,
                    help="shrink-and-perturb: std of the Gaussian noise added "
                         "to the source weights (e.g. 0.01; 0 = off)")
    ts.add_argument("--calib-n", type=int, default=50,
                    help="travel time: labelled target trips used to calibrate "
                         "the zero-shot predictions (a line, two numbers; 0 = off)")
    ts.add_argument("--eta-max-min", type=float, default=180.0,
                    help="travel time: drop trips longer than this (minutes), "
                         "on every dataset")
    ts.add_argument("--similarity-extras", default="none",
                    choices=["none", "speed", "time", "time_speed"],
                    help="GEO's channels on top of location + displacement for "
                         "similarity (none: the odd/even protocol changes the "
                         "sampling interval, which the speed channel encodes)")
    ts.add_argument("--similarity-metric", default="KP@10",
                    choices=["KP@10", "MRR", "MP", "MR"])
    ts.add_argument("--no-adapt-norm", action="store_true",
                    help="zero-shot: keep the SOURCE token standardisation "
                         "instead of re-fitting it on the target's unlabelled "
                         "tokens")
    ts.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=False,
                    help="zero-shot also with GEO's frame left at the source city")
    ts.add_argument("--n-train", type=int, default=None)
    ts.add_argument("--n-test", type=int, default=2000)
    ts.add_argument("--max-traj", type=int, default=20000)
    ts.add_argument("--epochs", type=int, default=5)
    ts.add_argument("--ft-epochs", type=int, default=None,
                    help="fine-tuning epochs (default: --epochs)")
    ts.add_argument("--bs", type=int, default=128)
    ts.add_argument("--lr", type=float, default=1e-3)
    ts.add_argument("--ft-lr", type=float, default=None,
                    help="fine-tuning learning rate (default: --lr)")
    ts.add_argument("--seeds", type=int, nargs="+", default=[0])
    eta_opts(ts)
    ts.add_argument("--ft-layers", default="all", choices=["all", "both"],
                    help="all: fine-tune the whole model (default); both: also "
                         "fine-tune only its last linear layer on the same budgets")
    ts.add_argument("--multi-source", action=argparse.BooleanOptionalAction, default=False,
                    help="also train one model on all datasets but one (each in "
                         "its own frame) and transfer it to the one left out; "
                         "needs three or more datasets")
    ts.add_argument("--device", default="cpu")
    ts.add_argument("--out", default=None)
    ts.add_argument("--ablations", default="none", choices=["none", "drop", "only", "both"],
                    help="also train GEO with channels removed (in domain and "
                         "zero-shot; one training per dataset and variant)")
    ts.add_argument("--scratch", action=argparse.BooleanOptionalAction, default=False,
                    help="also train fresh models on each fraction of the target "
                         "(the from-scratch baseline; costs one training per "
                         "dataset x fraction x method)")
    ts.add_argument("--search", action=argparse.BooleanOptionalAction, default=False,
                    help="tune GEO first: one configuration per task and model, "
                         "shared by all datasets, chosen on validation splits "
                         "(values to try: [search_space])")
    ts.add_argument("--search-method", default="grid", choices=["grid", "random"])
    ts.add_argument("--n-trials", type=int, default=20,
                    help="number of combinations when search_method = random")
    ts.add_argument("--search-seed", type=int, default=0)
    ts.add_argument("--search-epochs", type=int, default=None,
                    help="epochs per search trial (default: --epochs)")
    ts.add_argument("--search-seeds", type=int, nargs="+", default=[0],
                    help="seeds averaged inside each search trial")
    ts.add_argument("--val-frac", type=float, default=0.2,
                    help="share of each training split used for validation")
    ts.add_argument("--select-on", default="in_domain",
                    choices=["in_domain", "zero_shot", "both"],
                    help="search: pick GEO's configuration by its in-domain "
                         "validation score, by its zero-shot transfer between the "
                         "datasets' validation parts (no extra training; for "
                         "travel time it reads the targets' validation labels), "
                         "or both")
    ts.add_argument("--search-dir", default=None,
                    help="where trials.jsonl / search_results.csv / best_*.toml "
                         "go (default: <out>_search)")
    ts.add_argument("--no-resume", action="store_true",
                    help="ignore search trials already in trials.jsonl")

    fr = sub.add_parser(
        "frames", help="frame against encoding: {GPE, XY, GEO} x {raw lon/lat, "
                       "GEO's frame}, in domain, city moved, trips moved, "
                       "zero-shot and few-shot")
    fr.add_argument("--datasets", nargs="+", default=["tdrive", "porto", "geolife"])
    fr.add_argument("--paths", nargs="*", default=[],
                    help="name=path pairs; otherwise [paths] / DATA_<NAME>")
    fr.add_argument("--tasks", nargs="+", default=["similarity", "eta", "mode"],
                    choices=["similarity", "eta", "mode"])
    fr.add_argument("--encodings", nargs="+", default=["gpe", "xy", "geo"],
                    choices=["gpe", "xy", "geo", "geo_loc"],
                    help="geo = location + movement; geo_loc = GEO's location "
                         "lattice alone")
    fr.add_argument("--kinds", nargs="+", default=["lstm"],
                    choices=["lstm", "transformer", "gnn"])
    fr.add_argument("--budgets", type=float, nargs="*", default=[50, 200],
                    help="few-shot: numbers of training trajectories (from scratch)")
    fr.add_argument("--shifts-km", type=float, nargs="*",
                    default=[1.0, 10.0, 100.0, 1000.0],
                    help="translations (km) for the moved conditions")
    fr.add_argument("--angles", type=float, nargs="*", default=[15.0, 45.0, 90.0],
                    help="rotations (degrees) for the moved conditions")
    fr.add_argument("--combined", nargs="*", default=["10:30", "100:45"],
                    help="rotation AND translation, as km:degrees")
    fr.add_argument("--frame-origin", default="median",
                    choices=["median", "mean", "anchor"],
                    help="origin of GEO's frame (median: it moves with a moved city)")
    fr.add_argument("--min-steps", type=int, default=200,
                    help="minimum optimisation steps per training (small budgets)")
    fr.add_argument("--no-early-stopping", action="store_true",
                    help="train for exactly --epochs instead of keeping the best "
                         "epoch on a validation part of each training set")
    fr.add_argument("--calib-n", type=int, default=50,
                    help="travel time zero-shot: labelled target trips for the "
                         "calibration line (0 = raw zero-shot)")
    fr.add_argument("--eta-max-min", type=float, default=180.0,
                    help="travel time: drop trips longer than this (minutes)")
    fr.add_argument("--n-train", type=int, default=None)
    fr.add_argument("--n-test", type=int, default=2000)
    fr.add_argument("--max-traj", type=int, default=20000)
    fr.add_argument("--epochs", type=int, default=5)
    fr.add_argument("--bs", type=int, default=128)
    fr.add_argument("--lr", type=float, default=1e-3)
    fr.add_argument("--seeds", type=int, nargs="+", default=[0])
    eta_opts(fr)
    fr.add_argument("--device", default="cpu")
    fr.add_argument("--out", default=None)

    cu = sub.add_parser(
        "curves", help="learning curves: every downstream task trained from "
                       "scratch on growing numbers of trajectories")
    cu.add_argument("--datasets", nargs="+", default=["tdrive", "porto", "geolife"])
    cu.add_argument("--paths", nargs="*", default=[],
                    help="name=path pairs; otherwise [paths] / DATA_<NAME>")
    cu.add_argument("--tasks", nargs="+",
                    default=["similarity", "tul", "eta", "mode", "anomaly"],
                    choices=["similarity", "tul", "eta", "mode", "anomaly"])
    cu.add_argument("--encoders", nargs="+", default=["gpe", "geo"],
                    choices=["gpe", "gpe_ts", "geo", "geo_ts"])
    cu.add_argument("--budgets", type=int, nargs="+",
                    default=[50, 100, 200, 500, 1000, 5000],
                    help="numbers of training trajectories")
    cu.add_argument("--all", dest="include_all", default=False,
                    action=argparse.BooleanOptionalAction,
                    help="also train on the whole training split (--no-all: not)")
    cu.add_argument("--kind", default="lstm", choices=["lstm", "transformer", "gnn"])
    cu.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    cu.add_argument("--epochs", type=int, default=10)
    cu.add_argument("--bs", type=int, default=64)
    cu.add_argument("--lr", type=float, default=1e-3)
    cu.add_argument("--max-traj", type=int, default=20000)
    cu.add_argument("--min-steps", type=int, default=200,
                    help="minimum optimisation steps per training (small budgets)")
    cu.add_argument("--no-early-stopping", action="store_true",
                    help="train for exactly --epochs (and --min-steps) instead of "
                         "keeping the best epoch on a validation part of the budget")
    cu.add_argument("--min-trips", type=int, default=10,
                    help="TUL: users with fewer trajectories are dropped")
    cu.add_argument("--sim-n-test", type=int, default=2000,
                    help="similarity: number of test trajectories")
    cu.add_argument("--eta-max-min", type=float, default=180.0,
                    help="travel time: drop trips longer than this (minutes)")
    eta_opts(cu)
    cu.add_argument("--device", default="cpu")
    cu.add_argument("--out", default=None)

    cfgp = sub.add_parser("config", help="write a commented config template "
                                         "listing every hyperparameter")
    cfgp.add_argument("--write", default="geomob.toml",
                      help="output file (default geomob.toml)")
    cfgp.add_argument("--commands", nargs="*", default=None,
                      help="only these command sections (default: all)")
    cfgp.add_argument("--force", action="store_true",
                      help="overwrite an existing file")

    for name, sp in sub.choices.items():
        sp.add_argument("--config", default=None, metavar="FILE.toml",
                        help="TOML config with hyperparameters; flags given on "
                             "the command line override it")
        sp.add_argument("--bbox", nargs=2, action="append", default=None,
                        metavar=("DATASET", "BOX"),
                        help="keep only that dataset's trajectories that stay inside "
                             "BOX = lon_min,lat_min,lon_max,lat_max (e.g. --bbox "
                             "geolife 115.9,39.6,116.9,40.3); repeatable; 'off' drops "
                             "a box set in the config's [filters]. Default: no filter")

    # ---- config file: architecture, paths, then this command's defaults ----
    from . import config as _cfg
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre.add_argument("--bbox", nargs=2, action="append", default=None)
    known, _ = pre.parse_known_args(argv)
    cfg, cfg_text = {}, None
    cmd = next((a for a in argv if a in sub.choices), None)
    if known.config and cmd != "config":
        cfg, cfg_text = _cfg.load(known.config)
        _cfg.apply_architecture(cfg)
        _cfg.apply_paths(cfg)
        if cmd:
            sub.choices[cmd].set_defaults(
                **_cfg.command_defaults(cfg, sub.choices, cmd))

    if cmd != "config":
        _cfg.apply_filters(cfg, known.bbox)
    _cfg.VALID_KEYS.update({n: set(_cfg._actions(sp)) for n, sp in sub.choices.items()})
    args = p.parse_args(argv)
    args._cfg_overrides = {
        sec: _cfg.section_overrides(cfg, sub.choices, sec)
        for sec in ("gpe_suite", "downstream", "anomaly", "relocate", "robust",
                    "transfer_suite", "frames", "curves")} if cfg else {}
    args._subparsers = sub.choices
    args._cfg = cfg
    _cfg.start_run(args.cmd, argparse.Namespace(**{
        k: v for k, v in vars(args).items() if not k.startswith("_")}),
        known.config, cfg_text, ["geomob.cli"] + argv)
    if known.config:
        print(f"config: {known.config} (command-line flags override it)")

    # Create the parent directory of --out once, here, rather than in each
    # experiment: a fresh clone has no results/ and every runner would
    # otherwise die with FileNotFoundError after doing all the work.
    out_path = getattr(args, "out", None)
    if out_path:
        import pathlib
        pathlib.Path(out_path).expanduser().resolve().parent.mkdir(
            parents=True, exist_ok=True)

    try:
        return _dispatch(args)
    except FileNotFoundError as e:
        # a dataset that is not there: say so plainly, no traceback
        print(f"\n[{args.cmd}] cannot run: {e}", file=sys.stderr)
        print("  `python -m geomob.cli datasets` lists what is found; "
              "`run_all` / `gpe_suite` skip missing datasets automatically.",
              file=sys.stderr)
        return None


def _paths(pairs):
    out = {}
    for p in pairs:
        if "=" not in p:
            raise SystemExit(f"--paths expects name=path, got '{p}'")
        k, v = p.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _dispatch(args):
    if args.cmd == "config":
        import os as _os
        from .config import template
        if _os.path.exists(args.write) and not args.force:
            print(f"{args.write} exists; pass --force to overwrite")
            return None
        open(args.write, "w").write(template(args._subparsers, args.commands))
        print(f"wrote {args.write}: every option of every command, commented "
              f"out at its default, plus [model] and [encoders]. Uncomment and "
              f"edit what you change, then pass --config {args.write}")
        return True

    if args.cmd == "search":
        from .experiments.exp_search import run as _se
        return _se(space=args._cfg.get("search_space"), base_config=args._cfg,
                   objective=args.objective, metric=args.metric,
                   method=args.method, n_trials=args.n_trials,
                   datasets=tuple(args.datasets), paths=_paths(args.paths),
                   encoder=args.encoder, kind=args.kind, epochs=args.epochs,
                   bs=args.bs, lr=args.lr, n_train=args.n_train,
                   n_val=args.n_val, n_test=args.n_test, max_traj=args.max_traj,
                   seeds=tuple(args.seeds), search_seed=args.search_seed,
                   device=args.device, out_dir=args.out_dir,
                   resume=not args.no_resume)

    if args.cmd == "relocate":
        from .experiments.exp_relocate import run as _rl
        return _rl(datasets=tuple(args.datasets), paths=_paths(args.paths),
                   tasks=tuple(args.tasks), channels=args.channels,
                   kinds=tuple(args.kinds), latitudes=tuple(args.latitudes),
                   angles=tuple(args.angles), shifts_km=tuple(args.shifts_km),
                   n_train=args.n_train, n_test=args.n_test,
                   max_traj=args.max_traj, epochs=args.epochs, bs=args.bs,
                   lr=args.lr, seeds=tuple(args.seeds), device=args.device,
                   eta_length_feature=args.eta_length_feature,
                   eta_split_stops_min=args.eta_split_stops_min,
                   eta_stop_radius_m=args.eta_stop_radius_m,
                   out=args.out)

    if args.cmd == "frames":
        from .experiments.exp_frames import run as _fr
        return _fr(datasets=tuple(args.datasets), paths=_paths(args.paths),
                   tasks=tuple(args.tasks), kinds=tuple(args.kinds),
                   encodings=tuple(args.encodings), budgets=tuple(args.budgets),
                   shifts_km=tuple(args.shifts_km), angles=tuple(args.angles),
                   combined=tuple(args.combined), n_train=args.n_train,
                   n_test=args.n_test, max_traj=args.max_traj, epochs=args.epochs,
                   bs=args.bs, lr=args.lr, seeds=tuple(args.seeds),
                   device=args.device, frame_origin=args.frame_origin,
                   early_stopping=not args.no_early_stopping,
                   min_steps=args.min_steps, calib_n=args.calib_n,
                   eta_length_feature=args.eta_length_feature,
                   eta_split_stops_min=args.eta_split_stops_min,
                   eta_stop_radius_m=args.eta_stop_radius_m,
                   eta_max_min=args.eta_max_min, out=args.out)

    if args.cmd == "curves":
        from .experiments.exp_curves import run as _cu
        return _cu(datasets=tuple(args.datasets), paths=_paths(args.paths),
                   tasks=tuple(args.tasks), encoders=tuple(args.encoders),
                   budgets=tuple(args.budgets), include_all=args.include_all,
                   kind=args.kind, seeds=tuple(args.seeds), epochs=args.epochs,
                   bs=args.bs, lr=args.lr, max_traj=args.max_traj,
                   min_steps=args.min_steps,
                   early_stopping=not args.no_early_stopping,
                   min_trips=args.min_trips, sim_n_test=args.sim_n_test,
                   eta_length_feature=args.eta_length_feature,
                   eta_split_stops_min=args.eta_split_stops_min,
                   eta_stop_radius_m=args.eta_stop_radius_m,
                   eta_max_min=args.eta_max_min, device=args.device, out=args.out)

    if args.cmd == "robust":
        from .experiments.exp_robust import run as _rb
        return _rb(datasets=tuple(args.datasets), paths=_paths(args.paths),
                   tasks=tuple(args.tasks), kinds=tuple(args.kinds),
                   scope=args.scope, shifts_km=tuple(args.shifts_km),
                   angles=tuple(args.angles), combined=tuple(args.combined),
                   direction_deg=args.direction_deg, diagnostics=args.diagnostics,
                   ablations=args.ablations,
                   eta_length_feature=args.eta_length_feature,
                   eta_split_stops_min=args.eta_split_stops_min,
                   eta_stop_radius_m=args.eta_stop_radius_m,
                   similarity_extras=args.similarity_extras, n_train=args.n_train,
                   n_test=args.n_test, max_traj=args.max_traj, epochs=args.epochs,
                   bs=args.bs, lr=args.lr, seeds=tuple(args.seeds),
                   device=args.device, out=args.out, search=args.search,
                   space=args._cfg.get("search_space"), base_config=args._cfg,
                   search_method=args.search_method, n_trials=args.n_trials,
                   search_seed=args.search_seed, search_epochs=args.search_epochs,
                   search_seeds=tuple(args.search_seeds), select_on=args.select_on,
                   val_frac=args.val_frac, search_dir=args.search_dir,
                   resume=not args.no_resume)

    if args.cmd == "transfer_suite":
        from .experiments.exp_transfer import run as _tf
        return _tf(datasets=tuple(args.datasets), paths=_paths(args.paths),
                   tasks=tuple(args.tasks), kinds=tuple(args.kinds),
                   fractions=tuple(args.fractions),
                   similarity_extras=args.similarity_extras,
                   similarity_metric=args.similarity_metric,
                   adapt_norm=not args.no_adapt_norm, diagnostics=args.diagnostics,
                   n_train=args.n_train, n_test=args.n_test, max_traj=args.max_traj,
                   epochs=args.epochs, ft_epochs=args.ft_epochs, bs=args.bs,
                   lr=args.lr, ft_lr=args.ft_lr, seeds=tuple(args.seeds),
                   device=args.device, out=args.out, scratch=args.scratch,
                   ablations=args.ablations, frame_origin=args.frame_origin,
                   early_stopping=not args.no_early_stopping,
                   stop_val_frac=args.stop_val_frac, min_steps=args.min_steps,
                   ft_shrink=args.ft_shrink, ft_noise=args.ft_noise,
                   calib_n=args.calib_n, eta_max_min=args.eta_max_min,
                   multi_source=args.multi_source, ft_layers=args.ft_layers,
                   eta_length_feature=args.eta_length_feature,
                   eta_split_stops_min=args.eta_split_stops_min,
                   eta_stop_radius_m=args.eta_stop_radius_m,
                   search=args.search,
                   space=args._cfg.get("search_space"), base_config=args._cfg,
                   search_method=args.search_method, n_trials=args.n_trials,
                   search_seed=args.search_seed, search_epochs=args.search_epochs,
                   search_seeds=tuple(args.search_seeds), val_frac=args.val_frac,
                   search_dir=args.search_dir, resume=not args.no_resume,
                   select_on=args.select_on)

    if args.cmd == "selfcheck":
        from .selfcheck import run as _sc
        return True if _sc() else None

    if args.cmd == "datasets":
        from .data import DATASETS, dataset_status, load_dataset
        paths = _paths(args.paths)
        n_ok = 0
        for name in DATASETS:
            if name == "csv" and "csv" not in paths and not __import__("os").environ.get("DATA_CSV"):
                continue
            ok, why = dataset_status(name, paths.get(name))
            if ok and args.load and not name.startswith("synthetic"):
                try:
                    n = len(load_dataset(name, paths.get(name), max_traj=args.max_traj))
                    why += f"  ({n} trajectories loaded, max_traj={args.max_traj})"
                except Exception as e:  # noqa: BLE001
                    ok, why = False, f"found {why} but loading failed: {e}"
            n_ok += ok
            print(f"  {'OK  ' if ok else 'MISS'} {name:15s} {why}")
        return n_ok

    if args.cmd == "run_all":
        from .experiments.run_all import run as _ra
        return _ra(paths=_paths(args.paths), datasets=tuple(args.datasets),
                   steps=tuple(args.steps), out_dir=args.out_dir,
                   fig_dir=args.fig_dir, quick=args.quick,
                   device=args.device, seeds=tuple(args.seeds),
                   overrides=args._cfg_overrides)

    if args.cmd == "figures":
        from .figures.__main__ import main as _figs
        return _figs(args.inputs + ["-o", args.out_dir, "--font", args.font,
                                    "--format"] + args.format)

    if args.cmd == "downstream":
        from .experiments.exp_downstream import run as _ds
        return _ds(args.dataset, args.path, tasks=tuple(args.tasks),
                   encoders=tuple(args.encoders), backbones=tuple(args.backbones),
                   seeds=tuple(args.seeds), epochs=args.epochs, bs=args.bs,
                   lr=args.lr, max_traj=args.max_traj, min_trips=args.min_trips,
                   eta_step_m=args.eta_step_m, mode_split=args.mode_split,
                   anomaly_rate=args.anomaly_rate, severity=args.severity,
                   eta_max_min=args.eta_max_min, z_dim=args.z_dim, k=args.k,
                   sim_n_test=args.sim_n_test, ablations=args.ablations,
                   eta_length_feature=args.eta_length_feature,
                   eta_split_stops_min=args.eta_split_stops_min,
                   eta_stop_radius_m=args.eta_stop_radius_m,
                   device=args.device, out=args.out)

    if args.cmd == "gpe_suite":
        from .experiments.exp_gpe_suite import run as _gs
        paths = _paths(args.paths)
        return _gs(datasets=tuple(args.datasets), paths=paths,
                   parts=tuple(args.parts), encoders=tuple(args.encoders),
                   kinds=tuple(args.kinds), n_train=args.n_train,
                   n_test=args.n_test, split=args.split, max_traj=args.max_traj,
                   epochs=args.epochs, bs=args.bs, lr=args.lr,
                   dims=tuple(args.dims),
                   road_dataset=args.road_dataset, road_n_train=args.road_n_train,
                   road_n_test=args.road_n_test, road_epochs=args.road_epochs,
                   road_lambda=args.road_lambda, cell_m=args.cell_m,
                   graph_path=args.graph_path, seeds=tuple(args.seeds),
                   device=args.device, out=args.out)

    if args.cmd == "anomaly":
        from .experiments.exp_anomaly import run as _anom
        return _anom(args.dataset, args.path, which=tuple(args.which),
                     rate=args.rate, severities=tuple(args.severities),
                     k=args.k, n_train=args.n_train, n_test=args.n_test,
                     split=args.split, seed=args.seed, out=args.out,
                     **_csv_kw(args.dataset, args))

    if args.cmd == "lambda":
        from .experiments.exp_lambda import run as _lam
        return _lam(args.dataset, args.path, measure=args.measure,
                    lambdas=tuple(args.lambdas),
                    time_kinds=tuple(args.time_kinds),
                    temporal_mode=args.temporal_mode,
                    shift_test_h=args.shift_test_h, n_train=args.n_train,
                    n_test=args.n_test, cell_m=args.cell_m,
                    epochs=args.epochs, k=args.k, split=args.split,
                    device=args.device, seed=args.seed, out=args.out,
                    **_csv_kw(args.dataset, args))

    if args.cmd == "architectures":
        from .experiments.exp_section55 import run_architectures
        return run_architectures(
            args.dataset, args.path, which=tuple(args.which),
            kinds=tuple(args.kinds), n_train=args.n_train, n_test=args.n_test,
            epochs=args.epochs, transfer_lat=args.transfer_lat,
            split=args.split, device=args.device, seed=args.seed,
            out=args.out, **_csv_kw(args.dataset, args))

    if args.cmd == "roadnetwork":
        from .experiments.exp_section55 import run_roadnetwork
        return run_roadnetwork(
            args.dataset, args.path, n_train=args.n_train,
            n_test=args.n_test, cell_m=args.cell_m, dim=args.dim,
            epochs=args.epochs, measures=tuple(args.measures), k=args.k,
            split=args.split, device=args.device, seed=args.seed,
            graph_path=args.graph_path, out=args.out,
            **_csv_kw(args.dataset, args))

    if args.cmd == "inspect":
        from .csvdata import inspect_csv, validate_heading
        r = inspect_csv(args.path, group_col=args.group_col,
                        min_len=args.min_len, gap_min=args.gap_min,
                        verbose=False)
        r["heading_check"] = validate_heading(args.path)
        if args.out:
            import json as _j
            _j.dump(r, open(args.out, "w"), indent=2, default=float)
        return r

    if args.cmd == "tul":
        from .data import load_dataset
        from .experiments.exp_similarity import build_tokenizers
        from .experiments.exp_tul import run_tul
        ds_name = getattr(args, "dataset", "csv")
        trajs = load_dataset(ds_name, args.path, **_csv_kw(ds_name, args))
        return run_tul(trajs, build_tokenizers(tuple(args.which)),
                       split=args.split, epochs=args.epochs,
                       device=args.device, seed=args.seed, out=args.out)

    if args.cmd == "audit":
        from .experiments.exp_audit import run
        return run(args.dataset, args.path, seed=args.seed, out=args.out)
    if args.cmd == "tokens":
        from .experiments.exp_tokens_probe import run_tokens
        return run_tokens(args.dataset, args.path, seed=args.seed, out=args.out)
    if args.cmd == "probe":
        from .experiments.exp_tokens_probe import run_probe
        return run_probe(args.dataset, args.path, seed=args.seed, out=args.out)
    if args.cmd == "exp_a":
        from .experiments.exp_a_task import run
        return run(dataset=args.dataset, path=args.path, task=args.task,
                   which=tuple(args.which), sizes=tuple(args.sizes),
                   n_test=args.n_test, epochs=args.epochs,
                   prefix=args.prefix, kind=args.kind, split=args.split,
                   device=args.device, seed=args.seed, out=args.out,
                   **_csv_kw(args.dataset, args))
    if args.cmd == "benchmark":
        from .experiments.exp_similarity import run_benchmark
        return run_benchmark(args.dataset, args.path, n_train=args.n_train,
                             n_test=args.n_test, which=tuple(args.which),
                             kind=args.kind, epochs=args.epochs,
                             device=args.device, seed=args.seed, out=args.out,
                             split=args.split,
                             **_csv_kw(args.dataset, args))
    if args.cmd == "transfer":
        from .experiments.exp_similarity import run_transfer
        return run_transfer(args.src, args.dst, args.src_path, args.dst_path,
                            which=tuple(args.which), epochs=args.epochs,
                            ft_epochs=args.ft_epochs, n_train=args.n_train,
                            n_test=args.n_test, n_finetune=args.n_finetune,
                            device=args.device, seed=args.seed,
                            dst_lat=args.dst_lat, dst_scale=args.dst_scale,
                            out=args.out, split=args.split,
                            **_csv_kw(args.src, args))
    return None


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
