"""Relocated-city test: what happens to a trained model when the same city is
somewhere else on the globe, or turned.

    python -m geomob.cli relocate --config geomob.toml

For each dataset a model is trained once per method, on the city where it is.
The TEST set is then moved as one rigid body (`data.relocate_city`) -- every
distance, angle, duration and relative position on the ground is unchanged --
along three sweeps:

    latitude     the city centred at 0, 20, 40, 60, 70 degrees north
    rotation     the city turned by 0 ... 90 degrees about its centre
    translation  the city moved east by 0 ... 1000 km

and each task is re-scored. A representation that respects the symmetries of
the plane gives flat curves; one tied to raw longitude/latitude need not,
because a degree of longitude is a different number of metres at each
latitude and because rotating a city mixes its two coordinates.

Tasks
    similarity   GPE's own task (are two halves of a trip still neighbours?).
                 This survives a rigid move with almost any smooth encoding,
                 so expect little separation: it is the control.
    eta          travel time from the path. Supervised: the model has learned
                 a mapping from tokens to minutes, and the answer does not
                 depend on where the city is or how it is turned.
    mode         transport mode (GeoLife labels). Same argument: walking is
                 walking at any latitude and in any direction.

Rows (all evaluated zero-shot: no labels, no gradient steps on the new city):

    GPE                      as trained
    GPE + space shift        GPE paper's SS remap of the new bounding box onto
                             the training one (their own remedy)
    GEO (fixed frame)        GEO with its frame left at the training city
    GEO (origin re-fit)      frame origin re-fit on the new city (unsupervised)
    GEO (canonical frame)    origin AND orientation re-fit: the frame is the
                             centroid and principal axes of the point cloud
    GPE in canonical frame   diagnostic: GPE fed the same canonical-frame
                             coordinates, to separate what the FRAME buys from
                             what the lattice buys

Frames are fitted on the whole city (training and test trajectories, without
labels) and, after a move, re-fitted on the whole moved city; scores use the
test trajectories only. (Before v0.9.1 the re-fit used the test split alone,
whose own centre and axes differ from the training ones even when nothing is
moved, so the re-fitted rows started from a handicap.)

The canonical-frame rows are trained in their own frame (one extra training
each). Because the relocated test set is an exact rigid copy, its canonical
coordinates are identical at every sweep value, so those rows are flat *by
construction*: the experiment verifies the invariance rather than estimating
it, and what it measures is how much the other rows lose.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from ..config import save_results
from ..data import Traj, bbox, load_available, relocate_city, space_shift
from ..geo import enu_to_lonlat, lonlat_to_enu, rot2

ROWS = ("GPE", "GPE + space shift", "GEO (fixed frame)", "GEO (origin re-fit)",
        "GEO (canonical frame)", "GPE in canonical frame")
SWEEPS = ("latitude", "rotation", "translation")


# --------------------------------------------------------------------------
# canonical frame
# --------------------------------------------------------------------------
class CanonicalFrame:
    """Origin and orientation of a corpus, fitted without labels, plus the
    median step length (the scale of its sampling).

    `origin=None` follows [encoders] frame_origin, except that "anchor" is
    read as "median": a fixed city anchor does not move with a moved city
    (robust / relocate). `origin="anchor"` really uses the anchor (transfer
    across datasets: the frame belongs to the city, not to the corpus)."""

    def __init__(self, origin=None):
        self.origin = origin
        self.anchor = None          # name of the city anchor used, if any
        self.step_m = None          # median step length of the corpus

    def fit(self, trajs):
        from ..config import HP
        from ..frame import fit_orientation, fit_origin, median_step_m, nearest_anchor
        rule = self.origin or HP["encoders"].get("frame_origin", "mean")
        if self.origin is None and rule == "anchor":
            rule = "median"
        self.ref = fit_origin(trajs, rule)
        self.anchor = None
        if rule == "anchor":
            name, at = nearest_anchor(self.ref)
            if name is not None and np.allclose(at, self.ref):
                self.anchor = name
        # orientation: street grid (90-degree ambiguity resolved by the
        # principal axis) if configured, otherwise principal axes
        orient = HP["encoders"].get("frame_orientation", "none")
        self.angle = fit_orientation(trajs, self.ref, "grid" if orient == "grid" else "pca")
        self.step_m = median_step_m(trajs, self.ref)
        return self

    def to_pseudo_lonlat(self, lonlat):
        """Canonical-frame metres, written as lon/lat about (0, 0) so that any
        encoder can consume them (at the equator a degree is the same length
        on both axes, so this is metric-faithful)."""
        xy = lonlat_to_enu(lonlat, self.ref)[0] @ rot2(-self.angle).T
        return enu_to_lonlat(xy, np.zeros(2))


class FramedTokenizer:
    """An encoder applied in the canonical frame of whatever corpus it was
    last fitted on. `refit` moves the frame to a new corpus; the encoder and
    the trained model are untouched."""

    def __init__(self, inner, name, origin=None):
        self.inner, self.name, self.frame = inner, name, CanonicalFrame(origin)
        self.step_ref = None        # median step of the corpus it was trained on

    @property
    def dim(self):
        return self.inner.dim

    def fit(self, trajs, force=False):
        self.frame.fit(trajs)
        self.step_ref = self.frame.step_m
        self._set_step_scale()
        if hasattr(self.inner.loc, "ref_deg"):
            self.inner.loc.ref_deg = np.zeros(2)
            self.inner.loc.frame_angle = 0.0    # the canonical frame is applied here
        if hasattr(self.inner, "set_precision_ref"):
            self.inner.set_precision_ref(np.zeros(2))
        if hasattr(self.inner, "ref_rad"):      # learnable GPE: precision anchor
            self.inner.fit([Traj(self.frame.to_pseudo_lonlat(t.lonlat), t.t)
                            for t in trajs], force=True)
        return self

    def refit(self, trajs):
        """Move the frame to another corpus. If both corpora sit at the same
        city anchor (e.g. T-Drive and GeoLife, both Beijing), origin and
        orientation are kept: it is the same city. The step scale always
        follows the new corpus (its sampling interval can differ)."""
        new = CanonicalFrame(self.frame.origin).fit(trajs)
        if new.anchor is not None and new.anchor == self.frame.anchor:
            self.frame.step_m = new.step_m
        else:
            self.frame = new
        self._set_step_scale()
        return self

    def _set_step_scale(self):
        """[encoders] geo_step_scale = "median": the displacement channel reads
        each step in units of the corpus' median step, rescaled to the
        training corpus (r * step_ref / step_m). 1 on the training corpus and
        under rigid motions; on another dataset it undoes the difference in
        sampling interval and city scale."""
        from ..config import HP
        disp = getattr(self.inner, "disp", None)
        if disp is None:
            return
        s = 1.0
        if (HP["encoders"].get("geo_step_scale", "median") == "median"
                and self.step_ref and self.frame.step_m):
            s = self.step_ref / self.frame.step_m
        disp.step_scale = float(s)

    def __call__(self, traj):
        return self.inner(Traj(self.frame.to_pseudo_lonlat(traj.lonlat),
                               traj.t, traj.uid))

    def __getattr__(self, n):
        # expose a learnable inner tokenizer's front end / raw columns
        if n in ("inner", "frame", "name") or n.startswith("__"):
            raise AttributeError(n)
        if n in ("frontend", "raw_cols"):
            return getattr(self.inner, n)
        raise AttributeError(n)


# --------------------------------------------------------------------------
# tasks: prepare data, train once, score on a (possibly moved) test set
# --------------------------------------------------------------------------
class SimilarityTask:
    name, metric, higher = "similarity", "KP@10", True

    def __init__(self, cfg):
        self.cfg = cfg

    def prepare(self, trajs):
        from .exp_gpe_suite import split_gpe
        self.train, self.test = split_gpe(trajs, self.cfg["n_train"], self.cfg["n_test"])
        return self

    def fit(self, tok, kind, seed):
        from .exp_similarity import train_contrastive
        c = self.cfg
        return train_contrastive(tok, self.train, kind=kind, epochs=c["epochs"],
                                 bs=c["bs"], lr=c["lr"], device=c["device"], seed=seed)

    def score(self, model, tok, moved):
        from .exp_similarity import evaluate
        return evaluate(model, tok, moved, self.cfg["device"])

    def wrap(self, tok):
        return tok


class _Supervised:
    """Shared by ETA and mode: standardise tokens, train a head, predict."""

    def __init__(self, cfg):
        self.cfg = cfg

    def wrap(self, tok):
        """The tokenizer this task actually feeds to its model."""
        return tok

    def fit(self, tok, kind, seed):
        import torch
        from . import exp_downstream as D
        c = self.cfg
        tok = self.wrap(tok)
        S = D.Standardiser().fit([tok(t) for t in self.train],
                                 getattr(tok, "raw_cols", None))
        X = S([tok(t) for t in self.train])
        model = D._head(tok, self.out_dim, kind, seed)
        y = torch.from_numpy(self.y_train_t)
        D._fit(model, X, lambda M, x, m, b: self.loss(M(x, m), y[b].to(x.device)),
               c["epochs"], min(c["bs"], 64), c["lr"], c["device"], seed)
        return (model, S)

    def score(self, state, tok, moved):
        from . import exp_downstream as D
        model, S = state
        tok = self.wrap(tok)
        out = D._apply(model, S([tok(t) for t in moved]), self.cfg["device"])
        return self.metrics(out)


class EtaTask(_Supervised):
    name, metric, higher, out_dim = "eta", "MAE", False, 1

    def opt(self, key):
        """A travel-time option from the run's cfg, else downstream's default."""
        import inspect
        from . import exp_downstream as D
        v = self.cfg.get(key)
        return inspect.signature(D.run).parameters[key].default if v is None else v

    def prepare(self, trajs):
        from . import exp_downstream as D
        items = D.eta_items(trajs, self.opt("eta_step_m"), self.opt("eta_max_min"),
                            self.opt("eta_split_stops_min"), self.opt("eta_stop_radius_m"))
        if len(items) < 50:
            raise ValueError(f"only {len(items)} usable paths for travel time")
        if np.std([it[2] for it in items]) < 1e-3:
            raise ValueError("every trip has the same duration "
                             f"({items[0][2]:.2f} min): nothing to estimate")
        tr, te = D._split_indices(items, seed=0)
        te = te[:self.cfg["n_test"]]
        self.train, self.test = [items[i][0] for i in tr], [items[i][0] for i in te]
        ytr = np.array([items[i][2] for i in tr])
        self.y_test = np.array([items[i][2] for i in te])
        self.mu, self.sd = float(ytr.mean()), float(ytr.std() + 1e-6)
        self.y_train_t = ((ytr - self.mu) / self.sd).astype(np.float32)
        # what a model must beat: the mean, and a line on length + departure
        self.baselines = D.eta_baselines([items[i] for i in tr], [items[i] for i in te])
        self.items_train = [items[i] for i in tr]
        return self

    def wrap(self, tok):
        from . import exp_downstream as D
        return D.with_length(tok, {"eta_length_feature": self.opt("eta_length_feature")})

    def loss(self, out, y):
        import torch.nn.functional as F
        return F.mse_loss(out.squeeze(-1), y)

    def metrics(self, out):
        from .exp_downstream import regression_metrics
        return regression_metrics(out.squeeze(-1) * self.sd + self.mu, self.y_test)


class ModeTask(_Supervised):
    name, metric, higher = "mode", "macro_F1", True

    def prepare(self, trajs):
        from . import exp_downstream as D
        trajs = [t for t in trajs if t.label and t.label != "other"]
        if len(trajs) < 50:
            raise ValueError("no mode labels in this corpus (GeoLife has them)")
        classes = sorted({t.label for t in trajs})
        ix = {c: i for i, c in enumerate(classes)}
        self.train, test = D.split_user_disjoint(trajs, seed=0)
        self.test = test[:self.cfg["n_test"]]
        self.out_dim = len(classes)
        self.classes = classes
        self.y_train_t = np.array([ix[t.label] for t in self.train]).astype(np.int64)
        self.y_test = np.array([ix[t.label] for t in self.test])
        return self

    def loss(self, out, y):
        import torch.nn.functional as F
        return F.cross_entropy(out, y)

    def metrics(self, out):
        from .exp_downstream import classification_metrics
        return classification_metrics(out, self.y_test, self.out_dim)[0]


TASKS = {"similarity": SimilarityTask, "eta": EtaTask, "mode": ModeTask}


# --------------------------------------------------------------------------
# one dataset x task
# --------------------------------------------------------------------------
def _moved(test, ref, sweep, value):
    if sweep == "latitude":
        return relocate_city(test, lat=value, ref=ref)
    if sweep == "rotation":
        return relocate_city(test, rotate_deg=value, ref=ref)
    return relocate_city(test, shift_km=(value, 0.0), ref=ref)


def _encoders(task_name, channels):
    """Fresh (GPE, GEO) tokenizers: spatial only, or with time and speed."""
    if channels == "ts" and task_name != "similarity":
        from .exp_downstream import make_tokenizer
        return (lambda: make_tokenizer("gpe_ts", task_name),
                lambda: make_tokenizer("geo_ts", task_name))
    from .exp_gpe_suite import make_encoder
    return (lambda: make_encoder("gpe"), lambda: make_encoder("geo"))


def run_task(task, kind, sweeps, seed, channels="spatial"):
    train, test = task.train, task.test
    mk_gpe, mk_geo = _encoders(task.name, channels)
    toks = {"gpe": mk_gpe(), "geo": mk_geo(),
            "geo_canon": FramedTokenizer(mk_geo(), "GEO (canonical frame)"),
            "gpe_canon": FramedTokenizer(mk_gpe(), "GPE in canonical frame")}
    models = {}
    # The frame belongs to the CITY, not to a split: it is fitted on every
    # point of the city (training and test trajectories, no labels). Fitting
    # it on the test split alone gives a different frame even when nothing is
    # moved -- other users, other neighbourhoods -- and the model then sees
    # shifted codes. Labels are only ever used from the training split.
    city = list(train) + list(test)
    for k, tok in toks.items():
        tok.fit(city)
        t0 = time.perf_counter()
        models[k] = task.fit(tok, kind, seed)
        print(f"    trained {k:10s} ({time.perf_counter() - t0:.0f}s)")

    ref = np.concatenate([t.lonlat for t in city]).mean(0)
    train_box = bbox(train)
    n_tr = len(train)

    def score(row, moved_city):
        # the whole city is moved; the frame is re-fitted on all of it and
        # the scores are computed on its test part
        moved = moved_city[n_tr:]
        if row == "GPE":
            return task.score(models["gpe"], toks["gpe"], moved)
        if row == "GPE + space shift":
            ss = space_shift(moved, bbox(moved), train_box)
            ss = [Traj(a.lonlat, a.t, b.uid, b.label) for a, b in zip(ss, moved)]
            return task.score(models["gpe"], toks["gpe"], ss)
        if row == "GEO (fixed frame)":
            return task.score(models["geo"], toks["geo"], moved)
        if row == "GEO (origin re-fit)":
            from ..frame import fit_frame       # the configured frame rule
            t2 = copy.deepcopy(toks["geo"])
            fit_frame(t2.loc, moved_city, force=True)
            return task.score(models["geo"], t2, moved)
        key = "geo_canon" if row.startswith("GEO") else "gpe_canon"
        return task.score(models[key], copy.deepcopy(toks[key]).refit(moved_city), moved)

    m = task.metric
    out = {"centre_lonlat": [float(ref[0]), float(ref[1])], "metric": m,
           "higher_is_better": task.higher, "n_train": len(train),
           "n_test": len(test), "sweeps": {}}
    for sweep, values in sweeps.items():
        res = {"values": list(values), "rows": {r: [] for r in ROWS}}
        for v in values:
            moved_city = _moved(city, ref, sweep, v)
            for r in ROWS:
                res["rows"][r].append(score(r, moved_city))
            print(f"    {sweep:11s} {v:>7g}  {m}: " + "  ".join(
                f"{r.split(' (')[0][:3]}{'*' if 'canon' in r else ''}"
                f"={res['rows'][r][-1][m]:.3f}" for r in ROWS))
        out["sweeps"][sweep] = res
    out["in_place"] = {r: score(r, city) for r in ROWS}   # nothing moved
    return out


def _mean_runs(runs):
    """Average the metric dicts over seeds (and keep the spread)."""
    def avg(cells):
        keys = [k for k, v in cells[0].items() if isinstance(v, (int, float))]
        d = {k: float(np.mean([c[k] for c in cells])) for k in keys}
        if len(cells) > 1:
            d.update({k + "_std": float(np.std([c[k] for c in cells])) for k in keys})
        return d
    out = copy.deepcopy(runs[0])
    for sweep, res in out["sweeps"].items():
        for r in res["rows"]:
            res["rows"][r] = [avg([x["sweeps"][sweep]["rows"][r][i] for x in runs])
                              for i in range(len(res["values"]))]
    for r in out["in_place"]:
        out["in_place"][r] = avg([x["in_place"][r] for x in runs])
    return out


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def run(datasets=("tdrive", "porto", "roma", "ais", "geolife"), paths=None,
        tasks=("similarity", "eta", "mode"), kinds=("lstm",),
        channels="spatial",
        latitudes=(0.0, 20.0, 40.0, 60.0, 70.0),
        angles=(0.0, 15.0, 30.0, 45.0, 60.0, 90.0),
        shifts_km=(0.0, 1.0, 10.0, 100.0, 1000.0),
        n_train=None, n_test=2000, max_traj=20000, epochs=5, bs=128, lr=1e-3,
        seeds=(0,), device="cpu", out=None, eta_length_feature=True,
        eta_split_stops_min=5.0, eta_stop_radius_m=100.0):
    cfg = dict(epochs=epochs, bs=bs, lr=lr, device=device, n_train=n_train,
               n_test=n_test, eta_length_feature=bool(eta_length_feature),
               eta_split_stops_min=float(eta_split_stops_min or 0.0),
               eta_stop_radius_m=float(eta_stop_radius_m))
    sweeps = {"latitude": tuple(latitudes), "rotation": tuple(angles),
              "translation": tuple(shifts_km)}
    sweeps = {k: v for k, v in sweeps.items() if len(v)}
    raw, skipped = load_available(
        datasets, paths or {},
        lambda n: ({"n": (n_train or 4 * n_test) + n_test} if n.startswith("synthetic")
                   else {"max_traj": max_traj}),
        required=1, what="relocate")
    res = {"relocate": True, "rows": list(ROWS), "kinds": list(kinds),
           "tasks": list(tasks), "channels": channels,
           "units": {"latitude": "degrees north", "rotation": "degrees",
                     "translation": "km east"},
           "datasets": {}, "skipped_datasets": skipped, "skipped_tasks": {},
           "seeds": list(seeds)}
    for name, trajs in raw.items():
        for tname in tasks:
            data = trajs
            try:
                if tname == "mode" and name == "geolife":
                    from ..data import load_dataset
                    data = load_dataset("geolife", (paths or {}).get("geolife"),
                                        max_traj=max_traj, labelled_only=True)
                task = TASKS[tname](cfg).prepare(data)
            except (ValueError, FileNotFoundError) as e:
                res["skipped_tasks"][f"{name}/{tname}"] = str(e)
                print(f"  !! SKIPPED {tname} on {name}: {e}")
                continue
            for kind in kinds:
                print(f"[relocate] {name} / {tname} / {kind}: "
                      f"{len(task.train)} train, {len(task.test)} test")
                runs = [run_task(task, kind, sweeps, s, channels) for s in seeds]
                res["datasets"].setdefault(name, {}).setdefault(kind, {})[tname] = \
                    _mean_runs(runs)
                save_results(res, out)
    if not res["datasets"]:
        raise FileNotFoundError("relocate: no usable dataset / task")
    _summary(res)
    save_results(res, out)
    return res


def _summary(res):
    print("\n==== relocated-city test: in place -> worst value along each sweep ====")
    for name, by_kind in res["datasets"].items():
        for kind, by_task in by_kind.items():
            for tname, d in by_task.items():
                m, hi = d["metric"], d["higher_is_better"]
                print(f"[{name} / {tname} / {kind}]  {m} "
                      f"({'higher' if hi else 'lower'} is better)")
                for r in res["rows"]:
                    parts = [f"{sw} {(min if hi else max)(c[m] for c in s['rows'][r]):.3f}"
                             for sw, s in d["sweeps"].items()]
                    print(f"  {r:24s} in place {d['in_place'][r][m]:.3f} | "
                          + "  ".join(parts))
