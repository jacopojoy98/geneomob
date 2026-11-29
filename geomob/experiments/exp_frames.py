"""Frame against encoding: where do GEO's robustness and transfer come from?

    python -m geomob.cli frames --config geomob.toml

The robustness suites show that "GPE in GEO's frame" is as invariant as GEO.
That is expected (any encoder that only sees canonical coordinates is
invariant), and it means the frame and the encoding must be compared
deliberately. This experiment crosses three encodings of position with two
coordinate systems:

                    raw lon/lat                 GEO's frame
    GPE             GPE as published            GPE in GEO's canonical frame
    XY              coordinates, min-max over   canonical coordinates
                    the training city (GPE's XY)
    GEO             GEO's lattice on raw        GEO as usual (frame re-fitted
                    lon/lat, headings from      without labels)
                    east, no frame

(`--encodings` can add "geo_loc": GEO's location lattice alone, without the
movement channels.) Spatial channels only, so the question is about how
position is represented; for travel time every row also gets the path
length (see `eta_length_feature`).

Each row is trained once per dataset and scored under five conditions:

    in domain      the test split as it is
    city moved     the whole test city translated / rotated (worst over the
                   sweep); framed rows re-fit their frame on the moved city
    trips moved    every test trip moved on its own (worst over the sweep);
                   no frame can be re-fitted
    zero-shot      the model applied to every other dataset (framed rows
                   re-fit on it; travel time: calibrated on `calib_n` trips)
    few-shot       trained from scratch on `budgets` trajectories only

Frames here use the median origin (`--frame-origin`), because a frame must
move with a moved city; transfer_suite's anchor frames are for datasets of
the same city.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from .. import config as _cfg
from ..config import save_results
from ..data import Traj, load_available
from .exp_relocate import TASKS, FramedTokenizer
from .exp_robust import make_sweeps, move_city, move_trips, using
from .exp_transfer import Domain, _mean, order_budgets, score, train

ENCODINGS = {"gpe": "GPE", "xy": "XY", "geo": "GEO", "geo_loc": "GEO location only"}
COORDS = {"raw": "raw lon/lat", "frame": "GEO frame"}
CONDITIONS = ("in_domain", "city_moved", "trips_moved", "zero_shot")
COND_LABEL = {"in_domain": "in domain", "city_moved": "city moved\n(worst)",
              "trips_moved": "trips moved\n(worst)", "zero_shot": "zero-shot\n(mean)"}


def row_name(enc, coords):
    return f"{ENCODINGS[enc]} · {COORDS[coords]}"


class Raw:
    """An encoder on raw longitude/latitude: nothing is fitted to the city,
    except XY's min-max box on the training city (GPE's XY baseline).
    `refit` does nothing: there is no frame."""

    def __init__(self, inner, name):
        self.inner, self.name = inner, name

    @property
    def dim(self):
        return self.inner.dim

    def fit(self, trajs, force=False):
        from ..encoders import RawXY
        if isinstance(self.inner.loc, RawXY):
            self.inner.loc.fit(np.concatenate([t.lonlat for t in trajs]))
        return self

    def refit(self, trajs):
        return self

    def __call__(self, traj):
        return self.inner(traj)

    def __getattr__(self, n):
        if n in ("inner", "name") or n.startswith("__"):
            raise AttributeError(n)
        if n in ("frontend", "raw_cols"):
            return getattr(self.inner, n)
        raise AttributeError(n)


def make_row(enc, coords, origin="median"):
    """A fresh tokenizer for one row of the table."""
    from ..encoders import RawXY
    from .exp_gpe_suite import geo_parts, gpe_encoder
    from .exp_similarity import Tokenizer
    name = row_name(enc, coords)
    if enc == "gpe":
        inner = Tokenizer(loc=gpe_encoder(), name=name)
    elif enc == "xy":
        inner = Tokenizer(loc=RawXY(normalize=True), name=name)
    elif enc in ("geo", "geo_loc"):
        loc, disp = geo_parts()
        if coords == "raw":
            loc.coords = "lonlat"         # GEO's wavelengths on R*lon, R*lat
        inner = Tokenizer(loc=loc, disp=None if enc == "geo_loc" else disp, name=name)
    else:
        raise SystemExit(f"frames: unknown encoding {enc!r}; one of {list(ENCODINGS)}")
    if coords == "raw":
        return Raw(inner, name)
    return FramedTokenizer(inner, name, origin=origin)


def _with_test(dom, test):
    d = copy.copy(dom)
    d.test = list(test)
    return d


def _worst(cells, metric, higher):
    vals = [c[metric] for c in cells]
    i = int(np.nanargmin(vals) if higher else np.nanargmax(vals))
    return cells[i]


def run_seed(domains, kind, seed, cfg, rows, sweeps, budgets):
    """One seed: every row trained on every dataset, scored everywhere."""
    names = list(domains)
    out = {"by_dataset": {}, "zero_shot": {}, "calibrated": {}}
    states, toks = {}, {}
    pairs = [p for sw in sweeps.values() for p in sw if p != (0.0, 0.0)]
    for n in names:
        dom = domains[n]
        m, hi = dom.task.metric, dom.task.higher
        ref = np.concatenate([t.lonlat for t in dom.city]).mean(0)
        n_tr = len(dom.train)
        out["by_dataset"][n] = {}
        for (enc, coords), rname in rows.items():
            t0 = time.perf_counter()
            tok = make_row(enc, coords, cfg["frame_origin"])
            tok.fit(dom.city)
            st = train(dom, tok, dom.subset(1.0, seed), kind, seed, cfg)
            states[n, rname], toks[n, rname] = st, tok
            cell = {"in_domain": score(dom, st, tok)}
            city, trips = [], []
            for d_km, a_deg in pairs:
                moved = move_city(dom.city, ref, d_km, a_deg)
                t2 = copy.deepcopy(tok).refit(moved)
                city.append(score(_with_test(dom, moved[n_tr:]), st, t2))
                mt = move_trips(dom.test, d_km, a_deg,
                                seed=(int(1000 * d_km + a_deg) + seed) % (2 ** 31))
                trips.append(score(_with_test(dom, mt), st, tok))
            if pairs:
                cell["city_moved"] = _worst(city, m, hi)
                cell["trips_moved"] = _worst(trips, m, hi)
            cell["few_shot"] = {}
            for b in budgets:
                t3 = make_row(enc, coords, cfg["frame_origin"])
                t3.fit(dom.city)
                s3 = train(dom, t3, dom.subset(b, seed), kind, seed, cfg)
                cell["few_shot"][f"{int(b)}"] = score(dom, s3, t3)
            out["by_dataset"][n][rname] = cell
            print(f"    {n:8s} {rname:28s} in domain {cell['in_domain'][m]:.3f}"
                  + (f"  city {cell['city_moved'][m]:.3f}  trips "
                     f"{cell['trips_moved'][m]:.3f}" if pairs else "")
                  + "".join(f"  {k}: {v[m]:.3f}" for k, v in cell["few_shot"].items())
                  + f"  ({time.perf_counter() - t0:.0f}s)")
    for src in names:
        for dst in names:
            if src == dst:
                continue
            S, T = domains[src], domains[dst]
            if T.task.name == "mode" and S.classes != T.classes:
                continue
            key = f"{src}→{dst}"
            out["zero_shot"][key], out["calibrated"][key] = {}, {}
            for rname in rows.values():
                t2 = copy.deepcopy(toks[src, rname]).refit(T.city)
                st = dict(states[src, rname], _foreign=True)
                out["zero_shot"][key][rname] = score(T, st, t2, True)
                if T.task.name == "eta" and cfg.get("calib_n"):
                    out["calibrated"][key][rname] = score(
                        T, st, t2, True, calib=T.subset(float(cfg["calib_n"]), seed))
    if not out["calibrated"] or not any(out["calibrated"].values()):
        out.pop("calibrated")
    return out


def run(datasets=("tdrive", "porto", "geolife"), paths=None,
        tasks=("similarity", "eta", "mode"), kinds=("lstm",),
        encodings=("gpe", "xy", "geo"), budgets=(50, 200),
        shifts_km=(1.0, 10.0, 100.0, 1000.0), angles=(15.0, 45.0, 90.0),
        combined=("10:30", "100:45"), n_train=None, n_test=2000,
        max_traj=20000, epochs=5, bs=128, lr=1e-3, seeds=(0,), device="cpu",
        frame_origin="median", early_stopping=True, min_steps=200, calib_n=50,
        eta_length_feature=True, eta_split_stops_min=5.0, eta_stop_radius_m=100.0,
        eta_max_min=180.0, out=None):
    for e in encodings:
        if e not in ENCODINGS:
            raise SystemExit(f"frames: unknown encoding {e!r}; one of {list(ENCODINGS)}")
    budgets = tuple(b for b in order_budgets(budgets) if b > 1)
    cfg = dict(epochs=epochs, ft_epochs=epochs, bs=bs, lr=lr, ft_lr=lr,
               device=device, n_train=n_train, n_test=n_test,
               frame_origin=frame_origin, early_stopping=bool(early_stopping),
               stop_val_frac=0.1, min_steps=int(min_steps or 0), ft_shrink=1.0,
               ft_noise=0.0, calib_n=int(calib_n or 0), eta_max_min=eta_max_min,
               eta_length_feature=bool(eta_length_feature),
               eta_split_stops_min=float(eta_split_stops_min or 0.0),
               eta_stop_radius_m=float(eta_stop_radius_m))
    sweeps = make_sweeps(shifts_km, angles, combined)
    rows = {(e, c): row_name(e, c) for e in encodings for c in COORDS}
    raw, skipped = load_available(
        datasets, paths or {},
        lambda n: ({"n": (n_train or 4 * n_test) + n_test} if n.startswith("synthetic")
                   else {"max_traj": max_traj}),
        required=1, what="frames")
    res = {"frames": True, "rows": list(rows.values()), "encodings": list(encodings),
           "coords": list(COORDS), "conditions": list(CONDITIONS),
           "budgets": [int(b) for b in budgets], "tasks": list(tasks),
           "kinds": list(kinds), "seeds": list(seeds),
           "sweeps": {k: [list(p) for p in v] for k, v in sweeps.items()},
           "protocol": {k: cfg[k] for k in ("frame_origin", "early_stopping",
                                            "min_steps", "calib_n",
                                            "eta_length_feature",
                                            "eta_split_stops_min")},
           "results": {}, "skipped_datasets": skipped, "skipped_tasks": {}}
    base_hp = copy.deepcopy(_cfg.HP)
    for tname in tasks:
        domains = {}
        for name, trajs in raw.items():
            data = trajs
            try:
                if tname == "mode" and name == "geolife":
                    from ..data import load_dataset
                    data = load_dataset("geolife", (paths or {}).get("geolife"),
                                        max_traj=max_traj, labelled_only=True)
                domains[name] = Domain(name, TASKS[tname](dict(cfg)).prepare(data))
            except (ValueError, FileNotFoundError) as e:
                res["skipped_tasks"][f"{name}/{tname}"] = str(e)
                print(f"  !! {tname} on {name}: {e}")
        if not domains:
            continue
        some = next(iter(domains.values())).task
        for kind in kinds:
            print(f"[frames] {tname} / {kind}: " + ", ".join(
                f"{n} {len(d.train)}/{len(d.test)}" for n, d in domains.items()))
            with using(base_hp):
                runs = [run_seed(domains, kind, s, cfg, rows, sweeps, budgets)
                        for s in seeds]
            r = _mean(runs)
            r.update(metric=some.metric, higher_is_better=some.higher,
                     datasets=list(domains))
            if tname == "eta":                  # what a model must beat
                r["baselines"] = {n: d.task.baselines for n, d in domains.items()
                                  if getattr(d.task, "baselines", None)}
            res["results"].setdefault(tname, {})[kind] = r
            save_results(res, out)
    if not res["results"]:
        raise FileNotFoundError("frames: no usable dataset / task")
    _summary(res)
    save_results(res, out)
    return res


def _summary(res):
    print("\n==== frame against encoding ====")
    for tname, by_kind in res["results"].items():
        for kind, r in by_kind.items():
            m = r["metric"]
            print(f"[{tname} / {kind}]  {m} ({'higher' if r['higher_is_better'] else 'lower'}"
                  " is better)")
            for n, rows in r["by_dataset"].items():
                print(f"  {n}")
                for rname, c in rows.items():
                    zs = [v[rname][m] for k, v in (r.get("calibrated") or r["zero_shot"]).items()
                          if k.endswith("→" + n) and rname in v]
                    print(f"    {rname:28s} in domain {c['in_domain'][m]:.3f}"
                          + (f"  city {c['city_moved'][m]:.3f}  trips {c['trips_moved'][m]:.3f}"
                             if "city_moved" in c else "")
                          + (f"  zero-shot {np.mean(zs):.3f}" if zs else "")
                          + "".join(f"  {k}: {v[m]:.3f}" for k, v in c["few_shot"].items()))
