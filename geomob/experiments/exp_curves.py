"""Learning curves: how much training data does each encoding need?

    python -m geomob.cli curves --config geomob.toml

Every downstream task (similarity, trajectory-user linking, travel time,
mode detection, anomaly detection) is trained from scratch on growing
numbers of training trajectories (`budgets`, default 50 .. 5000, plus all of
them with `--all`), several seeds each, with the same test set throughout.
The same splits, models and metrics as `downstream`, with the protocol for
small budgets:

    early stopping   each run holds out 10 % of its own budget (8 .. 1000)
                     and keeps its best epoch on it (not for anomaly
                     detection, which has no labels to validate on)
    min_steps        at least this many optimisation steps (default 200)

The baselines are refitted on each budget too (travel time: a line on path
length and departure time; mode: hand-crafted kinematics + logistic
regression), so every curve has the reference a reviewer will ask for.
"""
from __future__ import annotations

import inspect
import time

from ..config import save_results
from ..data import load_dataset
from . import exp_downstream as D

TASK_RUNNERS = {"similarity": D.task_similarity, "tul": D.task_tul,
                "eta": D.task_eta, "mode": D.task_mode, "anomaly": D.task_anomaly}
METRIC = {"similarity": ("KP@10", True), "tul": ("acc@1", True),
          "eta": ("MAE", False), "mode": ("macro_F1", True),
          "anomaly": ("latent_knn.all", True)}


def get_metric(cell, task):
    m = METRIC[task][0]
    if task == "anomaly":
        return cell["latent_knn"]["all"]
    return cell[m]


def run(datasets=("tdrive", "porto", "geolife"), paths=None,
        tasks=("similarity", "tul", "eta", "mode", "anomaly"),
        encoders=("gpe", "geo"), budgets=(50, 100, 200, 500, 1000, 5000),
        include_all=False, kind="lstm", seeds=(0, 1, 2, 3, 4), epochs=10, bs=64,
        lr=1e-3, max_traj=20000, min_steps=200, early_stopping=True,
        min_trips=10, sim_n_test=2000, eta_length_feature=True,
        eta_split_stops_min=5.0, eta_stop_radius_m=100.0, eta_max_min=180.0,
        device="cpu", out=None):
    defaults = {k: v.default for k, v in inspect.signature(D.run).parameters.items()
                if v.default is not inspect.Parameter.empty}
    cfg = dict(epochs=epochs, bs=bs, lr=lr, device=device, min_trips=min_trips,
               eta_step_m=defaults["eta_step_m"], eta_max_min=eta_max_min,
               mode_split=defaults["mode_split"], anomaly_rate=defaults["anomaly_rate"],
               severity=defaults["severity"], z_dim=defaults["z_dim"], k=defaults["k"],
               sim_n_test=sim_n_test, eta_length_feature=bool(eta_length_feature),
               eta_split_stops_min=float(eta_split_stops_min or 0.0),
               eta_stop_radius_m=float(eta_stop_radius_m),
               min_steps=int(min_steps or 0), early_stopping=bool(early_stopping),
               anomaly_ablations=False)
    budgets = sorted({int(b) for b in budgets if b and b > 0})
    plan = list(budgets) + ([0] if include_all else [])       # 0 = all of them
    res = {"curves": True, "datasets": {}, "tasks": list(tasks),
           "encoders": {k: D.ENCODER_NAMES[k] for k in encoders},
           "budgets": budgets, "include_all": bool(include_all), "kind": kind,
           "seeds": list(seeds),
           "protocol": {k: cfg[k] for k in ("epochs", "min_steps", "early_stopping",
                                            "eta_length_feature",
                                            "eta_split_stops_min")},
           "skipped": {}}
    for name in datasets:
        kw = {"n": min(max_traj, 3000)} if name.startswith("synthetic") else {"max_traj": max_traj}
        try:
            trajs = load_dataset(name, (paths or {}).get(name), **kw)
        except (FileNotFoundError, ValueError, KeyError, OSError) as e:
            res["skipped"][name] = str(e).splitlines()[0][:300]
            print(f"  !! SKIPPED dataset '{name}': {res['skipped'][name]}")
            continue
        for task in tasks:
            data = trajs
            if task == "mode":
                if name == "geolife":
                    try:
                        data = load_dataset("geolife", (paths or {}).get("geolife"),
                                            max_traj=max_traj, labelled_only=True)
                    except (FileNotFoundError, ValueError) as e:
                        res["skipped"][f"{name}/mode"] = str(e)[:300]
                        continue
                elif not any(t.label for t in trajs):
                    continue
            enc = tuple(encoders)
            if task == "similarity":          # +time+speed is the base model here
                enc = tuple(k for k in enc if not (k.endswith("_ts") and k[:-3] in enc))
            cell = {"budgets": [], "by_budget": {}}
            for b in plan:
                t0 = time.perf_counter()
                print(f"[curves] {name} / {task} / {b or 'all'} trajectories")
                try:
                    grid, base, meta = TASK_RUNNERS[task](
                        data, enc, (kind,), seeds, dict(cfg, train_budget=b or None))
                except (ValueError, IndexError, KeyError, ZeroDivisionError) as e:
                    res["skipped"][f"{name}/{task}/{b}"] = f"{type(e).__name__}: {e}"
                    print(f"  !! {name}/{task} at {b}: {e}")
                    continue
                n_avail = meta.get("n_train")
                n_used = min(b, n_avail) if (b and n_avail) else n_avail
                cell["budgets"].append(int(n_used or b))
                cell["by_budget"][str(b or "all")] = {
                    "n_train": int(n_used or 0), "n_available": n_avail,
                    "results": {k: v[kind] for k, v in grid.items()},
                    "baselines": base, "seconds": time.perf_counter() - t0}
            if cell["by_budget"]:
                res["datasets"].setdefault(name, {})[task] = cell
                save_results(res, out)
    if not res["datasets"]:
        raise FileNotFoundError("curves: no usable dataset / task")
    _summary(res)
    save_results(res, out)
    return res


def _summary(res):
    print("\n==== learning curves ====")
    for name, by_task in res["datasets"].items():
        for task, cell in by_task.items():
            m, hi = METRIC[task]
            print(f"[{name} / {task}] {m} ({'higher' if hi else 'lower'} is better)")
            keys = list(cell["by_budget"])
            print("  " + "budget".ljust(26) + "".join(f"{k:>10s}" for k in keys))
            for enc, label in res["encoders"].items():
                vals = []
                for k in keys:
                    r = cell["by_budget"][k]["results"].get(enc)
                    vals.append(f"{get_metric(r, task):10.3f}" if r else " " * 10)
                print("  " + label.ljust(26) + "".join(vals))
