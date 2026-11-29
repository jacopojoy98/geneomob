# Equivariant tokenization of mobility trajectories — experiment code

Code for the experiments in *Equivariant Tokenization of Human Mobility
Trajectories via Group Equivariant Operators*, including the comparisons
against **GPE** (Liu et al., *Global Position Embedding for Trajectory
Similarity Computation*, KDD '25).

## 0. Install check and partial data (read this first)

**Always replace the whole `geomob/` folder** when updating; never copy single
files over an older copy. A mixed install produces errors such as
`cannot import name 'SpeedGEO' from 'geomob.encoders'` or
`No module named 'geomob.figures'`. One command finds every such problem:

```bash
python -m geomob.cli selfcheck        # or: python -m geomob.selfcheck
```

**Running with only some datasets.** Nothing needs every corpus:

```bash
# what is found, and where (add --load to actually read each one)
python -m geomob.cli datasets --paths geolife=/data/Geolife roma=/data/roma.txt

# everything, on whatever is available; missing datasets are skipped and named
python -m geomob.cli run_all --paths geolife=/data/Geolife roma=/data/roma.txt
python -m geomob.cli run_all --quick --paths geolife=/data/Geolife   # smoke test
```

* `gpe_suite` and `run_all` load each requested dataset, print
  `!! SKIPPED dataset 'porto': <reason>` for the ones they cannot use, and
  carry on. The results JSON records them under `skipped_datasets`, and table
  captions / figure titles say "Not included (data unavailable): porto, ...",
  so a partial run is never mistaken for the full comparison.
* With a single usable dataset the zero-shot global matrix (GPE Table 4,
  right) is omitted with a note; local metrics, timing, dims, architectures
  and the road-network part still run. If `--road-dataset` is missing, the
  first available dataset is used instead (noted in the JSON).
* `downstream` skips, and records under `skipped_tasks`, any task the corpus
  cannot support (e.g. `mode` without `labels.txt`), and runs the others.
* `run_all` runs: gpe_suite on the available real corpora, downstream on
  GeoLife (skipped if absent), the synthetic channel-aligned anomaly test
  (needs no data), then figures + `tables.tex`. `run_all_status.json` lists
  what ran, what was skipped and why.
* Single-dataset commands (`benchmark`, `anomaly --dataset porto`, ...) stop
  with a one-line reason instead of a traceback when their dataset is absent.

## Running every experiment: `run_experiments.sh`

```bash
QUICK=1 bash run_experiments.sh      # tiny sizes: checks the whole pipeline (minutes)
bash run_experiments.sh              # the full run -> results6/, figures/IMG6/
N_EXP=7 bash run_experiments.sh      # another numbered run
```

Data paths come from `DATA_PORTO`, `DATA_TDRIVE` and `DATA_GEOLIFE` (defaults in
the script); missing datasets are skipped. Two more cities are optional:
`DATA_SF` (San Francisco taxis, Cabspotting) and `DATA_ROMA` (Rome taxis). When
set, every step except the search and `gpe_suite` uses them too; a fourth city
is most useful for transfer (three sources for each target). Steps, in order,
with the question each one answers:

| step | results file | question |
|---|---|---|
| 1 `search` | `search/best.toml` | GEO's settings, scored on validation data only |
| 2 `gpe_suite` | `gpe_suite.json` | in domain: on GPE's own benchmark, is GEO at least as good? |
| 3 `downstream` | `downstream_<dataset>.json` | in domain: do movement and time help real tasks? |
| 4 `robust --scope city --diagnostics` | `robust_city.json` | robustness: does a trained model survive a moved city? |
| 5 `transfer_suite --multi-source` | `transfer_suite.json` | transfer: zero-shot, calibrated, few labels, from scratch, from all other datasets at once; channel ablation |
| 6 `frames` | `frames.json` | where do robustness and transfer come from: the frame or the encoding? |
| 7 `robust --scope trip --ablations drop` | `robust_trip.json` | robustness of the channels themselves; channel ablation |
| 8 `downstream --encoders geo_ts --backbones lstm --ablations drop` | `ablation/downstream_<dataset>.json` | which channel matters for which task |
| 9 `curves` | `curves.json` | sample efficiency: how much training data does each encoding need? |
| 10 `relocate` | `relocate.json` | appendix: the city moved to other latitudes |
| 11 `anomaly` | `anomaly_synthetic.json` | case study: anomaly types aligned to channels |
| 12 figures | `figures/IMG<n>/`, `.../ablation_in_domain/`, `.../search/` | everything above, `tables.tex`, the search analysis |

`--multi-source` is passed when three or more datasets are found. The curves
are the most expensive new step (datasets x 5 tasks x 7 budgets x 5 seeds x 3
encoders, most of them small); `encoders = ["gpe", "geo"]` in `[curves]`
halves it.

- **Resumable.** A step whose results file exists is skipped, so relaunching
  continues an interrupted run; delete a file to redo that step. A failed step
  is listed at the end (log in `results<n>/logs/`) and the other steps still
  run.
- **One GEO configuration** (from step 1) is used everywhere, except in
  `transfer_suite` when `TRANSFER_SEARCH=1` (the default). There
  `transfer_suite` runs its own search over the same `[search_space]`, selected
  on in-domain and zero-shot validation scores (`select_on = "both"`).
  `TRANSFER_SEARCH=0` uses step 1's settings there too.
- **Figures.** Steps 2–11 are rendered together. Two runs of the same
  experiment (the two `robust` scopes) get their file name appended, e.g.
  `fig_robust_eta__robust_trip`. The in-domain ablation has its own folder,
  because its results files hold GEO only. `analyze_search.py` (next to the
  script) analyses the search.

## Config file: every hyperparameter in one place, saved with the results

```bash
python -m geomob.cli config --write geomob.toml     # regenerate the template
python -m geomob.cli run_all   --config geomob.toml
python -m geomob.cli gpe_suite --config geomob.toml --epochs 2   # a flag beats the file
```

`geomob.toml` (shipped next to this README, generated from the CLI itself)
lists every option of every command commented out at its default, plus:

* `[paths]` dataset locations (these beat exported `DATA_<NAME>` variables);
* `[filters]` optional: keep only trajectories inside a lon/lat box, per
  dataset (e.g. to drop GeoLife's trips outside Beijing); also `--bbox`;
* `[common]` options applied to every command that has them (`device`, `seeds`);
* `[model]` sequence-model architecture (`hidden`, `layers`, `heads`, `dropout`),
  used by every experiment;
* `[encoders]` GPE / GEO / time / speed hyperparameters (`h`, wavelength
  ranges, number of scales, angular harmonics, ...) used by `gpe_suite`,
  `downstream` and `run_all`;
* `[<command>]` that command's options, named like its flags with `-` -> `_`.
  Under `run_all`, the `[gpe_suite]`, `[downstream]` and `[anomaly]` sections
  configure the corresponding steps (they beat `--quick`'s sizes).

Precedence: defaults < `[common]` < `[<command>]` < command-line flags.
Unknown sections, keys or values are rejected with a suggestion
(`unknown key 'epoch' in [gpe_suite]. Did you mean: epochs?`).

**What is saved.** Every results JSON gains a `_run` block: command and argv,
the config file path *and its full text*, every resolved option (including
defaults nobody touched), `[model]` / `[encoders]`, the data paths, and the
versions of geomob, Python, numpy, torch, ... Beside `results/x.json` a
`results/x.config.toml` is written that reproduces the run:

```bash
python -m geomob.cli gpe_suite --config results/gpe_suite.config.toml
```

Under `run_all`, each step's JSON records the options that step actually ran
with, and `run_all_status.json` records the `run_all` invocation itself.

## GEO's frame: origin, orientation, and raw longitude/latitude

```toml
[encoders]
frame_origin = "anchor"        # mean (default) | median | anchor
frame_orientation = "grid"     # none (default) | grid | pca
frame_anchors = {lisbon = [-9.1393, 38.7223]}   # extra anchors, optional
geo_coords = "metric"          # metric (default) | lonlat
```

* **Origin.** `mean` is the centre of mass of the training points (the old
  behaviour; with a few far-away trips it moves ~10 km between two halves of
  the same data). `median` is the geometric median: it moves <1 km between
  halves, and it moves with the city when the city is shifted or turned.
  `anchor` uses a fixed city centre (built in: Beijing, Porto, Rome, San
  Francisco, Singapore, New York; add your own), so training, validation, test
  and every run share exactly the same frame. If no anchor lies within
  `frame_anchor_radius_km` of the data, the median is used and a note printed.
* **Orientation.** `grid` turns the x-axis to the dominant street direction
  (from the 4th harmonic of step headings; of the four grid-aligned choices the
  one nearest the principal axis is taken). `pca` uses the principal axis.
* **One rule everywhere.** Training, the zero-shot "frame re-anchored" rows,
  and the relocation test's re-fitted rows all use the same rule. The frame
  used is saved in each gpe_suite row (`frame`).
* **`geo_coords = "lonlat"`** feeds GEO's toroidal part raw longitude and
  latitude (x = R lon, y = R lat, in radians: metres at the equator), i.e.
  GPE's coordinates with GEO's wavelengths -- the missing cell of the
  {coordinates} x {scales} comparison. It has no frame to re-fit; the
  displacement channel stays metric. Works with learned wavelengths too.
* Defaults reproduce earlier versions exactly. The standalone `anomaly`,
  `audit`, `tokens` commands keep their own fixed frames.

## Learned wavelengths

```toml
[encoders]
learn_lambdas = "both"        # none (default) | loc | disp | both
learn_lambda_min_m = 0.0      # scales starting below this stay fixed
lambda_lr_scale = 1.0         # how fast log-wavelengths move (try 5-10 on small data)
gpe_learn_freqs = true        # fairness control: GPE learns its frequencies too
```

The wavelengths start on the usual lam_min..lam_max ladder and are trained with
the model (parametrised as log lam, so they stay positive). Equivariance is
kept for any value: each location block still rotates under a translation,
only by an angle set by the learned wavelength; the radial block still depends
on |dx| alone. At initialisation the learnable pipeline reproduces the fixed
codes to ~1e-4 (phases are computed in float64). The learned wavelengths are
saved in every results file (`learned_wavelengths_m` in gpe_suite,
`_wavelengths_m` per seed in downstream). Works in gpe_suite, downstream
(TUL / ETA / mode), search and relocate; the anomaly autoencoder keeps fixed
codes because it reconstructs its input. `learn_lambdas` can itself go in
`[search_space]`.

## Seeds as replicates, and GEO against GPE head to head

Set several seeds (`[common] seeds = [0, 1, 2, 3, 4]`). Every results file now
keeps each seed's numbers, and the figure builder uses them in three ways:

* **CD diagrams use one block per seed** (the title says e.g. "150 blocks
  (30 settings x 5 seeds)"). The critical difference shrinks as
  1/sqrt(blocks), so 5 seeds shortens the bar by a factor of about 2.2. This
  shows the ranking is stable against training randomness on *these*
  datasets; it does not show it would hold on new datasets.
* **`fig_paired_similarity`, `fig_paired_downstream`**: one row per setting,
  the relative improvement of GEO over GPE (matched channels) with its 95%
  interval over seeds; filled points are significant in a paired t-test over
  seeds after Holm correction. Needs 3 or more seeds for intervals.
* **`paired_tests.csv`** and a summary table in `tables.tex`.

## Relocated-city test (equivariance under a change of place)

```bash
python -m geomob.cli relocate --config geomob.toml --out results/relocate.json
```

Each model is trained once where the city is. The test set is then moved as
one rigid body: to other latitudes, turned about its centre, or shifted east.
Nothing on the ground changes, only the coordinates. Tasks: `similarity`
(control), `eta` and `mode` (supervised; the answer cannot depend on where the
city is). The frame is fitted on the whole city (train + test, no labels) and
re-fitted on the whole moved city; scores are on the test part. With
`seeds = [0, 1, 2]` every point is a mean over seeds and the spread is kept.

Figures (v0.9.2):

* **`fig_relocate_<task>`** -- the main figure, four lines in a 2 x 2 code.
  Colour = encoding (GPE orange, GEO blue); line = frame (dotted, hollow
  markers: coordinates of the training city; solid, filled: frame re-fitted on
  the moved city without labels). So: GPE as trained, GEO with the frame left
  behind, GEO re-fitted, and GPE fed GEO's re-fitted frame (the diagnostic that
  separates frame from encoding). The leftmost point of every panel is the city
  in place, so each line's own reference is in view; bands are +-1 std over
  seeds.
* **`fig_relocate_summary`** -- one dumbbell per method, task and
  dataset / model: score in place (dot) and worst score over every move
  (ring), with the % change (red below -5%). A dot inside its ring means
  nothing was lost. This is the one for the main text; the sweeps can go to
  the appendix.
* **`fig_relocate_all_<task>`** -- every row, for the appendix: adds GEO with
  only the origin re-fitted and GPE with its bounding box remapped onto the
  moved city (an ablation, not the GPE paper's method).
* `tables.tex` -- in place, worst per sweep and the overall % change, main rows
  first.

`run_all` includes it as the `relocate` step. `--channels ts` adds time and
speed to both methods.

How to read it: a flat line means the method does not care where the city is.
The re-fitted GEO line is flat by construction (the experiment verifies it).
The GPE-in-re-fitted-frame line tells you whether an advantage comes from the
frame or from the encoding: if it is as good as re-fitted GEO, the frame is
what matters.

`transfer --dst-lat` and `architectures --transfer-lat` previously moved each
trip separately, stacking them on one point; they now move the city as a whole
(results from those two options before v0.7.0 should be re-run).

## Robustness: GEO with every channel vs GPE as published (`robust`)

```bash
python -m geomob.cli robust --config geomob.toml --seeds 0 1 2 --out results/robust.json
python -m geomob.cli robust --config geomob.toml --search --out results/robust.json  # tune GEO first
python -m geomob.figures results/robust.json -o figures
```

Two methods, each trained once per dataset x task x model x seed:

* **GPE (paper)**: Liu et al. as published. Fixed frequency ladder (Algorithm
  1, `[encoders] h`, `gpe_eps_over_2pi`) on raw longitude/latitude, spatial
  only, no frame. `gpe_learn_freqs` is ignored here on purpose.
* **GEO (full)**: every GEO channel from `[encoders]` (location lattice,
  displacement, time, speed; learned wavelengths if `learn_lambdas` is set),
  with its frame re-fitted on the transformed data without labels. Per task:

  | task | GEO channels | why |
  |---|---|---|
  | similarity | location + displacement + `similarity_extras` (default `speed`) | time is off by default: the two halves of a trip share their timestamps, so it would give the answer away |
  | eta | location + displacement + departure time | speed would encode the answer |
  | mode | location + displacement + time + speed | |

  GEO therefore has more dimensions than GPE (the token sizes are recorded in
  the results); this is the comparison of the two methodologies as wholes.

The **test set** is transformed and every model re-scored, with nothing
retrained:

| sweep | option | default |
|---|---|---|
| translation | `shifts_km` | 1, 10, 100, 1000 km (towards `direction_deg`, 0 = east) |
| rotation | `angles` | 15, 30, 45, 90 degrees |
| translation + rotation | `combined` | `"1:15"`, `"10:30"`, `"100:45"`, `"1000:90"` (km:degrees) |

An empty list drops that sweep. `scope` says what is moved:

* `city` (default): the whole city as one rigid body, as a deployment
  elsewhere would see it. GEO re-fits its frame on the moved city (training +
  test trajectories, no labels); scores use the test trajectories.
* `trip`: every test trajectory on its own (random direction, random turn
  sign, about its own centre). A scattered test set has no common frame, so
  GEO keeps the training frame: this shows what the channels themselves
  tolerate.

`--diagnostics` adds GEO with its frame NOT re-fitted (same trained model, no
extra cost) and GPE trained and tested in GEO's frame (one extra training),
which separate the effect of the frame from that of the channels.

**Search** (`--search`): the values to try are `[search_space]` (same format
as the `search` command). For every dataset x task x model, each candidate GEO
configuration is trained on the training split minus a validation part
(`val_frac`, user-disjoint where there are users) and scored on that part,
untransformed and under every transformation above. `select_on` picks the
winner by the `mean` over all of them (default), the `in_place` value, or the
`worst`. The test set is never looked at, and GPE is not searched (it is run
with the published settings). Files in `<out>_search/` (or `search_dir`):
`trials.jsonl` (the search resumes from it), `search_results.csv`, and
`best_<dataset>_<task>_<model>.toml`. Use `search_epochs` and `search_seeds` to
keep trials cheap. If `[search_space]` holds `[model]` keys, only GEO's model
is tuned.

Outputs: `fig_robust_<task>` (one row of panels per dataset / model, one
column per sweep, the untransformed score at the left of each panel),
`fig_robust_summary` (untransformed vs worst, per method, task and dataset,
with the % change), and a table in `tables.tex`. `run_all --steps ... robust`
runs it without search.

All options also go in a `[robust]` section of the config file, e.g.

```toml
[robust]
tasks = ["eta", "mode"]
seeds = [0, 1, 2]
scope = "city"
combined = ["1:15", "10:30", "100:45", "1000:90"]
search = true
select_on = "mean"
search_epochs = 2
```

**Reproducibility fix (v0.9.3).** Supervised heads (TUL, ETA, mode, the
anomaly autoencoder, relocate) were built before the training seed was set,
so their initial weights depended on what had been trained earlier in the
same process: the same configuration could score differently depending on
the order of a run. They are now initialised from the seed alone. Numbers
from `downstream`, `relocate` and `search` can therefore move slightly
against earlier runs; similarity training was not affected.

**Frame fix (v0.9.3).** With `frame_orientation = "grid"`, a city without a
street grid (grid strength below 0.02; Rome's is about 0.003) used to get a
fixed east axis, which does not turn with the city: a rotated copy then got a
different frame, and GEO was not exactly invariant to rotation there. It now
falls back to the principal axis, which turns with the data, and says so once.

## Transfer across datasets (`transfer_suite`)

```bash
python -m geomob.cli transfer_suite --config geomob.toml --seeds 0 1 2 --out results/transfer.json
python -m geomob.figures results/transfer.json -o figures
```

The same two methods as `robust` (GPE as published; GEO with every channel the
task allows), now trained on one dataset and evaluated on another, for every
ordered pair of the available datasets:

| regime | what is trained | uses target labels? |
|---|---|---|
| in domain | a model on the target's whole training split (the reference) | yes |
| zero-shot | the source model, applied to the target's test split | **no** |
| calibrated (travel time) | zero-shot, with predictions mapped to minutes by a line fitted on `calib_n` (50) labelled target trips | `calib_n` trips |
| fine-tuned | the source model, trained further on a budget of the target's training split | that budget |
| from scratch (`--scratch` only) | a fresh model on the same budget of the target | that budget |

Zero-shot uses no target label. The only adaptation is label-free:
- GEO re-fits its frame on the target city (only if it is another city, see
  below) and reads steps in units of the target's median step.
- With `adapt_norm` (default; off with `--no-adapt-norm`), both methods re-fit
  their per-dimension token standardisation on the target's unlabelled
  training tokens.
- Travel times are read out on the source's label scale.

By default only the two methods are run: GPE as published and GEO with its
frame re-fitted on the target. `--scratch` adds the from-scratch baseline
(the gap between "fine-tuned" and "from scratch" at the same fraction is what
the source contributed); `--diagnostics` adds GEO zero-shot with its frame
left at the source city.

Tasks:
- `similarity` and `eta` by default.
- `mode` only when two datasets have mode labels with the same classes (GeoLife
  alone has them, so it is skipped).
- Similarity uses location + displacement for GEO (`similarity_extras =
  "none"`). The odd/even protocol doubles the sampling interval that the speed
  channel encodes, and datasets differ in sampling rate, which matters even
  more across datasets.

Options:
- `fractions`: the fine-tuning budgets. A value above 1 is a number of target
  trajectories, a value up to 1 a share of the training split (at least 32).
  Default 50, 200, 1000 trajectories and 100 %. Small absolute budgets are
  where a source model can help: 1 % of Porto is already thousands of trips,
  enough to train from scratch.
- `ft_epochs` / `ft_lr` for fine-tuning.
- `similarity_metric` (default KP@10).

**Protocol (v0.9.8).** Five changes, all on by default except shrink-and-perturb.
Each can be turned off to reproduce v0.9.7:

| option | default | what it does | v0.9.7 behaviour |
|---|---|---|---|
| `frame_origin` | `anchor` | GEO's frame sits at the city anchor (built in: Beijing, Porto, Rome, ...; add others with `[encoders] frame_anchors`). Two datasets of the **same city** (T-Drive and GeoLife) then share origin **and** orientation, as GPE shares coordinates; between cities the frame is re-fitted as before. Overrides `[encoders] frame_origin` in this suite only (robust / relocate need a frame that moves with the city). | `median` |
| `[encoders] geo_step_scale` | `median` | GEO's displacement channel reads every step in units of the corpus' median step, rescaled to the training corpus. Sampling intervals differ by an order of magnitude or more between datasets (T-Drive ~3 min, Porto 15 s, GeoLife 1–5 s), so the same street segment is one step in one dataset and twenty in another; without this a source model reads the target's steps on the wrong wavelengths. A factor of exactly 1 in domain and under rigid motions, so no other experiment changes. | `none` |
| early stopping | on | every training (in domain, fine-tuned, from scratch) holds out `stop_val_frac` (10 %, at least 8, at most 1000 trajectories) **of its own budget** and keeps its best epoch on it. `--no-early-stopping` turns it off. | off |
| `min_steps` | 200 | at least this many optimisation steps per training: with 50 trajectories, 5 epochs would be 5 steps. Early stopping guards against over-fitting. | 0 |
| `ft_shrink`, `ft_noise` | 1.0, 0.0 (off) | shrink-and-perturb the source weights before fine-tuning (Ash & Adams, NeurIPS 2020): θ ← shrink·θ + noise·N(0,1). Try 0.5 and 0.01 if fine-tuned models still end below models trained from scratch on the same data (warm-started networks often generalise worse). Learned wavelengths are left alone. | — |
| `calib_n` | 50 | the calibrated travel-time regime (0 = off) | — |
| `eta_max_min` | 180 | travel-time trips longer than this are dropped on every dataset. T-Drive's 200-point windows at ~3 min sampling can last hours and include stops; 60 makes the datasets more comparable. | 180 (fixed) |

Travel time also gets `rank_corr` (Spearman correlation of predicted and true
times) everywhere. It says whether a model puts the target's trips in the right
order whatever the scale of its predictions. Zero-shot travel time is read on
the source's duration scale, so its MAE mostly measures how different the
cities' trip durations are. Read `rank_corr` and the calibrated point to see
what transferred.

**Search** (`--search`). A source model has to read the target with the
same tokenizer, so GEO gets one configuration per task and model, shared by
all datasets (per-dataset settings from `robust --search` cannot be used
here). Each candidate in `[search_space]` is trained on every dataset's
training split minus a validation part (`val_frac`) and scored on that part.
Scores are divided by the base configuration's score on the same dataset
(inverted for lower-is-better metrics), and the best mean ratio wins, so no
dataset dominates because of its scale. Test sets are never used; GPE is not
searched. `search_epochs` and `search_seeds` keep trials cheap. Files in
`<out>_search/`: `trials.jsonl` (an interrupted search resumes from it),
`search_results.csv` (one column per dataset), and
`best_<task>_<model>.toml`, which runs the winner directly. The results file
records each task's GEO layout, the settings that differ from the base, and
the search summary.

**Selecting for transfer (`select_on`).** By default the search keeps the
configuration with the best *in-domain* validation score. That optimum is
usually location-heavy (e.g. `geo_loc_dims` 116 of 128 and
`geo_loc_lam_max_m` in the thousands of km, i.e. most of the token spent on
absolute position), which is exactly what a model cannot reuse in another
city. `--select-on zero_shot` scores every candidate instead by its zero-shot
transfer: the model trained on each dataset's training part is applied, frame
re-fitted, to every other dataset's validation part. Ratios to the base
configuration are averaged over the ordered pairs. This costs no extra
training. For travel time the calibrated zero-shot score is used (raw zero-shot
MAE mostly measures how different the cities' trip durations are), and the
targets' labels are read; similarity needs none. `both` averages the two kinds of ratio. `search_results.csv`
reports both ratios and every pair for every trial, so one search shows the
trade-off. A search space worth trying for transfer:

```toml
[search_space]
geo_loc_dims = [32, 64, 96, 116]
geo_loc_lam_max_m = [2000, 20000, 200000, 8100000]
geo_harmonics = [[1, 4]]
```

```bash
python -m geomob.cli transfer_suite --config geomob.toml --search --search-epochs 3 \
    --seeds 0 1 2 --out results/transfer.json
```

Cost per task, model and seed:
- one training per dataset and method (also the in-domain reference);
- one per ordered pair x budget (fine-tuning);
- with `--scratch`, one per dataset x budget below 100 %.

With 3 datasets and 4 budgets that is 6 + 24 = 30 trainings per method (39
with `--scratch`). The small budgets are cheap even with `min_steps`.

Figures:
- **`fig_transfer_suite_<task>`**: the layout of `fig_robust_<task>`. One row
  per target, one panel per source (e.g. "porto → tdrive"). Left of the
  vertical rule: the model trained on the target itself (in domain), like
  "in place" in the robustness figure. Right of it: the source model on the
  target, zero-shot, calibrated (travel time), then fine-tuned on growing
  budgets. GPE orange, dotted, hollow; GEO blue, solid, filled; bands ±1 std
  over seeds.
- **`fig_transfer_suite_eta_rank`**: the same for travel time in rank
  correlation.
- **`fig_transfer_suite_all_<task>`** (only with `--scratch`): the detailed
  grid with the from-scratch baseline, for the appendix.
- **`fig_transfer_suite_matrix`**: zero-shot retention, the % of the in-domain
  score kept, for every source x target, for GPE, for GEO and as GEO minus GPE.
- **`fig_transfer_suite_summary`**: per pair and task, in domain (dot) vs
  zero-shot (ring) with the % change.
- A LaTeX table in `tables.tex`.

`gpe_suite`'s global part is still there: GPE's own Table 4 (right), a
similarity-only MRR matrix with spatial GEO. `transfer_suite` is the full
comparison.

### Multi-source transfer (`--multi-source`)

With three or more datasets, `--multi-source` (`multi_source = true` in
`[transfer_suite]`) adds, for every target, one model trained on **all the
other datasets at once** and transferred to the one left out ("all others →
porto"): zero-shot, calibrated (travel time) and fine-tuned on the same
budgets as the single-source pairs. Each source keeps its own tokenizer: GEO
reads every trajectory in the frame of its own dataset (with its step scale
relative to the first source), GPE reads raw coordinates as always; the
training batches mix the datasets. This is the protocol that asks whether a
model can learn what is common to cities rather than one city, and it is
where an encoding without a frame has the least to hold on to. Cost: one
training per target and method, plus the fine-tuning budgets.

In the figures, the multi-source pair is one more panel per target ("all
others → target"), one more column in the appendix grid and one more row
("all others") in the retention matrix.

**Baselines on the figures.** For travel time, the dotted grey line in each
target's panels is a least-squares line on path length and departure time
fitted on the whole target. A transferred model below that line has learned
something about the route that the length does not tell; above it, the
length is all it uses. The retention matrix and the summary use the
calibrated zero-shot score for travel time (raw zero-shot minutes mostly
measure how different the cities' trip durations are).

## Travel time: what the models see (changed in 0.10.0)

Three changes make travel-time estimation a test of the representation
rather than of the protocol. They apply to `downstream`, `robust`,
`relocate`, `transfer_suite`, `frames` and `curves` alike.

- **The path length is an input** (`eta_length_feature = true`). Every
  sequence model here masks and *averages* its token embeddings (the
  Transformer has no positional encoding), so the number of tokens, and with
  it the length of a path resampled every 30 m, is invisible to it. The
  length is the first thing anyone predicting a travel time looks at, so
  every encoder (GPE and GEO alike) now gets one extra column,
  log(1 + km), constant along the trip. `--no-eta-length-feature` restores
  the old behaviour.
- **Trips are cut at stops** (`eta_split_stops_min = 5`,
  `eta_stop_radius_m = 100`). A recording window of a taxi contains waiting
  at ranks and at lights; the time spent standing is unpredictable from the
  path and dominated the error on T-Drive. A stay (Li et al. 2008: the
  object stays within 100 m for at least 5 minutes) now ends a trip and the
  next trip starts when it moves on; the long-trip cap (`eta_max_min`)
  applies after the cut. `0` turns it off.
- **Baselines.** Every travel-time result carries a constant (the training
  mean) and a least-squares line on log path length, path length and
  departure hour and weekday (sine/cosine), fitted on exactly the training
  trips the models get (on each budget in `curves`). They are printed, drawn
  on the figures and written to `tables.tex`.

Numbers are therefore not comparable with travel-time results of geomob ≤
0.9.9.

## Frame against encoding (`frames`)

```bash
python -m geomob.cli frames --config geomob.toml --out results/frames.json
python -m geomob.figures results/frames.json -o figures
```

The robustness suites show that GPE in GEO's frame is as invariant as GEO,
as it must be: any encoder that only sees canonical coordinates is
invariant. So the frame and the encoding have to be compared deliberately.
`frames` crosses three encodings of position with two coordinate systems,
spatial channels only (travel time: plus the path length):

| | raw lon/lat | GEO's frame (re-fitted without labels) |
|---|---|---|
| GPE | GPE as published | GPE in GEO's canonical frame |
| XY | coordinates, min-max over the training city (GPE's XY) | canonical coordinates |
| GEO | GEO's lattice on raw lon/lat (`geo_coords = "lonlat"`), headings from east | GEO as usual |

(`--encodings ... geo_loc` adds GEO's location lattice alone.) Every row is
trained once per dataset and task, and scored under five conditions:

- **in domain**;
- **city moved**: the whole test city translated / rotated (worst over the
  sweep), framed rows re-fit their frame on the moved city;
- **trips moved**: every test trip moved on its own (worst over the sweep),
  where no frame can follow;
- **zero-shot**: the model applied to every other dataset (framed rows re-fit
  on it; travel time calibrated on `calib_n` labelled trips), mean over
  sources;
- **few-shot**: trained from scratch on `budgets` trajectories (default 50
  and 200).

Frames use the median origin here (`frame_origin = "median"`), so that a frame
moves with a moved city.

Figures:
- **`fig_frames_<task>`**: rows = test dataset, columns = condition; in each
  panel the encodings side by side, each on raw lon/lat (hollow, left) and in
  GEO's frame (filled, right). The vertical gap between an encoding's two
  markers is the effect of the frame; the gaps between filled markers are
  the effect of the encoding.
- **`fig_frames_summary`**: the GEO-vs-GPE gap split into its parts, per task
  and condition, averaged over datasets: frame effect for each encoding (raw
  → GEO frame), encoding effect in each coordinate system (GPE → GEO), and
  GEO against GPE as published. `k/n` = datasets where the change is
  positive.
- A table per task in `tables.tex`.

How to read it: if GEO's advantage under moved cities and transfer is all in
the frame rows, the contribution is the canonical frame (and should be
claimed as such: it gives GPE the same robustness). If the encoding rows are
positive too, especially under **trips moved** (no frame) and
**zero-shot**, the lattice and the displacement channel add something
beyond the frame. Either outcome is reportable; the experiment makes the
claim precise.

## Learning curves (`curves`)

```bash
python -m geomob.cli curves --config geomob.toml --out results/curves.json
python -m geomob.figures results/curves.json -o figures
```

Every downstream task (similarity, trajectory-user linking, travel time,
mode detection, anomaly detection) trained from scratch on growing numbers of
training trajectories (`budgets`, default 50, 100, 200, 500, 1000, 5000, plus
the whole training split with `include_all = true` / `--all`), five seeds,
the same test set throughout. Splits, models and metrics are those of
`downstream`; small budgets get the transfer protocol: each run keeps its
best epoch on a validation part of its own budget (10 %, 8 to 1000
trajectories; not for anomaly detection, which has no labels to validate on)
and takes at least `min_steps` (200) optimisation steps. The baselines are
refitted on each budget (travel time: the line on path length and departure;
mode detection: hand-crafted kinematics + logistic regression), so every
curve has its reference.

Figures:
- **`fig_curves_<task>`**: one panel per dataset, the metric against the
  number of training trajectories (log scale), one line per encoder (band ±1
  std over seeds), baselines in grey.
- **`fig_curves_summary`**: GEO against GPE at every budget, every task and
  dataset, as a signed relative change (+ = GEO better); `*` and bold mark
  gaps larger than one standard deviation over seeds.
- Tables in `tables.tex`: every number, and how much training data GPE needs
  to reach GEO's score at each budget (a multiple of that budget, by
  log-linear interpolation of GPE's curve).

## Channel ablation: which channel matters for which task (`--ablations`)

`downstream`, `robust` and `transfer_suite` all take
`--ablations none|drop|only|both` (default `none`):

- `drop`: GEO with one channel left out ("GEO (full) − location", ...)
- `only`: GEO with one channel alone ("GEO (full): location only", ...)
- `both`: all of the above

The channels are location, step length (radial), heading (angular), speed,
step duration and time. Step duration is the second half of the speed
channel (SpeedGEO encodes each step's speed and its duration, i.e. the
sampling interval); it is ablated on its own because the sampling interval
is mostly a property of the recording device, so a model can use it to
recognise devices rather than behaviour (GeoLife users log every 1 to 5 s,
T-Drive taxis every few minutes). If "− step duration" costs
trajectory-user linking much more than it costs mode detection, that is what
is happening. Since 0.10.0 "− speed" removes speed proper only (before, it
removed both halves at once). `speed_step_duration = false` in `[encoders]` removes it from
GEO altogether. Only the channels the task's GEO has are ablated: travel-time
estimation has no speed (and time is the departure time only); similarity
has no time and no speed (unless `robust`/`transfer_suite` are given
`--similarity-extras`).

An ablated GEO computes the full token as usual (same frame, same
wavelengths, same speed and displacement computation) and then drops the
columns of the removed channel, so every remaining channel is exactly what
the full model sees. With learned wavelengths the columns are dropped inside
the model, after the front end. Each variant is a separate training run.

```bash
# in domain, every task
python -m geomob.cli downstream --config geomob.toml --dataset porto \
    --tasks similarity tul eta mode anomaly --encoders gpe geo_ts --ablations drop

# robustness: use --scope trip (see below)
python -m geomob.cli robust --config geomob.toml --scope trip --ablations drop

# transfer: in domain and zero-shot (no fine-tuning, no from-scratch)
python -m geomob.cli transfer_suite --config geomob.toml --ablations drop
```

Two things to know when reading the results:

- **`robust` in city scope repeats the in-place result.** There GEO's frame
  is re-fitted on the moved city, so every GEO variant is invariant by
  construction and its numbers along each transformation equal its in-place
  numbers. The informative robustness ablation is `--scope trip` (each trip
  moved on its own): it shows which channels carry the sensitivity to
  absolute position and orientation (on the fixtures, removing location makes
  GEO insensitive to translation, as it should).
- **In `transfer_suite`, compare the in-domain and zero-shot columns.** A
  channel that helps in domain but hurts zero-shot is learning the source
  city rather than something that transfers.

The ablation runs on `geo_ts` (GEO with time and speed, where the task
allows them) in `downstream`, and on "GEO (full)" in the other two, with the
searched settings when `--search` is on. The console summary prints the %
change from the full GEO per variant (negative = worse, whatever the metric's
direction).

Figures (written by `python -m geomob.figures <results>.json`):

- **`fig_ablation_indomain`**: one heatmap per task, rows = variants,
  columns = datasets (and backbones), cell = % change from the full GEO,
  ±1 std over seeds (paired per seed when there are several). Pass several
  `downstream` result files together to get one column per dataset.
- **`fig_ablation_robust`**: per task, in place vs the worst value over every
  move.
- **`fig_ablation_transfer`**: per task, in domain per dataset vs zero-shot
  per source→target pair.
- A "Channel ablation" table per figure in `tables.tex`.

The main figures (`fig_robust_*`, `fig_transfer_suite_*`, `fig_downstream_*`)
keep showing GPE against the full GEO only.

## Results per dataset, and critical-difference diagrams

`run_all` now runs the downstream tasks on **every available dataset**, not
only GeoLife, writing `downstream_<dataset>.json` for each (trajectory-user
linking uses the taxi / vessel / person id; mode detection runs only where
labels exist and is reported as skipped elsewhere). To run one by hand:
`python -m geomob.cli downstream --dataset porto --out results/downstream_porto.json`.

Point the figure builder at the results folder and, besides the per-file
figures, it builds from the whole batch:

| Output | What it shows |
|---|---|
| `fig_by_dataset_<task>` | one panel per dataset: every encoder x sequence model on that task |
| `fig_similarity_by_dataset` | MR / MRR / MP / KP@10 for each dataset separately |
| `fig_cd_similarity`, `fig_cd_downstream`, `fig_cd_downstream_<task>` | critical-difference diagrams |
| `results_by_dataset.csv` | every headline number: dataset, task, model, metric, method, value |
| `cd_stats.json` | average ranks, wins, test, p-value, CD and the list of blocks behind each diagram |
| `tables.tex` | adds one table per task (datasets across) and the table of average ranks |

**Reading a CD diagram.** Methods are ranked inside each *block* (one dataset
x task x sequence model x metric; rank 1 = best, ties share a rank) and placed
at their average rank, best on the left. Two methods joined by a thick bar are
*not* significantly different (Nemenyi, alpha = 0.05); the bar labelled CD
shows the rank gap needed. The title gives the number of blocks and the
overall test (Friedman for three or more methods, Wilcoxon signed-rank for
two). Blocks that share a dataset or differ only in the sequence model are
not independent, so treat the test as indicative; more datasets is what makes
it stronger. A diagram is skipped when fewer than 3 complete blocks exist.

## Hyperparameter search for GEO

```bash
python -m geomob.cli search --config geomob.toml --out-dir results5/search
python -m geomob.cli run_all --config results5/search/best.toml --out-dir results5
# or simply:  bash run_search.sh
```

In `geomob.toml`, list the values to try for any `[encoders]` or `[model]` key:

```toml
[search]
objective = "similarity"   # or "tul", "eta", "mode" (GeoLife downstream tasks)
metric = "KP@10"           # what "best" means; see `search --help` for the list
method = "grid"            # "random" runs n_trials of the combinations
epochs = 3                 # per trial

[search_space]
geo_loc_lam_min_m  = [10.0, 25.0, 50.0]
geo_loc_lam_max_m  = [50000.0, 200000.0]
geo_disp_lam_min_m = [2.0, 5.0, 10.0]
geo_harmonics      = [[1], [1, 4], [1, 2, 4]]
```

* Every trial trains GEO with one combination and scores it on a **validation
  split**. The test data reported by `gpe_suite` / `downstream` is never used,
  so the final numbers are not tuned on their own test set. For similarity,
  each corpus is cut as `[train | n_val | n_test]` with the final `n_test`
  held out (keep `[search] n_test` equal to `[gpe_suite] n_test`); for the
  downstream objectives the task's own split is applied twice.
* The current settings ("base") and GPE are always run as references.
* Impossible combinations (e.g. `lam_min >= lam_max`) are skipped and listed.
* Trials are appended to `trials.jsonl`; relaunching the same search resumes.
* Outputs: `search_results.csv` (all trials, best first, every metric),
  `search_results.json` (plus the run record and a per-value sensitivity
  summary), and `best.toml` = your config with the winning `[encoders]` /
  `[model]`, ready for `run_all --config`.
* **Location vs displacement share.** `geo_loc_dims` says how many of GEO's `h`
  numbers go to location; displacement gets the rest (angular harmonics first,
  the remainder radial), so the total is always exactly `h`. With `h = 128` and
  two harmonics: `64` is the default half/half, `96` gives 96 + 28 radial + 4
  angular, `124` removes the radial part and keeps only the angular one, and
  `128` together with `geo_harmonics = []` is a location-only GEO. Search it
  with `geo_loc_dims = [64, 80, 96, 112, 124]`; each trial's split is printed
  and saved in the `geo_layout` column.
* Leaving `geo_loc_scales` / `geo_disp_scales` at 0 keeps GEO the same size as
  GPE in every trial; the `token_dim` column shows the size if you search them.

## The two comparison runners (start here)

Everything the paper needs is produced by two commands. The rest of this
README documents the individual experiments they build on.

### 1. `gpe_suite` -- every facet of GPE's own evaluation

```bash
export DATA_TDRIVE=... DATA_PORTO=... DATA_ROMA=... DATA_AIS=... DATA_GEOLIFE=...
python -m geomob.cli gpe_suite --out results/gpe_suite.json
python -m geomob.cli figures results/ -o figures/     # figures + tables.tex
```

| GPE table | what is reproduced | `--parts` |
|---|---|---|
| 4 (left), 10-13 | local MR, MRR, MP, KP@10 per dataset and averaged | `local_global` |
| 4 (right), 14-18 | zero-shot MRR, train on each dataset / test on every other | `local_global` |
| 6 (right) | training time = position fitting + model training | `local_global` |
| 6 (left) | local MRR vs embedding size h | `dims` |
| 8, 19, 20 | all of the above with LSTM, Transformer and GNN backbones | `arch` |
| 9 | road-network HR@10 on TP, DITA, LCRS, NetERP | `road` |

Protocol kept identical to GPE Sec. 5.1: the **final 5,000** trajectories of
each corpus are the test set (`--split gpe`, `--n-test 5000`), the odd/even
self-similarity metrics, NCE contrastive training with their positive
recipe, and space-shifting for non-transferable baselines. One training per
(dataset, encoder, backbone) yields a whole row -- local on its own test set,
zero-shot on every other -- so the cross-dataset matrix costs no extra
training. `tables.tex` reproduces Table 4's layout with GPE's own "Improv."
convention (relative for MR, percentage points for the bounded metrics).

GEO works in a local metric frame, so zero-shot results are reported both with
the frame left where training put it and re-anchored on the target city's own
coordinates (no labels, no gradient steps). Table 9 is run the way GPE ran it:
supervised inside an ST2Vec-style model, map-matched vertex sequences, the
Time2Vec temporal module kept for every row so only the spatial vertex
features differ (node2vec, GPE, GEO, or half-and-half concatenations).

**HR@k is tie-aware.** Repeated commutes snap to identical vertex sequences,
and all pairs across disconnected parts of a graph share one capped distance,
so the ground truth is full of exact ties. A plain `argsort` breaks them by
array index -- identically for every model -- and on the fixture that made
five different vertex-feature schemes score the same HR@10 to three decimals.
A retrieval now counts as a hit if it is at least as close as the true k-th
neighbour, and the model's own ties are broken at random with a fixed seed.
With no ties this is exactly the usual HR@k. The share of queries whose
top-k boundary falls in a tie is saved as `gt_tie_fraction` so you can see how
much it matters on your data. GPE's and ST2Vec's papers do not say how they
handle ties, so their HR@10 values may not be exactly reproducible on data
with many repeated routes.

### 2. `downstream` -- the encodings as input to an LSTM or Transformer

```bash
python -m geomob.cli downstream --dataset geolife --path /data/Geolife \
       --backbones lstm transformer --seeds 0 1 2 --out results/downstream.json
```

| task | metrics | baselines in the same table |
|---|---|---|
| trajectory-user linking | acc@1, acc@5, macro P / R / F1 | majority, random |
| travel-time estimation | MAE, RMSE, MAPE (minutes) | constant; least squares on length + departure time |
| mode detection | accuracy, macro P / R / F1, per-class F1 | majority; hand-crafted kinematics + logistic regression |
| anomaly detection | per-type AUROC with SE, registered prediction checks | five one-line statistical detectors |

The encoder set is a 2 x 2 factorial, which is what makes it interpretable:

|  | spatial only | + time + speed channels |
|---|---|---|
| **GPE** | `gpe` | `gpe_ts` |
| **GEO** | `geo` | `geo_ts` |

GPE has no temporal channel, so comparing it against GEO-with-time would
confound the spatial encoding with extra information. `gpe_ts` gives GPE the
*same* time and speed channels: `gpe -> geo` and `gpe_ts -> geo_ts` isolate the
spatial encoding, `gpe -> gpe_ts` measures what the extra channels are worth.
Spatial dimensions are matched at 128. Backbone, head, optimiser, epochs,
clipping and token standardisation are identical across rows.

**Leakage guards** -- each of these would otherwise inflate a result:

* *ETA.* GeoLife samples at a near-fixed interval, so the number of points
  encodes the duration. Paths are resampled at a fixed arc-length step (30 m;
  wider for very long paths so point count stays a function of length only).
  The time channel carries only the departure time, and the speed channel is
  removed -- both would hand the model the answer.
* *TUL.* Split per user in time (earliest trips train, latest test), so every
  user has training data and near-duplicate commutes cannot straddle the split.
* *Mode.* User-disjoint split by default; `--mode-split trip` for the looser
  protocol common in the literature. Report which you used.
* *Anomaly.* A sequence **autoencoder** (LSTM or Transformer encoder, 16-d
  bottleneck, matching decoder) is trained on clean trajectories only; it never
  sees an anomaly or a label, since supervised training on injected anomalies
  would learn the injection procedure. Scores: reconstruction error, and k-NN
  distance of the latent code to clean codes. A third, **no-model** score (k-NN
  on pooled tokens) shows what the LSTM/Transformer adds over the raw encoding.
  The split here is per-user temporal, not user-disjoint -- see below.

**Why the anomaly split is not user-disjoint.** Anomaly detection asks whether
a trip deviates from established behaviour, so normal test trips must come
from the same population as training. Under a user-disjoint split every normal
test trip belongs to an unseen person with unseen homes and workplaces -- it is
already an "unseen area" -- and location-aware encoders are penalised for
knowing where things are. Measured on the GeoLife fixture, that split put every
encoder at chance (AUROC ~0.48); the per-user temporal split restored
0.65-0.80.

**Sample size for the anomaly verdicts.** Each registered prediction is
decided only if its AUROC is more than two standard errors from the threshold.
With ~7 anomalies per type the SE is ~0.11 and most verdicts come out
*inconclusive*; with the default 20,000 GeoLife trajectories the test split
yields ~160 per type and SE ~0.03.

## Install

```bash
pip install -r requirements.txt
```

That is numpy, pandas, scipy and matplotlib (all four needed for the
numpy-only experiments and the figures) plus torch, which only the trained-model
experiments use. If you want to start without torch, `pip install numpy pandas
scipy matplotlib` is enough for `audit`, `tokens`, `probe`, `anomaly`,
`inspect` and `figures`.

Run everything from the directory containing `geomob/`; there is nothing to
build or install beyond the dependencies.

## Quick start

Nothing below needs a dataset — every command defaults to the built-in
synthetic corpus, so you can run the whole suite before touching real data.
Timings are wall-clock on 4 CPU cores.

```bash
# --- tier 1: no torch, seconds, fully deterministic -----------------------
python -m geomob.cli audit    --out results/audit.json    #  ~16 s
python -m geomob.cli tokens   --out results/tokens.json   #  ~57 s
python -m geomob.cli probe    --out results/probe.json    #   ~4 s
python -m geomob.cli anomaly  --out results/anomaly.json  #  ~30 s (3 severities)

# --- tier 2: needs torch, minutes ----------------------------------------
python -m geomob.cli lambda    --out results/lambda.json  #  ~50 s (3 lambdas x 3 epochs)
python -m geomob.cli exp_a     --out results/expa.json
python -m geomob.cli benchmark --out results/bench.json --dataset synthetic_hard
python -m geomob.cli transfer  --out results/transfer.json --src synthetic --dst-lat 0

# --- turn every results file into manuscript figures ---------------------
python -m geomob.cli figures results/ -o figures/        #  ~15 s
```

`figures` matches files to builders **by content, not filename**, so it picks
up whatever is in `results/` and skips what it does not recognise. It writes
PDF + PNG and a `figures.tex` snippet with a caption and label per figure.

Every command takes `--out`, `--seed` and `--dataset`. Start with tier 1: those
four are deterministic, need no GPU, and carry the claims that do not depend on
a model converging.

### Running on real data

Point `--dataset` at a corpus and give it a path (or set the environment
variable in the next section):

```bash
python -m geomob.cli anomaly   --dataset geolife --path /data/Geolife
python -m geomob.cli lambda    --dataset geolife --path /data/Geolife --measure TP
python -m geomob.cli benchmark --dataset porto   --path /data/porto/train.csv --n-test 5000
python -m geomob.cli anomaly   --dataset csv     --path commute.csv
```

Two flags matter on real data. `--split user` (the default wherever a user
column exists) keeps one person's repeated trips out of both halves; use
`--split trip` only on corpora with too few users to split. And `--n-test 5000`
is required for any table meant to sit alongside GPE's published numbers, since
MR and MRR both depend on the candidate-pool size.

### GeoLife specifics

GeoLife has **182 users**, of which **73** ship a `labels.txt` with
transportation-mode annotations. Two things are worth knowing:

* `.plt` files are found **recursively**, so `--path` can point at any level at
  or above `Data/` — the extracted archive root, `Data/` itself, or even a
  single user directory.
* `max_traj` (default 20000) spreads its budget **evenly across users** rather
  than taking the first N trajectories. Taking a prefix would stop partway
  through the first handful of users, and since the labelled users are mostly
  numbered well above those, you would get a corpus with ~11 users and zero
  mode labels — which also silently ruins `--split user`. When the cap binds,
  the loader says so and reports how many trajectories per user it kept.

```bash
python -m geomob.cli probe --dataset geolife --path /data/Geolife
# GeoLife: 20000 trajectories, 182/182 users, 4127 mode-labelled  {...}
#   (max_traj=20000 reached; sampled up to 109 trajectories per user ...)
```

Pass `max_traj=None` for the whole corpus, or `labelled_only=True` to restrict
to the 73 labelled users for the travel-mode experiment.

GeoLife also contains trips far from Beijing (other cities, long journeys),
which pull the data's centre and bounding box away from the city. An optional
box filter (off by default, any dataset) keeps only trajectories that stay
inside `[lon_min, lat_min, lon_max, lat_max]`, either in the config file

```toml
[filters]
geolife = [115.9, 39.6, 116.9, 40.3]
```

or on the command line of any command, where it beats the file:

```bash
python -m geomob.cli run_all --config geomob.toml --bbox geolife 115.9,39.6,116.9,40.3
python -m geomob.cli run_all --config geomob.toml --bbox geolife off   # ignore [filters]
```

The loader prints how many were kept, and the box is written into the results'
`_run` record and the `.config.toml` beside them.

### If a run is too slow or too small

The trained experiments scale with `--n-train`, `--n-test` and `--epochs`; the
λ sweep additionally scales quadratically in `--n-test`, because the ground
truth is an all-pairs distance matrix, so keep it in the low hundreds. The
anomaly experiment refuses to run on fewer than 50 test trajectories rather
than reporting noise, and the exp_a runner marks any model that never beat a
constant predictor as `warning_failed_to_fit` and greys it out in the figure.

## Real data

Set an environment variable per corpus, or pass `--path`:

```bash
export DATA_PORTO=/data/porto/train.csv        # Kaggle taxi trajectory, POLYLINE column
export DATA_TDRIVE=/data/tdrive/release/taxi_log_2008_by_id
export DATA_GEOLIFE=/data/Geolife            # any level at or above 'Data'

export DATA_ROMA=/data/roma/taxi_february.txt  # CRAWDAD roma/taxi
export DATA_SF=/data/cabspottingdata          # CRAWDAD epfl/mobility (new_*.txt)
export DATA_AIS=/data/ais/AIS_2024_01_01.csv   # marinecadastre.gov
```

San Francisco (`sf`) reads the Cabspotting directory: one `new_<cab>.txt` per
cab, lines `latitude longitude occupied unix_time`, newest first. Times
become San Francisco wall-clock time; a trajectory also ends when a passenger
gets in or out (`split_on_occupancy`), so occupied stretches are passenger
trips, and the cab id is the user id. Fixes come about every minute, between
Porto's 15 s and T-Drive's few minutes. A few fixes lie far outside the city;
`[filters] sf = [-122.55, 37.6, -122.35, 37.82]` keeps San Francisco and the
northern Peninsula.

All seven corpora plus your own CSV go through one interface, and three things
are now handled uniformly across them:

* **user ids** on every loader (GeoLife directory, T-drive file, Porto
  `TAXI_ID`, Roma taxi id, AIS MMSI), so `--split user` works everywhere;
* **GeoLife travel-mode labels** from each user's `labels.txt`, canonicalised
  to walk / bike / bus / car / rail / other and attached to the window they
  cover — pass `labelled_only=True` for the mode experiment;
* **local wall-clock time.** Every loader returns hours since the epoch on the
  corpus's *own* clock, never converted to UTC. Calling `datetime.timestamp()`
  on a naive timestamp silently applies the host machine's timezone, which
  would put T-drive's 08:00 Beijing rush hour at 00:00 on a UTC host and make
  hour-of-day features machine-dependent. AIS stays UTC because it spans many
  longitudes, and that is stated rather than hidden.

Roma's WKT lists **latitude first** (`POINT(lat lon)`), so the loader defaults
to `latlon_order=True` and prints the resulting bounding box — Rome is near
lon 12.5, lat 41.9, so a swapped file is obvious at a glance.

For your own CSV use `--dataset csv --path yourfile.csv`; see the section
above.

Preprocessing mirrors GPE's Section 5.1 (gap splitting at 30 min / 1 min / 1 h,
cut at 200 points with 100 overlap, discard below length 20), so numbers land
in the same table as their Tables 10–18. **To be directly comparable to their
MR/MRR/MP/KP figures, use `--n-test 5000`** — mean rank depends on the size of
the candidate pool, and their protocol uses 5,000 held-out trajectories.

## Using your own commute CSV

Built and tested against exactly this header:

```
uid, DAY, HH24, lat, lng, SPEED, HEADING, QUALITY,
ID_PANELSESSION, DELTAPOS, datetime, tid, trip_id, trip_id_segment, user
```

Nothing is hard-coded to it — `infer_schema` guesses, and `CsvSchema` overrides
— but with that header everything works with no configuration:

```bash
# 1. look before you leap: stats + hyperparameters fitted to YOUR data
python -m geomob.cli inspect --path commute.csv

# 2. the experiments, with a user-disjoint split by default
python -m geomob.cli benchmark --dataset csv --path commute.csv --epochs 5
python -m geomob.cli tul       --path commute.csv --split day
python -m geomob.cli transfer  --src csv --src-path commute.csv --dst-lat 0
```

To try the pipeline before touching real data:

```python
from geomob.csvdata import write_example_csv
write_example_csv("fake_commute.csv")     # same header, 12 fake commuters
```

### What `inspect` gives you

Median step, sampling interval, trip lengths, spatial extent, hour-of-day
histogram — and from those, **concrete values for every scale parameter**:
`DisplacementGEO.lam_min/lam_max`, `TorusLattice.lams`,
`PatchworkLattice.tile_m`, `load_csv.gap_min`, and a `GPE.eps_over_2pi` whose
finest wavelength matches your median step. These are physical lengths, so
copying them from a paper about Beijing taxis is a mistake; fit them to your
corpus. On the example corpus (15 s fixes, 57 m median step, 7 × 6 km) it
recommends `lam_min = 14 m`, a torus ladder from 60 m to 14 km, and
`eps/2π = 1.4e-6`.

It also runs the **heading check**. `HEADING` is a free ground truth for the
equivariant angular channel: ψ = 90° − HEADING if it is course over ground in
compass degrees. The check reports the residual binned by step length, because
positional noise randomises the direction of short steps — a large error at
small steps is the noise floor, a large error at *long* steps means the lon/lat
order, the sign convention, or the column's meaning is wrong. Catch that before
it surfaces as a mysterious result in the rotation experiments.

### Three things about commute data that change the protocol

**Split on users, not trips.** A person's Tuesday and Wednesday commutes are
near-duplicates. A random trip-level split puts them on both sides and the
score measures memorisation. `--split user` is the default whenever a user
column is present; `--split trip` is the weaker fallback. For TUL, where every
user must appear in training, `--split day` (train on early weeks, test on
late) plays the same role.

**Windows from one trip stay together.** `load_csv` cuts at 200 points with
100 overlap, following GPE, so overlapping windows of the same trip are
near-duplicates too. The splitters keep them on one side.

**Time finally matters.** DAY and HH24 are exactly the C24 × C7 coordinates the
cyclic-time GENEO is defined on, so this is the first corpus in this repo where
that channel is testable. But heed the leak warning: in the odd/even similarity
protocol both halves carry identical timestamps, so use `geo_spatial` there and
test the time channel on TUL or next-location prediction instead.

### Trajectory-user linking

Commute corpora rarely carry purpose or mode labels, but the user column gives
a well-posed downstream task that self-similarity ranking cannot substitute
for. `geomob.cli tul` runs it across tokenizers and reports accuracy against
the majority-class baseline. Read it as a Hypothesis-4 check that person-level
information survives tokenization — not as evidence for equivariance, since
TUL is *helped* by an absolute code that pins down a home address.

### One early signal worth chasing

On the toy commute corpus with a user-disjoint split (2 epochs, tiny — treat as
a hypothesis, not a result), the ordering **reverses** relative to the in-domain
synthetic benchmark:

| tokenizer | MR | MRR | KP@10 |
|---|---|---|---|
| GPE (h=128) | 10.58 | 0.230 | 0.560 |
| GEO(i)+disp (d=38) | **5.55** | **0.348** | **0.743** |

If this holds on your real data it is the strongest argument in the paper: when
the test users' homes were never seen in training, a fine-grained absolute
position code generalises worse, and the relative channel carries the load.
That is the same mechanism as the cross-city story, at the scale of people
rather than cities. Run it properly before believing it.

## GPE's Section 5.5, run for this tokenizer

```bash
python -m geomob.cli architectures --dataset csv --path commute.csv --transfer-lat 0
python -m geomob.cli roadnetwork   --dataset csv --path commute.csv
python -m geomob.cli roadnetwork   --graph-path city.graphml   # real OSM graph
```

### Architectures (their Tables 8, 19, 20)

Swap the backbone while holding the tokenizer set fixed: LSTM, Transformer,
and a GNN running two GAT layers over each trajectory's path graph. `PathGATConv`
implements that directly — on a path the neighbourhood of vertex *i* is
{*i*−1, *i*, *i*+1}, so the layer is attention over three shifted copies of the
sequence. No torch-geometric dependency, and the batched padded layout is
identical to the other backbones, so the comparison stays like-for-like.

The claim under test is that the tokenizer's contribution is a property of the
**representation**, not an interaction with one sequence model — which is what
makes it a tokenizer rather than an architectural trick. The runner therefore
reports Spearman rank agreement between backbones, so that judgement isn't left
to the eye. On the toy run: lstm↔transformer ρ = 0.60, transformer↔gnn ρ = 0.80,
**lstm↔gnn ρ = 0.00**. At 2 epochs on 800 trips that's noise, but it is exactly
the number that has to come out high before the word "tokenizer" is earned.

`--transfer-lat` adds a second panel: the same test corpus relocated to another
latitude. On the toy run the local panel is flat (every tokenizer 0.43–0.58,
Grid and XY among the best) while the transfer panel separates: GEO 0.25/0.27/0.27
across the three backbones against Grid 0.10/0.20/0.03 and XY 0.14/0.23/0.02.
**The local panel does not discriminate and the transfer panel does** — which is
the same lesson as everywhere else in this repo.

### Road network (their Table 9)

GPE integrate with ST2Vec and ask whether replacing or augmenting node2vec
vertex features with a position embedding helps. `geomob/graph.py` supplies the
four things that needs: a network, a map from GPS to it, vertex features, and
network-aware ground truths.

**On the network.** Pass `--graph-path` for a real OSM graph if you have one
(needs `osmnx`). Otherwise the network is *induced from the trajectories*:
vertices are occupied grid cells, edges join cells consecutive in some trip. For
a commute corpus that is a fair proxy — the road network as actually travelled —
but two things must be said in any write-up: it shares its support with the data
the models see, so it cannot support a claim of independence from the corpus, and
it has no one-way or turn restrictions.

**On the distances.** TP, DITA, LCRS and NetERP are implemented faithfully in
form but over the induced vertex sequence rather than matched road segments, so
they are network-aware analogues, not reimplementations. node2vec is a compact
reimplementation (biased walks plus skip-gram with negative sampling) so the
pipeline runs without gensim.

Concatenated rows split the dimension in half between the two sources, following
GPE, so the comparison is not simply a capacity increase.

**The toy run does not reproduce their headline finding, and that is worth
knowing before you run it on real data.** Position embeddings beat node2vec, as
they report (GPE 0.77 vs node2vec 0.51 on TP). But concatenation *hurt* here —
GPE+node2vec 0.69 against GPE alone 0.77 — where GPE report complementarity.
The likely reason is the induced graph: its topology is derived from the same
trips, so node2vec carries little information the position code does not already
have. A real OSM graph is the test that would settle it. Note also that DITA
inverts the ordering entirely (node2vec best at 0.44, GPE worst at 0.40), which
is a reminder that these four ground truths are genuinely different measures and
should be reported as four columns, never averaged.

## Anomaly detection with a channel-aligned taxonomy

```bash
python -m geomob.cli anomaly --dataset geolife --path /data/Geolife
python -m geomob.cli anomaly --dataset csv --path commute.csv --severities 1.0 0.5 0.25
```

Seven anomaly types, each tied to a channel, with the prediction of *which
channel should catch it* written into `anomaly.EXPECTED` before anything runs.
Detection is unsupervised (k-NN distance in pooled-token space, fit on clean
trajectories only) and identical across representations, so the comparison is
about the representation alone.

| anomaly | preserves exactly | predicted to be missed by |
|---|---|---|
| `detour` | endpoints | — |
| `kinematic` | the entire path | everything without a speed channel |
| `wrong_time` | all geometry | any spatial-only tokenizer |
| `off_grid` (45°) | all rotation invariants | a rotation-**invariant** model |
| `off_grid_control` (90°) | all invariants *and* grid alignment | an orientation-aware model |
| `teleport` | — | — |
| `unseen_area` | shape, duration, every relative quantity | a purely relative model |

Two guards against the usual objection to synthetic anomalies: one-line
statistical detectors (path length, mean speed, duration, bbox area, start
hour) appear in the same table below a rule, and every verdict carries a
Hanley–McNeil standard error, with calls inside two SE marked *inconclusive*
rather than decided.

**Three findings changed the code rather than being written around.**

*A re-timed trajectory was invisible to the whole construction.* φ(Δx) encodes
displacement magnitude and φ_time encodes absolute time-of-day; neither sees
Δt. A one-line mean-speed detector scored 1.000 where the tokenizer scored
0.54. `SpeedGEO` — log-speed and log-Δt on a geometric ladder, invariant under
all of SE(2), so it costs the construction nothing in symmetry — closes it to
1.000. This is a genuine gap in the proposal, not a weak anomaly.

*Grid orientation needs the m=4 angular harmonic.* With m=1 the `off_grid`
signal was entirely positional: the 90° control scored **higher** than the 45°
anomaly, at every grid strength up to a perfectly grid-locked corpus. Mean+std
pooling keeps the net heading and discards heading-mod-90, which is what
alignment *is*. Adding m=4 reverses the sign of the gap. The lesson is sharper
than the fix: equivariant tokens are necessary but not sufficient — the
harmonic order must match the symmetry, and the aggregation must preserve it.

*The 90° control is what makes the 45° row interpretable.* Both rotations
displace absolute positions equally, so a position-only detector scores the
same on each; only a genuinely orientation-aware one scores higher on 45°.
Report the **gap**, never either number alone.

## The λ sweep: whose time embedding, and how much does time matter?

```bash
python -m geomob.cli lambda --dataset geolife --path /data/Geolife --measure TP
python -m geomob.cli lambda --dataset csv --path commute.csv --temporal-mode absolute
```

ST2Vec's learning target is $\mathcal{D} = \lambda\mathcal{D}_S + (1-\lambda)\mathcal{D}_T$
with λ fixed at 0.5. Sweeping it turns a number into a curve, and the curve is
the experiment. Training here is **supervised** — ST2Vec's triplet loss (their
Eq. 12) regressing $e^{-\|v_a-v_b\|}$ onto $e^{-\alpha\mathcal{D}}$ — because
that is what HR@10 grades. Self-supervised contrastive training answers a
different question and is not offered.

Four time channels compete: `none` (the GPE position — it encodes (lon, lat)
and nothing else, so it cannot participate at the temporal end at all), `raw`,
`time2vec` (ST2Vec's Eq. 3 = Time2Vec, learnable ω and φ plus a linear term),
and `cyclic` (the C24 × C7 GENEO).

**Two temporal ground truths, and the choice matters more than it looks.**
`--temporal-mode absolute` is ST2Vec's $|t_i - t_j|$, under which two trips a
week apart are maximally dissimilar however alike their schedules — a raw
timestamp is then near-sufficient and a periodic code is structurally
handicapped. `--temporal-mode cyclic` (the default here) uses circular
time-of-day plus day-of-week, which is the notion ST2Vec's own Figure 1
motivates: a rideshare match cares that two people leave at 08:00, not that
they leave in the same calendar week. Report both — each code should win on the
ground truth whose structure it matches, and that *is* the thesis.

On the GeoLife fixture, cyclic ground truth, HR@10:

| λ | none | raw | time2vec | **cyclic** |
|---|---|---|---|---|
| 1.0 (spatial) | 0.597 | 0.591 | 0.178 | 0.410 |
| 0.5 | 0.305 | 0.338 | 0.167 | **0.607** |
| 0.0 (temporal) | 0.191 | 0.214 | 0.197 | **0.567** |

**The shift test is the sharp one.** `--shift-test-h 168` shifts every
timestamp by one week — *a period of C24 × C7*. An exactly periodic code is
unchanged to floating point; a code with a non-periodic linear term drifts. On
the synthetic corpus the cyclic channel showed **0.000** relative embedding
drift at every λ while Time2Vec drifted 0.53 → 1.11 as the target became more
temporal. Shifting by a non-period (5 hours, say) tests nothing, since every
honest time code should react to a real change of hour.

## Figures

Every experiment writes JSON with `--out`; `geomob.figures` turns that JSON
into manuscript-ready figures.

```bash
python -m geomob.cli audit     --out results/audit.json
python -m geomob.cli tokens    --out results/tokens.json
python -m geomob.cli probe     --out results/probe.json
python -m geomob.cli exp_a     --out results/expa.json
python -m geomob.cli benchmark --out results/bench.json
python -m geomob.cli transfer  --out results/transfer.json --src ... --dst ...
python -m geomob.cli tul       --out results/tul.json --path commute.csv

python -m geomob.cli figures results/ -o figures/
```

Each file is matched to a builder **by content, not filename**, so renamed or
merged result files still work, and a partial file (interrupted run, subset of
tokenizers) produces the figures it can rather than failing.

Figure names carry a discriminator taken from the results themselves, so two
runs of the same experiment do not overwrite each other:
`fig_experiment_a_destination` and `fig_experiment_a_eta`,
`fig_roadnetwork_induced` and `fig_roadnetwork_osm`,
`fig_architectures_<dataset>`. If two files would still produce the same name
the driver appends the source stem and says so. Captions are matched by longest
prefix, so a tagged name still finds its caption, and the task-specific ones
state the relevant $\rho$ ($R_\theta$ for destination, $I$ for ETA). Output is PDF for
`\includegraphics` plus PNG for quick viewing, at 400 dpi with Type-42
embedded fonts, and a `figures.tex` snippet with a ready figure environment,
caption and label for each one.

| figure | from | shows |
|---|---|---|
| `fig_equivariance_error` | audit | translation and rotation error per encoder, log scale |
| `fig_latitude` | audit | Gram distortion vs latitude, with and without re-fitting |
| `fig_noise` | audit | code stability vs GPS jitter |
| `fig_experiment_a_*` | expa | task error vs training size; prediction and attribution equivariance |
| `fig_token_identity` | tokens | token preservation, lattice-period vs arbitrary `v` |
| `fig_gauge_defect` | tokens | measured defect vs the O(‖v‖²) prediction |
| `fig_probe` | probe | heat map of probe R² by representation and statistic |
| `fig_<name>` | bench_* | MRR / MP / KP and mean rank per tokenizer |
| `fig_<name>` | transfer_* | zero-shot vs re-fit vs fine-tune |
| `fig_architectures_*` | arch | MRR per tokenizer per backbone, local and transfer |
| `fig_roadnetwork_*` | roadnet | HR@10 per vertex-feature set per ground truth |
| `fig_anomaly` | anomaly | AUROC heat map by type, with the trivial-detector guard |
| `fig_anomaly_orientation` | anomaly | the 45° vs 90° orientation control |
| `fig_lambda` | lambda | HR@k vs λ per time channel, plus period-shift drift |
| `fig_tul` | tul | user-linking accuracy vs the majority baseline |
| `fig_frames_<task>`, `fig_frames_summary` | frames | frame against encoding, per condition; the GEO-vs-GPE gap split into frame and encoding |
| `fig_curves_<task>`, `fig_curves_summary` | curves | learning curves with refitted baselines; GEO vs GPE at every budget |

Style lives in one place, `geomob/figures/style.py`: single- and double-column
widths, the Okabe-Ito palette (distinguishable under the common forms of colour
blindness and in greyscale), and a stable method-to-colour map so "orange is
GPE" holds across every figure in the paper. Nothing relies on colour alone —
series also differ by marker and line style, bar groups by hatch. Change
`--font sans-serif` or `--base-font-size` to match your template.

## What maps to what

| Command | Proposal | Hypotheses | Needs torch |
|---|---|---|---|
| `audit` | new: translation/rotation/latitude/noise audits | 1, 6, 7 | no |
| `tokens` | Experiment C (corrected) | 1, 4 | no |
| `probe` | Experiment F | 4 | no |
| `exp_a` | Experiment A | 1, 2 | yes |
| `benchmark` | Experiment B | 2, 3 | yes |
| `transfer` | Experiment G | 5 | yes |
| `inspect` | — (setup for your CSV) | — | no |
| `tul` | new: trajectory-user linking | 4 | yes |
| `architectures` | GPE Sec. 5.5 (Tables 8/19/20) | 3 | yes |
| `roadnetwork` | GPE Sec. 5.5 (Table 9) | 3, 4 | yes |
| `gpe_suite` | GPE Tables 4, 6, 8, 9 in one run | 2, 3, 5 | yes |
| `downstream` | TUL, ETA, mode, anomaly x LSTM/Transformer | 2, 3, 4 | yes |
| `anomaly` | channel-aligned anomaly detection, no model (k-NN on tokens) | 1, 4 | no |
| `lambda` | new: ST2Vec λ sweep, time-channel head-to-head | 1, 3, 4 | yes |
| `figures` | — (plots any results JSON) | — | no (needs matplotlib) |

Experiment D (relative vs. absolute positional encoding) has its building
block in `models.RelativeGeoAttention` but no driver script yet.

## Positioning against GPE, in one table

`audit` produces this directly. Synthetic corpus centred at 41.15°N:

| | translation | rotation | latitude (Gram distortion, 41°→0°) | finest λ |
|---|---|---|---|---|
| GPE (h=128) | **1e-11**, analytic ρ | 0.87 | 0.041 | 38 m |
| GPE (h=256) | **5e-11**, analytic ρ | 0.94 | 0.033 | 6.9 m |
| Space2Vec | **1e-11**, analytic ρ | 1.14 | 0.126 → **0.0** refit | — |
| Torus lattice (i) | **4e-12**, analytic ρ | 1.06 | 0.135 → **0.0** refit | — |
| DisplacementGEO | invariant | **2e-15** | **0.0** | — |

Three things this settles:

1. **GPE is already an exactly translation-equivariant GEO.** Its "equal
   distance" and "equal similarity" theorems are corollaries of ρ being
   orthogonal. It should be framed as a special case this framework explains,
   not as a competitor.
2. **Rotation is where the displacement channel is new** — but note raw XY
   also scores well on rotation, since rotation is itself orthogonal. The
   claim to make is symmetry *together with* boundedness and multi-scale
   resolution, not symmetry alone.
3. **Latitude is where the separation of channels pays.** Metric codes go to
   exactly zero distortion once their local frame is re-fitted; GPE has
   nothing to re-fit, because its ladder is fixed in angular units worldwide.
   GPE's own corpora sit at 40–42°N (two of them are the same city), so their
   cross-city experiments never vary cos(lat) by more than ~3%.

## Corrections to the proposal, implemented here

**Experiment C's prediction was wrong as written.** Under translation by `v` an
equivariant code moves by ρ(v); it does not stay put. So "regime (i)/(iii)
should score at or very near 100%" is false for arbitrary `v`. Two repairs,
both falsifiable, both implemented:

- `test_1_lattice_period`: restrict `v` to the lattice. Regime (i) scores
  **exactly 1.000**; GPE and naive k-means score 0.003–0.03.
- `test_2_equivariant_codebook`: use a codebook ρ(v) permutes. The prediction
  becomes "the index changes by the predicted permutation".

### The equivariant codebook

`EquivariantTorusCodebook` is a usable discrete tokenizer, not just a
diagnostic: uniform bins on the torus phase, `encode` returning integer tokens
for a transformer over discrete inputs. Translation shifts the phase by a
constant, so it **permutes** the cells rather than scrambling them — ρ descends
from the continuous code to the discrete tokens. A k-means codebook fitted on
the same equivariant code does not have this property: the vectors move
correctly but the cell boundaries are arbitrary, so the induced index map is
not a group action.

Three results, all analytic and all hit exactly:

| ‖v‖ | on lattice | predicted | measured |
|---|---|---|---|
| 31.25 m | no | 0.500 | **0.501** |
| 46.88 m | no | 0.750 | **0.752** |
| 62.5 m | yes | 1.000 | **1.000** |
| 93.75 m | no | 0.500 | **0.499** |
| ≥ 125 m | yes | 1.000 | **1.000** |

The prediction is a *number to hit*, not a bound to stay under. On-lattice
translations (multiples of the cell size) are exact by construction. Off-lattice
ones must match $\prod_a (1-|r_a|)$, where $r_a$ is the rounding residual in
cells — the fraction of points sitting within the residual of a boundary. Both
regimes match to three decimals, which is a far stronger claim than "tokens are
mostly preserved".

`permutation_transfer_test` separates a group action from a coincidence: fit the
index map empirically on half the points, apply it to the other half. The
equivariant codebook scores 1.000 fitted and 1.000 held out, and the
empirically fitted map turns out to **be** the analytic ρ(v) (100% agreement).
k-means on the same code scores 0.55 held out; k-means on GPE, 0.83.

Read held-out agreement, not the generalisation gap: for a coarse codebook and
a small `v` the best empirical map is near the identity, which generalises fine
while agreeing only partially. A near-zero gap there means the map is trivial,
not that the codebook is equivariant. Only the equivariant codebook admits an
analytic permutation at all.

Regime (iii)'s period is the *tile-local* λ_k, so a single global `v` is the
wrong test for it. `test_1c` uses per-tile periods: **0.981 mean, 0.949 min**,
with the shortfall entirely at tile boundaries — the measured cost of an atlas.

**Regime (ii)'s gauge defect really is O(‖v‖²)**: measured tail slope **2.002**.
Getting there required deriving the gauge J from the same interpolant `encode()`
uses for η. Mixing the interpolant with the underlying field leaves an O(‖v‖)
discretisation residual that masquerades as a failure of Eq. (5).

**A single λ in regime (i) aliases every λ**, so the code is not unique and the
draft's own uniqueness requirement fails. `TorusLattice` therefore defaults to a
geometric ladder whose longest period exceeds the domain diameter. Still exactly
equivariant — a direct sum of equivariant blocks is equivariant — and it is
exactly the trick GPE uses, with a fundamental period of one globe.

**u(ψ) is discontinuous as r → 0**, and stay points produce many near-zero
displacements. `DisplacementGEO(gate=True)` multiplies the angular channel by a
smooth invariant g(r) with g(0) = 0: continuity restored, SO(2)-equivariance
still exact, because g(r) is invariant. GPE lists continuity as a core property
and reviewers will check yours.

**The composite symmetry of Sec. 2.6 is overstated.** A square-lattice φ_loc is
equivariant under rotations by multiples of 90° only, so the full token is
equivariant under ℝ² ⋊ C4, not all of SE(2). Only the relative channel carries
full SE(2). GPE's axis-aligned encoding has the same limitation, unacknowledged.

## The result that should shape the paper

On plain **in-domain similarity ranking**, GPE wins. On the hard synthetic
preset, at matched dimension (126 vs 128) and matched backbone:

| tokenizer | MR | MRR | MP | KP@10 |
|---|---|---|---|---|
| GPE (h=128) | **3.48** | **0.551** | **0.352** | **0.718** |
| GEO(i)+disp [d=128] | 4.19 | 0.487 | 0.293 | 0.682 |

Take this seriously rather than tuning around it. A fine-grained absolute
position ladder is very well suited to ranking two halves of the same trip,
and the invariant/equivariant split deliberately throws away some of exactly
that. The case for this tokenizer is **not** in-domain similarity; it is
transfer, latitude robustness, noise stability, and equivariant attribution.
Frame the paper on those axes and report the similarity numbers honestly, or
reviewers who know GPE will find this themselves.

Two caveats before over-reading it: these are 2–3 epochs on synthetic data,
and the synthetic generator is not a proxy for real corpora. Re-run on Porto
and T-drive before quoting anything.

### Two methodological traps caught here

**The time channel leaks.** In the odd/even self-similarity protocol both
halves carry the same timestamps, so an absolute-time channel gives MRR =
1.000 — measuring the leak, not the tokenizer. `benchmark` warns if you
include it, and defaults to `geo_spatial`. Test the time channel on a
downstream task instead.

**Dimension must be matched.** GEO(i)+disp defaults to 38 dimensions against
GPE's 128. Reading that gap as evidence about symmetry confounds capacity with
structure. Use `geo_spatial128`.

**The synthetic default saturates.** With well-separated hubs every tokenizer
scores MRR ≈ 1.0 and nothing is discriminable; use `--dataset synthetic_hard`.

## Results from the smoke runs (synthetic)

### Experiment A

Now a **real downstream task with the same baselines used everywhere else**.
Backbone, head, optimiser, gradient clipping and target scaling are identical
across rows; only the tokenizer changes. A separate row adds the equivariant
aggregator on top of the GEO tokens, so the contribution of the tokenizer and
of the equivariant head can be read apart.

```bash
python -m geomob.cli exp_a --dataset csv --path commute.csv --task destination
python -m geomob.cli exp_a --dataset csv --path commute.csv --task eta
```

**Two targets with different symmetry types**, which makes the equivariance
measurement much sharper than a single task can:

| task | target | required behaviour under rotation | $\rho$ |
|---|---|---|---|
| `destination` | remaining displacement from the last observed point | the answer must rotate with the trip | $R_\theta$ |
| `eta` | remaining travel time | the answer must not change | $I$ |

Equivariance and invariance are the same property with different $\rho$, and a
construction tested on only one of them is under-tested. Run both: the
destination task is naturally a displacement and so favours the relative
channel, while ETA depends on absolute position through traffic and geography
and is where the absolute codes should do well. Winning both is the claim
worth making; winning only the favourable one is not.

Two fairness guards, both learned the hard way here. Targets are standardised
to a common scale fitted on the training set — without it every linear-head
model parks on the constant predictor and the aggregator appears to win
because its output is a combination of unit vectors and starts on the right
scale, which has nothing to do with symmetry. And gradients are clipped
identically for all rows, because a diverged baseline is evidence that the
baseline was not tuned, not evidence about symmetry.

The runner **refuses to let a failed row pass as a comparison**: any model that
never beats the constant predictor is listed in `warning_failed_to_fit`,
printed loudly, and greyed out in the figure. On the 336-trip toy corpus GPE
and Grid both trip this — a few hundred trips is not enough for a 128-dim
tokenizer through a shared backbone. Use a real corpus before reporting these
rows.

(The older synthetic two-model version, destination-displacement regression,
8 epochs:)

| | n=200 | n=1000 | n=4000 | equivariance err | explanation equivariance err |
|---|---|---|---|---|---|
| GEO + equivariant aggregator | **0.0525** | **0.0465** | **0.0250** | **6.2e-08** | **3.9e-05** |
| matched-capacity GRU baseline | 0.0599 | 0.0506 | 0.0454 | 0.388 | 0.043 |

The equivariance figures reproduce the draft's reported ~1e-6 vs 0.18–0.51.
The explanation-equivariance column is new: a ~1000× gap, and the one axis no
non-GEO competitor can match by construction.

Experiment F probes (held-out R²) show the designed losses landing exactly
where predicted:

| representation | total dist. | centroid dist. | heading (cos) | r. of gyration |
|---|---|---|---|---|
| GEO(i)+disp | **1.00** | **0.98** | **0.90** | **0.99** |
| GEO(i) only | −0.09 | 0.98 | 0.21 | 0.99 |
| disp only | **1.00** | 0.15 | **0.90** | 0.76 |
| GPE | −0.11 | 0.98 | 0.31 | 0.99 |
| raw xy | −0.01 | 0.22 | 0.10 | 0.91 |

Absolute-position codes (GPE, torus-only) cannot recover path length or
heading; the displacement channel cannot recover absolute position. Each loses
exactly what it was designed to lose, and the concatenation loses neither.

Noise saturation (cosine similarity at σ = 15 m GPS jitter): GPE(h=256) falls
to 0.87, GPE(h=128) to 0.94, torus lattice holds 0.98. GPE's own ε ablation
found finer settings worse; this is the mechanism.

## Layout

```
geomob/
  geo.py           ENU frames, action of G = SE(2) × Θ, latitude reprojection
  encoders.py      GPE (Algorithm 1), Space2Vec, φ_loc regimes (i)/(ii)/(iii),
                   DisplacementGEO, CyclicTimeGENEO, XY/Grid/TriW baselines
  equivariance.py  encoder / model / explanation equivariance, Lipschitz, noise
  codebook.py      k-means and torus-phase codebooks, corrected Experiment C
  data.py          synthetic generator, Porto/T-drive/GeoLife/AIS, GPE's SS protocol
  graph.py         induced or OSM road network, node2vec, map snapping,
                   TP/DITA/LCRS/NetERP network distances, HR@k
  csvdata.py       schema-driven CSV loader, corpus inspector, heading check,
                   user-disjoint splitting, example-corpus generator
  anomaly.py       seven channel-aligned injectors, the occupancy model, the
                   trivial-detector guard, and the predictions in EXPECTED
  figures/         style.py (palette, sizes), builders.py (one per result
                   file), __main__.py (auto-detect driver + LaTeX snippet)
  metrics.py       MR/MRR/MP/KP@10, mobility statistics, ridge probes
  models.py        GPE-matched backbone, EquivariantAggregator, relative-geo attention
  experiments/     exp_a_task (A, real task + shared baselines), exp_audit,
                   exp_similarity (B+G), exp_tokens_probe (C+F), exp_tul,
                   exp_section55 (architectures + road network)
  cli.py
```

Every encoder exposes an analytic `rho(v)` where one exists. Where none does,
`equivariance.py` fits the **best possible** orthogonal ρ by Procrustes on a
held-out split and reports the residual — baselines get the benefit of the
doubt and still show one.
