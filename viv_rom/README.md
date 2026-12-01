# viv_rom

Analysis and reduced-order modelling of vortex-induced vibration (VIV) from
forced-motion CFD (EllipSys3D) of a wind turbine blade.

Methods (one subpackage each):

| Subpackage | What it does |
|---|---|
| `viv_rom.pod` | Proper orthogonal decomposition of the sectional-force distribution, plus a physical power cross-check |
| `viv_rom.gpod` | Global POD: the snapshots of several simulations (one varying parameter) concatenated in time, one shared basis, leave-one-out validation |
| `viv_rom.spod` | Spectral POD (Welch/Towne): SPOD modes per frequency, harmonic content, phase-locking to the forced motion, energy injection per mode |
| `viv_rom.spectral` | Welch PSD per station, frequency-vs-span PSD / amplitude / phase maps, spectrogram, parameter sweep (lock-in diagram over wind speed, pitch or inclination) |

## Install

    pip install -e .[dev]     # pulls in numpy, scipy, matplotlib, pyyaml
    pytest

## Command line

    viv pod      --data-dir data/archive_1D --case a01_p85_i50 -u 10 --field combined
    viv spectral --data-dir data/archive_1D --case a01_p85_i50 -u 10 --field both
    viv spod     --data-dir data/archive_1D --case a01_p85_i50 -u 10 --field combined
    viv gpod     --data-dir data/archive_1D --case a01_p85_i50 --u-start 6 --u-stop 22 \
                 --normalization dynamic_pressure work --loo
    viv pod --help               # all options of a method

The force frame is a shared case option (`--frame`, `CaseConfig.frame`) of
every method -- see *Force frame* below.

The initial transient of the `.1HY` files is dropped with `--n-skip ROWS`
(`CaseConfig.n_skip`) or, as whole motion cycles, with `--n-skip-cycles N`
(`CaseConfig.n_skip_cycles`; the file is assumed to start at the beginning of
a cycle, one cycle being `1 / (f_forcing * dt)` rows). The two cannot be
combined: giving both is an error.

By default the loaded data are also cropped to a whole number of motion cycles
(`--no-whole-cycles`, `CaseConfig.whole_cycles`), so that an incomplete cycle
cannot bias the mean or the energy integrals: the incomplete cycle at the end
is dropped (with `--n-last`, the last `n` rows are taken and the incomplete
cycle at their start is dropped). This needs `--f-forcing` to match the
simulation (a period that is not a whole number of rows is reported) and fails
if less than one whole cycle is left. `viv gpod --no-whole-periods` also turns
it off.

Shortcuts `viv-pod`, `viv-spectral` and `viv-spod`, and `python -m viv_rom.pod` /
`python -m viv_rom.spectral` / `python -m viv_rom.spod`, run a single method. Figures go to
`results/<case>/u<speed>/<method>` unless `-o` is given.

### Parameter sweeps (wind speed, pitch angle or inclination angle)

All methods can run the whole analysis for several values of **one** parameter
instead of the single case, while the other two stay fixed: the wind speed
(`-u`), the pitch and the inclination (both from `--case`; the swept one is
replaced). Only one parameter can be swept at a time (ranges of two parameters
are refused). Select the sweep with a range of that parameter
(`start, start+step, ... <= stop`, stop inclusive, step default 1) or with an
explicit list:

| parameter | range options | folder of one value |
|---|---|---|
| wind speed | `--u-start --u-stop --u-step` | `u10` |
| pitch angle | `--pitch-start --pitch-stop --pitch-step` | `p85` |
| inclination angle | `--incl-start --incl-stop --incl-step` | `i50` |

    viv pod      --case a01_p85_i50 --u-start 6 --u-stop 22 --u-step 2             # wind speed
    viv pod      --case a01_p85_i50 -u 10 --pitch-start 75 --pitch-stop 95 --pitch-step 5
    viv spectral --case a01_p85_i50 -u 10 --incl-start 40 --incl-stop 60 --incl-step 5 -o results/incl
    viv spod     --case a01_p85_i50 -u 10 --parameter pitch --values 75 80 90      # irregular list

`--values` takes the values of `--parameter` (`wind_speed` if omitted) and
replaces a range. Values and range limits may be fractional (`--values 75 77.5 80`,
`--pitch-start 75 --pitch-stop 80 --pitch-step 2.5`; the file name then has to
match, e.g. `p77.50...`; `--n-skip-override 77.5=1800` likewise); whole numbers
are treated as integers as before. Each value writes to its own folder: the default folder
`results/<data>/<case>/u<speed>/<method>` already differs per pitch and
inclination (they are part of the case code); with `-o DIR` the results go to
`DIR/<folder of the value>` (`DIR/p80`, ...). Values without a `.1HY` file are
skipped and listed at the end; a failing value is logged and the sweep
continues (exit code 1).

The spectral lock-in diagram (dominant frequency vs. the parameter) is a sweep
of its own, done once for the first value that runs. It varies
`--sweep-parameter` over `--sweep-values`; by default it follows the sweep of
the run (a `--pitch-start ...` run gives the lock-in diagram over those pitch
angles) and over wind speeds (`--u-sweep`, default 6 ... 22) if the run is not
a sweep. A pitch or inclination sweep needs the values of the run's sweep or
`--sweep-values`; without any, the lock-in sweep is skipped with a warning.

    viv spectral --case a01_p85_i50 -u 10 --sweep-parameter pitch --sweep-values 75 80 85 90
    viv spectral --case a01_p85_i50 --pitch-start 75 --pitch-stop 90 --pitch-step 5 \
                 --sweep-parameter wind_speed --u-sweep 8 10 12   # lock-in over U, run over pitch

## Python

    from viv_rom.pod import PODConfig, analyse
    from viv_rom.spectral import SpectralConfig
    from viv_rom.spectral import analyse as spectral_analyse, write_figures

    cfg = SpectralConfig.from_case("a01_p85_i50", wind_speed=12,
                                   data_dir="data/archive_1D")
    res = spectral_analyse(cfg)          # numbers only: no plotting, no files
    res.station_peaks["fpar"], res.sweep.f_dom

    # lock-in sweep over the pitch angle instead of the wind speed
    cfg = SpectralConfig.from_case("a01_p85_i50", wind_speed=12,
                                   data_dir="data/archive_1D",
                                   sweep_parameter="pitch",
                                   sweep_values=(75, 80, 85, 90))
    spectral_analyse(cfg).sweep.values      # the pitch angles found
    write_figures(res, cfg, "results/u12")   # optional

`analyse` never plots or writes files; `write_figures` and `run` do.

### Saving and reloading results

Every run also saves its result and configuration to one file in the output
folder: `pod_results.npz`, `spectral_results.npz` or `spod_results.npz`
(next to the figures, so one file per value in a sweep).

    viv pod --case a01_p85_i50 -u 10 --no-export        # do not save
    viv pod --case a01_p85_i50 -u 10 --no-export-raw    # smaller file

`--no-export-raw` leaves out the raw force field (`Fx`, `Fz`, and the POD
snapshot matrix `field`; `t` and `y` are kept). Everything computed is kept,
but the loaded result then has `None` for the raw arrays, so methods that
need them (e.g. `SpectralAnalysisResult.components`) are unavailable. The
SPOD Fourier blocks (`blocks.q`) are kept as well and can be large.

    from viv_rom.io.export import load_result, save_result

    result, config = load_result("results/a01_p85_i50/u10/pod/pod_results.npz")
    # -> PODAnalysisResult, PODConfig (SpectralAnalysisResult/SpectralConfig
    #    and SPODAnalysisResult/SPODConfig for the other methods)
    save_result(result, config, "copy.npz", include_raw=False)

The file is a compressed NumPy archive: the arrays are stored natively and
the nested dataclasses as a JSON description (`__meta__`) naming their
classes. No pickle is used, and loading only instantiates classes from
`viv_rom`, so a file cannot run foreign code. Consequently results that
hold objects from outside the package (a user-defined `Normalizer`, a
lambda as `energy_error_reference`) cannot be exported; `save_result`
raises a `TypeError` naming the offending field. From Python,
`pipeline.run(config, export=False, export_raw=False)` and
`pipeline.write_results(result, config, output_dir)` do the same as the
flags.

## Force frame

All methods analyse the force in the frame chosen with `--frame` (shared
`CaseConfig.frame`, added to each method's parser by
`cli_common.add_case_arguments`; no method defines its own option):

| `--frame` | components (`--field`) | notes |
|---|---|---|
| `blade` (default for pod, gpod, spod) | `fx`, `fz` | CFD / blade root frame |
| `motion` (default for spectral) | `fpar`, `fperp` | along / normal to the local direction of motion |
| `inflow` | `fdrag`, `flift` | needs `--blade-file` (twist), depends on pitch and inclination |
| `rel_inflow` | `fd_rel`, `fl_rel` | relative inflow, time dependent; needs `--blade-file` |

    viv pod  ... --frame motion --field fpar
    viv gpod ... --frame inflow --blade-file blade.yaml --field combined

`--field` takes the components of the chosen frame, or `combined` (both,
stacked) for pod / gpod. The frames are orthonormal rotations per station, so
for the static frames (`blade`, `motion`, `inflow`) the singular values,
temporal coefficients and energy per section of a `combined` POD do not
change with the frame; the spatial modes are rotated, and single-component
fields do differ. `rel_inflow` rotates in time, which mixes harmonics and
changes the POD itself.

* The `work` normalization and the energy-injection / power diagnostics use
  the prescribed velocity expressed in the same frame, so the sectional power
  is frame independent. In the motion frame `F_perp` has no prescribed
  velocity and gets only the normalization floor weight.
* gpod builds the frame per case (`CaseConfig.frame_instance()`), so pitch or
  inclination sweeps with `inflow` follow the swept value.
* SPOD is restricted to `blade`.
* The default output directory does not contain the frame: running the same
  case with another `--frame` overwrites the previous results unless `-o` is
  given.

## POD preprocessing and normalization

`analyse` prepares the snapshot matrix in two separate, explicit steps
(`viv_rom/pod/preprocessing.py`): optional **normalization**, then
**mean removal**. `compute_pod` only does the SVD of the prepared fluctuation
field.
Normalization is off by default.

| name | factor | effect |
|---|---|---|
| `dynamic_pressure` | `F / q`, `q = 0.5 rho U^2` | removes the wind-speed scaling, so cases at different `U` are comparable |
| `work` | `F * phi(y) * A * omega` | weights sections by the prescribed velocity amplitude: energy then measures contribution to the energy injection (field in W/m) |

    viv pod ... --normalization dynamic_pressure work     # CLI (default: none)

    PODConfig.from_case("a01_p85_i50", normalization=())                  # none
    PODConfig.from_case("a01_p85_i50", normalization=("dynamic_pressure",))
    PODConfig.from_case("a01_p85_i50", normalization=(WorkWeightNormalizer(floor=1e-2),))

Modes, singular values and temporal coefficients live in the normalized space;
`result.reconstruct(r)` returns the rank-`r` field back in N/m. To add a
strategy, implement `Normalizer.scales(ctx)` and decorate it with
`@register_normalizer("name")` -- nothing else changes.

## Global POD over a parameter sweep

`viv_rom.gpod` builds one spatial basis for several simulations by
**concatenating their snapshot matrices in time** and decomposing the result:

    D_glob = [ sqrt(w_1) D'_1 | sqrt(w_2) D'_2 | ... | sqrt(w_N) D'_N ]

with `D'_c` the normalised, centred snapshot matrix of simulation `c` (exactly
the preparation of `viv pod`, applied per case) and `w_c` a case weight. This
is the eigenproblem of the pooled covariance `sum_c w_c D'_c D'_c^T`. The
time coefficients of a simulation are the projection `a_c(t) = Phi^T D'_c(t)`
of its own, unweighted data, so every simulation can be reconstructed
(`result.case(12).reconstruct(r)`, in N/m) and analysed with the single-case
tools (energy injection, harmonic phase).

    viv gpod --case a01_p85_i50 --u-start 6 --u-stop 22 --u-step 2 \
             --normalization dynamic_pressure work --centering case --loo
    viv gpod --case a01_p85_i50 -u 10 --parameter pitch --values 75 80 85 90
    viv gpod --case a01_p85_i50 -u 10 --incl-start 40 --incl-stop 60 --incl-step 5

    from viv_rom.gpod import GlobalPODConfig, analyse
    from viv_rom.pod import PODConfig

    base = PODConfig.from_case("a01_p85_i50", data_dir="data/archive_1D",
                               normalization=("dynamic_pressure", "work"))
    result = analyse(GlobalPODConfig(base=base, parameter="wind_speed",
                                     values=range(6, 23)))
    # or pitch / inclination at fixed wind speed (base.wind_speed):
    #     GlobalPODConfig(base=base, parameter="pitch", values=(75, 80, 85, 90))
    result.relative_error      # (n_cases, n_modes) error vs. modes kept
    result.force_error("physical")   # (n_cases, n_modes + 1) rms error in N/m
    result.mode_share          # share of each case's energy in each global mode
    result.mode_ownership      # share of each case in a global mode's energy
    result.case(12).energy     # EnergyInjection of the 12 m/s case, global modes
    result.case(12).force      # ForceError of that case (local: .local.force)
    result.angles              # principal angles between local subspaces

    from viv_rom.gpod import mode_count_criteria
    for c in mode_count_criteria(result):      # global vs local, per criterion
        print(c.title, c.global_basis, c.local, c.local_max, c.local_sum)

The decisions that matter, all options of `GlobalPODConfig` / `viv gpod`:

| option | choices | notes |
|---|---|---|
| `normalization` (of `base`) | as for `viv pod` | applied **per case**, with that case's wind speed. Without it the energy scales like `U^2` and the highest speeds dominate the basis. `work` is the same for all `U`, so all cases share one inner product |
| `centering` | `case` (default), `global`, `none`, or your own | `case`: each simulation's own mean is removed, the modes describe fluctuations and the mean field must be modelled separately. `global`: one common mean (average of the case means), the case-to-case mean differences then occupy modes. `none`: nothing removed |
| `weighting` | `time_average` (default), `snapshots`, `unit_energy`, or your own | weight `w_c` of a case: `1/n_c` (every case contributes its time-averaged covariance), `1` (plain concatenation: longer records dominate), `1/norm(D'_c)^2` (all cases equally energetic). Weights only select the basis |
| `whole_periods`, `n_periods` | `True`, `None` | crop every case to a whole number of forcing periods (oldest samples dropped), or to exactly the last `n` periods. A partial cycle biases the mean and the energy integral |
| `n_skip_overrides` | `{value: rows}` | per-value initial transient (a longer one at low wind speed, say). Replaces `n_skip` / `n_skip_cycles` of `base` for that value |
| `n_modes_keep` | `None` | truncate the basis |
| `force_tolerance`, `force_error_metrics` (of `base`) | `0.01`, `("rms", "energy")` | "modes required" criteria of the force field (below). The same settings as `viv pod` (see "Reconstruction threshold and force error"); `--force-tolerance`, `--force-metrics`. `GlobalPODConfig.force_tolerance` / `.force_error_metrics` read them from `base` |
| `energy_comparison_metrics` | `("rms", "total")` | "modes required" criteria of the energy injection (tolerance: `energy_tolerance` of `base`); `--compare-energy-metrics` |

Per case the result also holds the **local POD** (`compute_local`), i.e. what
`viv pod` gives for that simulation alone, plus the principal angles between
the leading `angle_modes`-dimensional local subspaces of neighbouring
simulations and to the global basis. Small angles mean one basis can
represent both; they are a cheap predictor of how many global modes are
needed.

**Modes required, global versus local** (`viv_rom.gpod.comparison`,
`04_modes_required`, the "Modes required" table of the summary). For every
simulation the number of modes needed to reach a tolerance (0.01 = 99 %) is
counted with the global basis, with its own local POD and, with `--loo`, with
the basis fitted without it:

| quantity | error | meaning |
|---|---|---|
| force field | `rms` | `norm(D' - D'_r) / norm(D')`, the rms error relative to the rms of the fluctuation (1 % rms is 99.99 % of the energy) |
| force field | `energy` | `1 -` captured share of the fluctuation energy (1 %: 99 % of the energy) |
| energy injection | `rms` | rms over the span of the station errors of `E(y)` (scaled by `energy_error_reference`) |
| energy injection | `total` | error of the span-integrated energy injection, `abs(W_rec - W) / abs(W)` |

The force errors are given in the **normalised space** (where the POD is
computed and the modes are orthonormal) and, if a normalisation is applied,
in **physical units** as well (the residual in N/m, each point weighted by
`1 / scaling^2`; `viv_rom.pod.force_error`). The two differ as soon as the
scaling varies along the span (`work`): a basis that is efficient in the
normalised space can need many more modes for the same error in N/m. Without
normalisation there is only the physical one. The same holds for the error
tables of the summary and for `03_reconstruction_error` (one row per space).

If all simulations shared one subspace the global basis would need no more
modes than the most demanding local POD (`local_max`). If the local subspaces
were mutually orthogonal it would need their sum (`local_sum`). The summary
lists both next to the global count. Keep in mind that `total` lets station
errors of opposite sign cancel, so it is met with fewer modes than the
spanwise `rms`, and that it is ill-conditioned where the net energy injection
is close to zero.

**Mode ownership** (`result.mode_ownership`, `10_mode_ownership`, table in
the summary): the energy of global mode `k` split among the simulations,
`o_ik = w_i norm(a_k^(i))^2 / sum_j w_j norm(a_k^(j))^2`, with `w_i` the case
weights of the basis (so the denominator is the pooled `sigma_k^2` and, with
`time_average`, a longer record does not own more; for records of equal
length this is the plain `norm(a_k^(i))^2 / sum_j norm(a_k^(j))^2`). A mode
owned by a single simulation is a case-specific structure that only adds to
the size of the global basis; its shape (`02_spatial_modes`) usually points
to the physical cause. The figure shows the first `n_modes_show` modes, one
marker per simulation.

**Leave-one-out** (`--loo`, `leave_one_out(config)`): each simulation is
projected onto a basis fitted *without* it. This is the number to quote for
"how well does the global basis represent an unseen condition"; the in-sample
error of a case that helped to build the basis is optimistic. A held-out
case is centred like the training cases (`case`: its own mean, i.e. the mean
is assumed to be modelled separately; `global`: the training mean).
`--loo-energy` adds the energy-injection analysis of the held-out cases
(slow: one analysis per case; `--energy-max-modes N` limits its cost).

The swept parameter is `wind_speed`, `pitch` or `inclination` (one at a
time); the others come from `base` (`--case`, `-u`). Output in the output
folder (`results/<case with XX>/gpod_<parameter>` by default, e.g.
`results/a01_p85_iXX/u10/gpod_inclination`; the fixed wind speed is part of the
path for a pitch or inclination sweep):
`gpod_summary.txt`, `gpod_results.npz` (reload with `load_result`;
`--no-export-raw` for a small file), `gpod_loo_results.npz` and
`01_energy_spectrum`, `02_spatial_modes`, `03_reconstruction_error`
(in-sample and leave-one-out, per error space), `04_modes_required` (global
versus local, one panel per criterion), `05_mode_share`,
`06_subspace_angles`, `07_mode_energy_injection` (energy injected per global
mode versus the parameter), `08_harmonic_response` (amplitude and phase of the
leading coefficients at the forcing frequency versus the parameter),
`09_temporal_spectra` (amplitude spectrum of the temporal coefficients of the
first `n_modes_show` global modes, one subplot per mode and one line per
simulation, with the forcing frequency, its harmonics and each simulation's
dominant peak marked) and `10_mode_ownership`.

**Convergence of the global basis** (`gpod_convergence.py` in the project
root; `viv_rom.gpod.convergence`): how many modes does the basis need as
simulations are added? The basis is built *greedily, worst first*: start with
one simulation of the pool, project every simulation of the pool onto the
current basis, add the one that is reproduced worst, repeat until the pool is
exhausted (`max_cases` stops earlier). After every step the same criteria as
in `04_modes_required` (force error per space and metric, energy-injection
errors) are evaluated for *all* simulations. The summary and figures show

* `members`: the modes the basis needs for the simulations *in* it, next to
  the limits of those simulations, with `r_i` the modes of simulation `i`'s
  own POD: `max_i r_i` (a shared subspace), `sum_i r_i` (orthogonal
  subspaces) and `ranked` (orthogonal subspaces, upper bound). `sum_i r_i` is
  not a strict bound: for orthogonal subspaces the pooled POD merely merges the
  local spectra (`w_i sigma_ik^2`, `w_i` the case weights), so an unneeded mode
  of one simulation can outrank a needed mode of another. `ranked` is the
  largest rank, in the merged and sorted spectrum, of the weakest mode any
  simulation needs (`merged_rank_bound`, `ConvergenceResult.local_ranked`; exact
  for `centering="case"`). It is at least `sum_i r_i`; the gap is the cost of
  the ranking. `sum_i r_i` and `ranked` are capped at the modes of the basis.
  The *sharing index* `(sum r_i - members) / (sum r_i - max r_i)` is 1
  for a shared and 0 for an orthogonal subspace. It is not confined to [0, 1]:
  the pooled POD is optimal for the pooled energy, not for every case;
* `pool`: the modes the basis needs for the whole pool, seen or not, and the
  step from which the tolerance holds for the whole pool;
* the largest error of the simulations not yet in the basis at some numbers of
  modes (`report_ranks`).

Which simulation is added next is decided by one criterion
(`selection`, default the first force criterion, e.g. `force/normalized/rms`;
any key of `mode_count_criteria`, e.g. `energy/total`) at one number of modes
(`n_modes_select`. Default: the modes the basis needs for the simulations it
already contains, i.e. its size if it were truncated as soon as it describes
its members). The first simulation is chosen by a *start rule* (`first`,
`middle`, `last`, `most_demanding`, `value`. Register more with
`register_start_rule`). `n_modes_max` (default 100) limits the modes that are
analysed, which bounds the cost of the energy-injection analysis; a criterion
that is not met with them is shown as not reached.

With `SweepMode.ALL` the pool is every value of the swept parameter whose
`.1HY` file exists for the fixed parameters (`viv_rom.gpod.discovery`). It
writes `gpod_convergence_summary.txt`, `gpod_convergence_results.npz` and
`01_modes_vs_cases`, `02_unseen_error`, `03_error_map` and `04_greedy_path` to
the `gpod_convergence` folder of the sweep's results. In Python:
`analyse(ConvergenceConfig(pod=config))` from
`viv_rom.gpod.convergence_pipeline` returns the `ConvergenceResult`.

**Extending the global POD.** The places where variants are expected are
plug-in points. Adding one does not touch existing code:

* a *centering* or *weighting* is a small class registered under a name
  (`register_centering` / `register_weighting` in `viv_rom.gpod.pooling`; same
  pattern as `register_normalizer`). The name is then accepted by
  `GlobalPODConfig` (and offered by `--centering` / `--weighting` of a command
  line built after the registration). Results store only the name, so a
  reloaded result needs the strategy registered again to project new cases;
* a *figure* is a function `FigureContext -> Figure` registered with
  `@register_figure("11_name", when=...)` (`viv_rom.gpod.figures`); every
  registered figure whose `when` holds is written by `write_figures`;
* a *force-error metric* or *error space* is registered with
  `register_force_metric` / `register_error_space`
  (`viv_rom.pod.force_error`), an *energy-injection metric* with
  `register_aggregator` or `register_span_metric`
  (`viv_rom.pod.energy_injection`). `mode_count_criteria` lists whatever was
  analysed, so the summary table and `04_modes_required` gain a column and a
  panel without further changes;
* the *decomposition* is a `solver(fluctuations, weights) -> (modes, sigma)`
  passed to `fit_global_basis(..., solver=...)` (default `pooled_svd`);
* the *data source* is a `loader(PODConfig) -> ForceFieldFile` passed to
  `analyse`, `leave_one_out`, `run` or `load_snapshots` (default: read the
  `.1HY` files), so the whole pipeline also runs on in-memory data.

Things to keep in mind when reading the results:

* Modes live in the *normalised* space; `reconstruct` returns N/m. Force
  errors are reported in both (see above); `relative_error` is the normalised
  one.
* The time coefficients of a case are *not* sortable by energy: the modes are
  ordered by pooled energy, and `case.pod.energy_frac` is that case's share.

## Reconstruction threshold and force error

How well a truncated POD reproduces the force field is judged with one
user-set threshold, `PODConfig.force_tolerance` (`--force-tolerance`, default
`0.01`, i.e. 99 %). It does two things:

* it sets the number of modes the POD reports as needed for the fluctuation
  energy: the smallest `r` that leaves at most `force_tolerance` of the energy
  uncaptured (`result.n_required`, `result.tolerance`; "Modes needed to
  capture 99% ..." in the summary). This count also feeds the power
  cross-check and the force-orbit figure. It used to be fixed at 99 % (and
  called `n99`; older `pod_results.npz` exports still load);
* it is the tolerance of the **force-error analysis**
  (`pod/force_error.py`, `result.force`): for every metric in
  `force_error_metrics` (`--force-metrics`; `rms`: relative rms error of the
  field, `energy`: share of the fluctuation energy not captured; empty =
  analysis off) the error versus the number of modes and the modes needed to
  meet the tolerance, in the normalised space and, if a normalisation is
  applied, in physical units (N/m). It adds a block to `pod_summary.txt` and
  the figure `11_force_reconstruction_error`.

These are the settings `viv gpod` uses for its "modes required" comparison
(`GlobalPODConfig.base`), so a POD and a global POD run with the same options
count modes with the same criteria.

    viv pod ... --force-tolerance 0.03 --force-metrics rms energy

`energy_tolerance` is separate: it is the tolerance of the energy-injection
analysis below.

## Energy injection and harmonic phase

Two further POD diagnostics run in `analyse` (both configurable on
`PODConfig`, both can be switched off):

* **Energy injection** (`pod/energy_injection.py`, `--no-energy-analysis`).
  `E(y) = integral (Fx*vx + Fz*vz) dt` [J/m] is linear in the field, so
  `E_rec(y; r) = E_mean(y) + sum_{k<=r} E_k(y)` exactly (normalization
  undone). This gives the energy injection of each mode, and per station
  `e_j(r) = |E_rec_j - E_j| / ref_j`, combined over the span by
  `mean`/`rms`/`max` (or any callable). The number of modes required is the
  smallest `r` after which the aggregated error stays below `energy_tolerance`
  (0.01 = 99 %); the error curves are not always monotonic, so the first dip
  below the tolerance does not count. `ref_j` is the peak `|E|` (`"peak"`, default) or local `|E_j|`.
  The span metric `total` judges the span-integrated energy injection
  instead, `|W_rec - W| / |W|` with `W = integral E(y) dy`
  (`--energy-metrics ... total`; not part of the default).
* **Harmonic phase** (`pod/phase.py`, `--phase-modes K --phase-harmonics H`).
  Least-squares fit of `a_k(t)` with the forcing frequency and harmonics
  `1..H`. Phase is the lead relative to the forced displacement
  `sin(omega t)` (0 deg: displacement, +90 deg: velocity). The sign of a POD
  mode is arbitrary, so each mode is oriented by its work alignment with the
  motion (`canonical_signs` with `work_alignment_weights`): the sign of
  `sum_i integral phi_k^i(y) psi_i(y) dy` over the physical mode shape is made
  positive, so a fundamental phase in (0, 180 deg) means the mode injects
  energy (+90 deg: maximum) and in (-180, 0) it damps. This replaces the
  "largest entry positive" rule, which can be decided at a station that hardly
  moves. `phase_modes=0` disables it.

    viv pod ... --energy-metrics rms max --energy-tolerance 0.01 --phase-modes 4

Results: `result.energy` (`.n_required`, `.modes`, `.mode_totals`,
`.curves`) and `result.phases` (`.phase_deg`, `.amplitude`, `.explained`).

## Extending the POD

`viv_rom.pod` is layered like `viv_rom.gpod` (each module depends only on the
ones before it): `snapshots` (a simulation prepared for decomposition) ->
`results`, `diagnostics` (options and per-simulation analyses) ->
`analysis` (`analyse_snapshots`: decompose + diagnose, no I/O) ->
`report`, `plotting` -> `figures` (catalogue) -> `pipeline` (sequencing only).
Every way to add a variant leaves the existing code untouched:

* a *normalization*, *energy-error aggregator* or *error reference* is
  registered under a name (`@register_normalizer`, `@register_aggregator`,
  `@register_reference`); the name is then accepted by `PODConfig` and offered
  by the command line (`--normalization`, `--energy-metrics`,
  `--energy-reference`);
* a *figure* is a function `FigureContext -> Figure` registered with
  `@register_figure("11_name", when=lambda ctx: ...)` (`viv_rom.pod.figures`);
  `write_figures` writes every registered figure whose `when` holds;
* a *section of the text report* is a function in `viv_rom/pod/report.py`
  from the result to lines of text;
* the *data source* is a `loader(PODConfig) -> ForceFieldFile` passed to
  `analyse` or `run` (default: read the `.1HY` files), so the pipeline also
  runs on in-memory data;
* the *diagnostics* of `analyse_snapshots` are chosen with
  `AnalysisOptions(energy=..., phases=..., power=..., force=...)` (`None`
  switches one off) rather than through the whole `PODConfig`.

Shared with `viv_rom.gpod`: the `Registry`, the figure catalogue and the
summary writer (`viv_rom/registry.py`, `figures.py`, `reporting.py`), the
`Snapshots` of a simulation (gpod adds the sweep value), the diagnostics
(`viv_rom.pod.diagnostics`; gpod adds the local reference) and the
`DecomposedCase` views of a result.

## Spectral: motion-aligned frame, force at the forcing frequency, cycle energy

* **Frame** (`viv_rom/domain/frames.py`, `--frame`,
  `CaseConfig.frame`, shared by all methods). Forces are rotated into the chosen frame
  *before* every spectral analysis (PSDs, maps, spectrogram, sweep, and the
  analyses below). `blade` (default) is the CFD `Fx`/`Fz`; `motion` rotates
  each station into `F_par` (along the local direction of motion, from the
  un-normalised mode shapes) and `F_perp` (+90 deg from it in the (x, z)
  plane); `--field` and `--sweep-field` then take `fpar`/`fperp`. The
  rotation is orthonormal and `F_par` carries all of the sectional power.
  New frames: implement `ForceFrame` (`name`, `labels`, `transform`) and
  `@register_frame("name")`.
* **Inflow frame** (`--frame inflow`, `--blade-file`). Resolves `(Fx, Fz)` of
  every section along the local flow and normal to it: `F_D` (`fdrag`) and
  `F_L` (`flift`, +90 deg from it in the (x, z) plane). The vortex-shedding
  force that carries the Strouhal frequency is `F_L`; the drag oscillates at
  twice that. Convention (`viv_rom/domain/inflow.py`): the inflow has a
  fixed direction `x_0`; the root frame (forces, motion) is `x_0` rotated
  clockwise by the pitch (angles from `+x` towards `+z`); the twist turns
  each section counter-clockwise, so `alpha(y) = pitch - twist(y)`. Since the
  forces are given in the blade root coordinate frame, only the twist is
  needed for the force rotation into the flow-aligned frame (neglecting the
  movement of the blade).
  Chord and twist come from a windIO file (default
  `data/IEA_10MW/IEA-10-198-RWT.yaml`, loaded lazily and only for the local
  flow quantities): `frame.angle_of_attack(y)`, `frame.projected_width(y)`
  (`D = c |sin alpha|`, the length scale for a local Strouhal number) and
  `frame.normal_speed(U)` (`U cos(inclination)`; the inclination does not
  change the in-plane flow direction). The CFD station `y` is measured from
  the rotor axis, the blade span is `r = y - 2.8 m`.

        from viv_rom.domain import InflowAlignedFrame
        frame = InflowAlignedFrame(pitch=85, inclination=50)
        frame.angle_of_attack(y)         # rad, per station
        viv spectral ... --frame inflow --field flift
* **Relative-inflow frame** (`--frame rel_inflow`, components `fd_rel` /
  `fl_rel`). Like the inflow frame, but the air is taken relative to the
  *moving* section: `w(y, t) = U cos(i) d - v(y, t)` with `d` the static flow
  direction and `v` the prescribed section velocity (`A omega phi(y)
  cos(omega t)`, the same velocity used for power and energy injection).
  `(Fx, Fz)` is resolved along / normal to `w` with the angle
  `phi_rel(y, t) = atan2(w_z, w_x)`, so the rotation depends on span *and*
  time. Helpers: `frame.relative_velocity(y, t)`, `relative_speed`,
  `flow_angle`, `angle_shift` (`phi_rel - phi`), `angle_of_attack(y, t)` and
  `projected_width(y, t)` (`c |sin alpha_eff|`). It uses the case's wind
  speed, motion amplitude and forcing frequency; with amplitude 0 it equals
  the inflow frame. Because the rotation oscillates at the forcing
  frequency, a harmonic force acquires sum / difference frequencies in this
  frame (e.g. shedding frequency +/- forcing frequency): it is meant for
  looking at the load relative to the instantaneous flow, not as a drop-in
  for the phase / energy analyses of the static frames. Frames are applied
  through `viv_rom.domain.frames.transform_forces(frame, y, Fx, Fz, t)`,
  which hands `t` only to frames with `time_dependent = True`; the
  lock-in sweep builds the frame for each value (the inflow frames depend on
  pitch and inclination, the relative-inflow frame also on the wind speed).

* **Force at the forcing frequency** (`spectral/forcing_response.py`,
  `--response-harmonics H`, `--no-forcing-response`). Joint least-squares
  fit of `f_forcing` and harmonics `1..H` per station and component: amplitude
  [N/m], phase and fit R^2. Phase is the lead relative to the forced
  displacement `sin(omega t)` (0: displacement, +90 deg: velocity). For
  `F_par` the fundamental injects `0.5 * A_1 * |v| * sin(phase)` of mean power:
  `0 < phase < 180 deg` excites, `-180 < phase < 0` damps; harmonics >= 2
  inject nothing over whole periods.
* **Cycle-by-cycle energy injection** (`spectral/cycle_energy.py`,
  `--no-cycle-energy`). Energy `E_c(y)` [J/m] and blade total [J] injected in
  each complete forcing cycle (frame independent: `p = Fx*vx + Fz*vz`), and how
  much it fluctuates: coefficient of variation, relative range, linear drift
  vs. detrended spread (transient vs. real fluctuation) and the number of
  damping cycles, per station and for the blade. Needs several complete cycles
  (with fewer than 3 the spread is flagged unreliable).

* **Vortex-shedding frequency and lock-in range** (`spectral/shedding.py`,
  `--no-shedding`, `--strouhal LOW HIGH`, `--lock-in-band LOW HIGH`). Each
  section is treated as a bluff body: `f_vs(y) = St * U / D(y)` with
  `D = c |sin(alpha)|`, the chord projected normal to the flow (the
  cross-flow width, from the inflow frame and the windIO blade), and `U`
  the *nominal* wind speed (not reduced by the inclination). `St` is the
  range 0.11-0.13 that Pellegrino & Meskell (2013) found for the NREL S809
  in 2D at high angles of attack: a rough guide here, since other airfoils
  and 3D flow are involved. The result is a band `[f_low, f_high]` per
  station. Lock-in may occur for `f_vs / f_n` of about 0.8-1.1 (amplitude
  dependent), so stations whose band overlaps `[0.8, 1.1] * f_forcing` are
  reported as *possible* lock-in, those entirely inside as *certain*
  (`result.shedding.possible_lock_in`, `.certain_lock_in`, `.spans()`).
  Figure `07_shedding_frequency` shows the band along the span with the
  forcing frequency and the lock-in range. Needs the blade file
  (`--blade-file`); without it the estimate is skipped with a warning.

    viv spectral ... --frame motion --field both --response-harmonics 3

`viv spectral` prints its text summary and also saves it as
`spectral_summary.txt` next to the figures (`-o` folder).

Results: `result.forcing_response` (`.amplitude`, `.phase`, `.explained`) and
`result.cycle_energy` (`.energy`, `.total`, `.station_stats`, `.total_stats`).
`motion` and `motion_amplitude` are now part of the shared `CaseConfig`.

## Extending the spectral analysis

`viv_rom.spectral` is layered like `viv_rom.pod` (each module depends only on
the ones before it): the numerics (`core`, `forcing_response`,
`cycle_energy`, `shedding`) -> `config` -> `snapshots` (a simulation
in the chosen force frame) -> `results` -> `analysis` (`analyse_snapshots`:
station peaks + the optional analyses) -> `report`, `plotting` (draws what it
is given, estimates nothing) -> `figures` (catalogue) -> `pipeline`
(sequencing only). Every way to add a variant leaves the existing code
untouched:

* a *figure* is a function `FigureContext -> Figure` registered with
  `@register_figure("08_name", when=lambda ctx: ...)`
  (`viv_rom.spectral.figures`). It makes the spectral estimates it shows with
  `viv_rom.spectral.core` and hands them to a drawing function of `plotting`.
  A figure per component of the run (the spectrograms) is a *series*:
  `@register_series("03_name")` on a function that yields
  `(file name, figure)` pairs;
* a *force frame* is registered with `register_frame` in
  `viv_rom/domain/frames.py` and is then accepted by `CaseConfig(frame=)`
  and offered by `--frame` of every method (SPOD excepted);
* a *section of the text report* is a function in
  `viv_rom/spectral/report.py` from the result to lines of text;
* the *data source* is a `loader(SpectralConfig) -> ForceFieldFile` passed to
  `analyse` or `run` (default: read the `.1HY` files). The lock-in sweep
  reads the other values of the swept parameter (wind speed, pitch or
  inclination) through the same loader, so the pipeline also runs on
  in-memory data;
* the *analyses* of `analyse_snapshots` are chosen with
  `AnalysisOptions(sweep=..., response=..., cycle_energy=..., shedding=...)`
  (`None` switches one off) rather than through the whole `SpectralConfig`;
  `frequency_sweep` itself only needs functions that supply the force field
  and the frame of one value of the swept parameter. `SweepOptions` /
  `SweepResult` carry the `parameter` (`wind_speed`, `pitch`, `inclination`)
  and its `values`; results exported before the sweep could be any parameter
  (`SweepResult.wind_speeds`) still load.

Shared with `viv_rom.pod` and `viv_rom.gpod`: the `Registry` (also behind the
frames), the figure catalogue, the summary writer and the record log
(`viv_rom/registry.py`, `figures.py`, `reporting.py`), the `CaseLoader` type
(`viv_rom/loading.py`) and the `y`, `t`, `Fx`, `Fz` views of a simulation
(`ForceFileView` in `viv_rom/domain/data.py`).

## Spectral POD (SPOD)

`viv_rom.spod` implements the Welch-type SPOD of Towne, Schmidt & Colonius
(2018). The de-meaned (and optionally normalised, as for the POD) field is
cut into overlapping, windowed blocks; at every frequency the eigen-problem
of the cross-spectral density gives the SPOD modes -- complex spanwise shapes
that oscillate at a single frequency -- and their power
`lambda_k(f)` (one-sided weighted PSD, so `sum(lambda) df` is the
mean-square of the field). A coherent, locked response collapses onto *one*
SPOD mode, whereas the real POD of the same data needs several.

    viv spod --case a01_p85_i50 -u 10 --field combined --segment-periods 2
    viv spod ... --normalization dynamic_pressure --weighting span

* **Blocks:** `--segment-periods` (default 2) sets the block length in
  forcing periods, hence the resolution `df = f_forcing / segment_periods`
  and, with a whole number of samples per period, puts the forcing
  frequency and harmonics exactly on bins. Shorter blocks give more blocks
  (= more modes, steadier estimates), longer blocks resolve close lines
  (e.g. a free shedding frequency next to the forcing). `--n-fft`,
  `--overlap` and `--window` give full control. At least two blocks are
  required.
* **Weighting:** `--weighting span` (default, integral over the span) or
  `identity`; add your own with `register_inner_product`.
* **Phase locking** (`spod/locking.py`): the motion is deterministic, so
  each mode's coefficients are regressed on the blocks of `sin(n w t)`. This
  fixes the arbitrary eigenvector phase and gives the locked mode shape
  `H_k(y)`: force `|H_k| sin(n w t + arg H_k)` with the phase convention of the
  POD/spectral modules (+90 deg = in phase with the velocity). It also
  yields the *locked fraction* of the power at each harmonic and the
  coherence of each mode with the motion -- a lock-in strength measure that
  can be compared between wind speeds / pitch angles. Unrelated noise
  gives a floor of about `1/n_blocks`, which the report states.
* **Energy injection** (`spod/injection.py`): the mean power of the locked
  fundamental is `p = 1/2 v_amp Im(H)`; it splits exactly over the SPOD
  modes, with the same "modes needed for 99 %" metrics as the POD
  (`--energy-tolerance`, `--energy-metrics`, `--energy-reference`).
* **Output** (`-o` folder): `spod_summary.txt` (also printed) and figures
  `01_eigenvalue_spectrum`, `02_harmonic_modal_content`,
  `03_leading_mode_map`, `04_locked_modes`, `05_injection`.

### Extending the SPOD

`viv_rom.spod` is layered like `viv_rom.pod` and `viv_rom.spectral` (each
module depends only on the ones before it): the numerics (`weights`,
`blocks`, `core`, `content`, `locking`, `injection`) -> `config` ->
`snapshots` (the *same* prepared snapshots as the POD: raw field, layout and
normalisation scaling) -> `results` -> `analysis` (`analyse_snapshots`) ->
`report`, `plotting` (draws what it is given, estimates nothing) ->
`figures` (catalogue) -> `pipeline` (sequencing only). Every way to add a
variant leaves the existing code untouched:

* an *energy norm* is registered with `register_inner_product("name")`
  (`viv_rom.spod.weights`, backed by the shared `Registry`) and is then
  accepted by `SPODConfig(weighting=)` and offered by `--weighting`; an
  `InnerProduct` instance can also be given directly in
  `AnalysisOptions(weighting=...)`;
* a *figure* is a function `FigureContext -> Figure` registered with
  `@register_figure("06_name", when=lambda ctx: ...)`
  (`viv_rom.spod.figures`);
* a *section of the text report* is a function in `viv_rom/spod/report.py`
  from the result to lines of text (no lines: the section is left out);
* the *data source* is a `loader(SPODConfig) -> ForceFieldFile` passed to
  `analyse` or `run` (default: read the `.1HY` files), so the pipeline also
  runs on in-memory data;
* the *analysis* of `analyse_snapshots` is chosen with
  `AnalysisOptions(weighting=..., segments=SegmentOptions(...),
  content=ContentOptions(...), injection=InjectionOptions(...))`
  (`injection=None` switches the energy injection off) rather than through
  the whole `SPODConfig`; `AnalysisOptions.from_config(config)` is what a run
  uses.

Results written by earlier versions (`spod_results.npz`) still load: the
classes that moved (`SPODAnalysisResult`, `HarmonicContent`,
`SpectralPeaks`) remain importable from their former modules.

## Conventions

* Sectional fields (`Fx`, `Fz`, POD snapshot matrices) have shape
  `(n_sections, n_steps)`; spanwise spectral maps `(n_stations, n_freqs)`.
* `CaseConfig` (`viv_rom/config.py`) holds what every method shares (case,
  wind speed, trimming, forcing frequency); `PODConfig` and `SpectralConfig`
  extend it.
* The parameters that can be swept (wind speed, pitch, inclination: names,
  axis labels, folder prefixes) are defined once in `viv_rom/parameters.py`;
  a sweep varies exactly one of them. The CLI selection and the per-value runner
  are `sweep_from_args` / `run_over_sweep` in `viv_rom/cli_common.py`.

## Layout

    viv_rom/
      config.py  loading.py  signal_utils.py    shared by all methods
      parameters.py                              the sweepable parameters
      registry.py figures.py reporting.py        shared plumbing: named registry,
                                                 figure catalogue, summary writer
      cli.py  cli_common.py                      `viv <method>` umbrella CLI
      domain/   data.py, motion.py, frames.py     data containers, forced motion,
                blade.py, inflow.py                force frames, windIO blade
                                                 geometry, inflow conventions
      io/       cfd_reader, export               Load .1HY files, save/load results (.npz)
      pod/      core normalization preprocessing energy_injection force_error
                phase power
                config snapshots results diagnostics analysis report plotting
                figures pipeline cli
      gpod/     pooling config snapshots core results diagnostics analysis
                comparison report plotting figures pipeline cli
                convergence convergence_report convergence_plotting
                convergence_figures convergence_pipeline discovery
      spectral/ core forcing_response cycle_energy shedding sweep
                config snapshots results analysis report plotting figures
                pipeline cli
      spod/     weights blocks core content locking injection
                config snapshots results analysis report plotting figures
                pipeline cli

## Adding a method (worked example: `spod`)

1. Create `viv_rom/spod/` with `config.py` (`SPODConfig(CaseConfig)`), the
   numerics, `results.py` (the result container), `analysis.py`
   (`analyse_snapshots(snapshots, options)`), `report.py` (the text),
   `figures.py` (the catalogue), `pipeline.py` (`analyse`, `write_figures`,
   `run`) and `cli.py`. Reuse the shared plumbing: `Snapshots` /
   `build_snapshots` of the POD when the method decomposes the same field, a
   `FigureCatalogue` for the figures (`viv_rom/figures.py`), `save_summary`
   and `log_record` for the text report and the record log
   (`viv_rom/reporting.py`), a `Registry` for any named strategy
   (`viv_rom/registry.py`) and `ForceFileView` for the `y`, `t`, `Fx`, `Fz`
   views; see `viv_rom/spod/` for the pattern.
2. `cli.py` exposes `add_arguments(parser)` and `run_from_args(args)`;
   import the pipeline *inside* `run_from_args`.
3. Register it in `METHODS` in `viv_rom/cli.py` and add a `viv-spod`
   script to `pyproject.toml` if wanted.
