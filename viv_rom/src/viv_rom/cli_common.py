"""Pieces shared by the command-line interfaces of all methods.

Kept free of matplotlib and pipeline imports so ``viv --help`` stays fast.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path
from typing import Callable, Sequence

from viv_rom.config import CaseConfig, parse_case
from viv_rom.domain.frames import available_frames
from viv_rom.io.cfd.cfd_reader import available_file_patterns
from viv_rom.parameters import (SWEEP_PARAMETERS, Sweep, number,
                                sweep_parameter, value_range)


def add_case_arguments(parser: argparse.ArgumentParser,
                       defaults: CaseConfig | None = None,
                       frames: Sequence[str] | None = None) -> None:
    """Add the options selecting and trimming a CFD case.

    Parameters
    ----------
    defaults : CaseConfig, optional
        Config whose values are the defaults of the options (the method's
        own config, e.g. ``PODConfig()``, as methods differ in their default
        frame). Default: a plain :class:`CaseConfig`.
    frames : sequence of str, optional
        The frames the method supports (default: every registered frame).
    """
    d = CaseConfig() if defaults is None else defaults
    parser.add_argument("--data-dir", type=Path, default=d.data_dir,
                        help="folder containing the .1HY files")
    parser.add_argument("--case", default=d.case,
                        help="amplitude/pitch/inclination code "
                             "(default: %(default)s)")
    parser.add_argument("-u", "--wind-speed", type=number, default=d.wind_speed,
                        help="wind speed [m/s] (default: %(default)s)")
    parser.add_argument("-fp", "--file-pattern", type=str,
                        choices=available_file_patterns(),
                        default=d.file_pattern,
                        help="File naming pattern (default: %(default)s)")
    # default None (not d.n_skip): lets case_kwargs notice that the option
    # was given, to refuse it together with --n-skip-cycles
    parser.add_argument("--n-skip", type=int, default=None,
                        help="initial-transient rows to drop "
                             f"(default: {d.n_skip}); cannot be combined "
                             "with --n-skip-cycles")
    parser.add_argument("--n-skip-cycles", type=int, default=None,
                        help="initial-transient full motion cycles to drop "
                             "from the start of the file (assumed to start "
                             "at the beginning of a cycle; one cycle is "
                             "1/(f_forcing*dt) rows); cannot be combined "
                             "with --n-skip")
    parser.add_argument("--n-last", type=int, default=d.n_last,
                        help="rows to keep after --n-skip (default: all)")
    parser.add_argument("--no-whole-cycles", action="store_true",
                        default=not d.whole_cycles,
                        help="keep the rows as they are: by default the "
                             "data are cropped to a whole number of motion "
                             "cycles (the incomplete one at the end is "
                             "dropped; needs --f-forcing to match the "
                             "simulation)")
    parser.add_argument("--f-forcing", type=float, default=d.f_forcing,
                        help="excitation frequency [Hz] "
                             "(default: %(default)s)")
    parser.add_argument("--blade-file", type=Path, default=d.blade_file,
                        help="windIO blade description (chord, twist) used "
                             "by the 'inflow' frame (default: %(default)s)")
    parser.add_argument("--frame",
                        choices=tuple(frames) if frames is not None
                        else available_frames(),
                        default=d.frame_name,
                        help="coordinate frame the forces are rotated into "
                             "before analysis: 'blade' (Fx/Fz as delivered "
                             "by the CFD), 'motion' (along/normal to the "
                             "local motion, fpar/fperp), 'inflow' (along/"
                             "normal to the free stream, fdrag/flift) or "
                             "'rel_inflow' (along/normal to the inflow "
                             "relative to the moving section, "
                             "fd_rel/fl_rel) (default: %(default)s)")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="figure output folder (default: "
                             "results/<case>/u<speed>/<method>); with a "
                             "parameter sweep, one subfolder per value "
                             "(u10, p85, i50) is created inside it")
    add_sweep_arguments(parser)


def add_sweep_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that select a sweep of one parameter.

    The sweep varies wind speed, pitch angle *or* inclination angle (never
    two at once); the other two stay at the values of ``--case`` /
    ``--wind-speed``. The values come from a range of one parameter or from
    ``--values``.
    """
    g = parser.add_argument_group(
        "parameter sweep",
        "Run the analysis for several values of ONE parameter (wind speed, "
        "pitch angle or inclination angle) instead of the single case. The "
        "other two parameters stay at the value of --case / --wind-speed "
        "(the swept one is replaced). Give a range, or --values. Values "
        "without a data file are skipped.")
    g.add_argument("--parameter", choices=SWEEP_PARAMETERS, default=None,
                   help="the swept parameter. Inferred from the range given. "
                        "Needed with --values (default there: wind_speed)")
    g.add_argument("--values", type=number, nargs="+", default=None,
                   metavar="V",
                   help="values of the swept parameter, whole or fractional "
                        "(e.g. 75 77.5 80; use instead of a range)")
    for p in (sweep_parameter(name) for name in SWEEP_PARAMETERS):
        names = [f"--{p.option}-{k}" for k in ("start", "stop", "step")]
        if p.name == "inclination":     # --incl-start or --inclination-start
            names = [[n, n.replace("--incl-", "--inclination-")]
                     for n in names]
        else:
            names = [[n] for n in names]
        g.add_argument(*names[0], dest=f"{p.option}_start", type=number,
                       default=None, metavar="V",
                       help=f"first {p.title} [{p.unit}]")
        g.add_argument(*names[1], dest=f"{p.option}_stop", type=number,
                       default=None, metavar="V",
                       help=f"last {p.title} [{p.unit}], inclusive")
        g.add_argument(*names[2], dest=f"{p.option}_step", type=number,
                       default=None, metavar="DV",
                       help=f"{p.title} increment [{p.unit}] (default: 1)")


def add_export_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options controlling the export of the result to a file."""
    group = parser.add_argument_group(
        "result export",
        "Result and config are saved to <method>_results.npz in the output "
        "folder (reload with viv_rom.export.load_result).")
    group.add_argument("--no-export", action="store_true",
                       help="do not save the results to a file")
    group.add_argument("--no-export-raw", action="store_true",
                       help="leave the raw force fields out of the export "
                            "(much smaller file)")


def export_kwargs(args: argparse.Namespace) -> dict:
    """Keyword arguments for a pipeline's ``run`` from the export options."""
    return {"export": not getattr(args, "no_export", False),
            "export_raw": not getattr(args, "no_export_raw", False)}


def case_kwargs(args: argparse.Namespace) -> dict:
    """:class:`CaseConfig` keyword arguments from parsed CLI arguments.

    Raises
    ------
    ValueError
        If both ``--n-skip`` and ``--n-skip-cycles`` were given.
    """
    if args.n_skip is not None and args.n_skip_cycles is not None:
        raise ValueError("--n-skip and --n-skip-cycles cannot both be "
                         "given: skip either rows or whole motion cycles.")
    skip = {}       # unset options leave the defaults of the config
    if args.n_skip is not None:
        skip["n_skip"] = args.n_skip
    if args.n_skip_cycles is not None:
        skip["n_skip_cycles"] = args.n_skip_cycles
    return {**parse_case(args.case), "data_dir": args.data_dir,
            "file_pattern": args.file_pattern,
            "wind_speed": args.wind_speed, **skip,
            "n_last": args.n_last, "f_forcing": args.f_forcing,
            "whole_cycles": not args.no_whole_cycles,
            "blade_file": args.blade_file, "frame": args.frame}


def setup_runtime() -> None:
    """Headless plotting and plain-message logging for batch runs."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")


# =============================================================================
# Parameter sweep
# =============================================================================
def sweep_from_args(args: argparse.Namespace) -> Sweep | None:
    """The sweep requested by the sweep options, or ``None`` for a single run.

    A sweep is given either as a range of one parameter (``--u-start`` /
    ``--u-stop`` / ``--u-step``, ``--pitch-...``, ``--incl-...``; start and
    stop together, the step defaults to 1) or as ``--values`` (with
    ``--parameter``; wind speed if omitted). Exactly one parameter may be
    swept.

    Raises
    ------
    ValueError
        For an incomplete or contradictory request, e.g. ranges of two
        parameters.
    """
    ranges = {}
    for name in SWEEP_PARAMETERS:
        p = sweep_parameter(name)
        given = tuple(getattr(args, f"{p.option}_{k}", None)
                      for k in ("start", "stop", "step"))
        if any(v is not None for v in given):
            ranges[name] = given
    values = getattr(args, "values", None)
    parameter = getattr(args, "parameter", None)

    if len(ranges) > 1:
        raise ValueError(
            "Only one parameter can be swept at a time, but ranges of "
            f"{' and '.join(ranges)} were given.")
    if ranges and values is not None:
        raise ValueError("Give either --values or a range, not both.")

    if ranges:
        (name, (start, stop, step)), = ranges.items()
        if parameter not in (None, name):
            raise ValueError(f"--parameter {parameter} contradicts the "
                             f"{name} range that was given.")
        p = sweep_parameter(name)
        flag = f"--{p.option}"
        if start is None and stop is None:
            raise ValueError(f"{flag}-step needs {flag}-start and "
                             f"{flag}-stop.")
        if start is None or stop is None:
            raise ValueError(f"{flag}-start and {flag}-stop must be given "
                             "together.")
        return Sweep(name, tuple(value_range(name, start, stop,
                                             1 if step is None else step)))
    if values is not None:
        return Sweep(parameter or "wind_speed", tuple(values))
    if parameter is not None:
        raise ValueError(f"--parameter {parameter} needs --values or a "
                         "range of that parameter.")
    return None


def run_over_sweep(args: argparse.Namespace,
                   make_config: Callable[[argparse.Namespace], object],
                   run: Callable[..., object],
                   adapt: Callable[[object, bool], object] | None = None
                   ) -> int:
    """Run one method for a single case or for a requested sweep.

    Parameters
    ----------
    make_config : callable(args) -> config
        Builds the method config from the parsed arguments.
    run : callable(config, output_dir=...)
        The method pipeline's ``run``.
    adapt : callable(config, is_first) -> config, optional
        Per-value adjustment, e.g. to do sweep-independent work only once.

    Without a sweep this is exactly ``run(make_config(args), output_dir=
    args.output_dir)``. With a sweep, every value of the swept parameter
    (wind speed, pitch or inclination) replaces that parameter in the config
    and gets its own run; with ``-o DIR`` the results go to
    ``DIR/<tag><value>`` (``u10``, ``p85``, ``i50``), otherwise to the
    method's default folder of that case. Values without a data file are
    skipped and reported; other errors are logged, the sweep continues and
    the exit code is 1.

    Returns
    -------
    int
        Process exit code: 0 on success, 1 if nothing ran or a value failed.
    """
    log = logging.getLogger(__name__)
    try:
        sweep = sweep_from_args(args)
    except ValueError as err:
        raise SystemExit(f"error: {err}") from None
    try:
        base = make_config(args)
    except ValueError as err:       # e.g. --n-skip together with
        raise SystemExit(f"error: {err}") from None     # --n-skip-cycles
    if sweep is None:
        run(base, output_dir=args.output_dir)
        return 0

    spec = sweep.spec
    log.info("%s sweep over %s", spec.title.capitalize(), list(sweep.values))
    done, missing, failed = [], [], []
    for value in sweep.values:
        log.info("\n%s\n%s\n%s", "=" * 60, spec.describe(value), "=" * 60)
        config = dataclasses.replace(base, **{sweep.parameter: value})
        if adapt is not None:
            config = adapt(config, not done)
        out = None if args.output_dir is None else \
            Path(args.output_dir) / spec.tag_of(value) / config.analysis_name
        try:
            run(config, output_dir=out)
        except FileNotFoundError as err:
            log.warning("Skipping %s: %s", spec.describe(value), err)
            missing.append(value)
        except Exception:                      # keep the sweep going
            log.exception("Analysis failed for %s", spec.describe(value))
            failed.append(value)
        else:
            done.append(value)

    log.info("\n%s sweep %s: completed %s", spec.title.capitalize(),
             list(sweep.values), done or "none")
    if missing:
        log.info("  no data file for %s", missing)
    if failed:
        log.info("  failed for %s", failed)
    return 0 if done and not failed else 1
