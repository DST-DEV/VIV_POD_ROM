"""Convergence of the global basis as simulations are added to it.

If the simulations of a sweep shared one subspace, a basis fitted to some of
them would reproduce the others, and the number of modes that the basis needs
for a given accuracy would be the largest number any single simulation needs
(``max_i r_i``, the number of its own POD). If their subspaces were mutually
orthogonal, every new simulation would add its own modes: at least
``sum_i r_i`` of them, and more if the pooled POD ranks unneeded modes of one
simulation above needed modes of another (``ConvergenceResult.local_ranked``
merges the local spectra to get that bound). All bounds are capped at the
modes of the basis. This module measures where a sweep lies between the limits
by building the basis *greedily*, as in the "worst-first" construction of
global bases in the literature on POD of wind-turbine wakes (Moreno et al.):

1. Start the basis with one simulation.
2. Project every simulation of the pool onto the basis.
3. Add the simulation the basis reproduces worst, and go back to 2 until the
   pool is exhausted (or ``max_cases`` is reached).

At every step the same criteria as in :mod:`viv_rom.gpod.comparison` (the
force error in every error space and metric, the energy-injection errors) are
evaluated for *all* simulations of the pool, so one can read off

* how many modes the basis needs for the simulations it contains, against
  the bounds ``max_i r_i``, ``sum_i r_i`` and the ranked orthogonal bound
  of those simulations,
* how many it needs for the whole pool, and
* how well it reproduces the simulations it has not seen yet.

Only the selection of the next simulation uses a single criterion (and a
number of modes, see :class:`ConvergenceConfig`). This module computes; the
text is in :mod:`viv_rom.gpod.convergence_report`, the figures in
:mod:`viv_rom.gpod.convergence_plotting`.
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from viv_rom.gpod.analysis import project
from viv_rom.gpod.comparison import CriterionSpec, criterion_specs
from viv_rom.gpod.config import GlobalPODConfig
from viv_rom.gpod.core import fit_global_basis
from viv_rom.gpod.diagnostics import DiagnosticsOptions, local_reference
from viv_rom.gpod.snapshots import CaseSnapshots
from viv_rom.parameters import canonical_value, values_array
from viv_rom.registry import Registry

logger = logging.getLogger(__name__)

#: ``(values, difficulty, start_value) -> index`` of the simulation the basis
#: starts with. ``values`` are the (ascending) sweep values of the pool and
#: ``difficulty`` the modes each simulation needs on its own for the
#: selection criterion (a very large number where it never reaches it).
StartRule = Callable[[np.ndarray, np.ndarray, "int | None"], int]

#: How the first simulation of the basis is chosen.
START_RULES: Registry[StartRule] = Registry("start rule")
register_start_rule = START_RULES.register


def available_start_rules() -> tuple[str, ...]:
    return START_RULES.names()


# Built-in rules. Each returns an index into the (ascending) pool.
START_RULES.add("first", lambda values, difficulty, value: 0)
START_RULES.add("last", lambda values, difficulty, value: len(values) - 1)
START_RULES.add("middle", lambda values, difficulty, value: len(values) // 2)
START_RULES.add("most_demanding",
                lambda values, difficulty, value: int(np.argmax(difficulty)))


@register_start_rule("value")
def _start_at_value(values: np.ndarray, difficulty: np.ndarray,
                    value: int | None) -> int:
    # Look the requested sweep value up in the pool; it has to be one of them.
    hits = np.flatnonzero(values == value)
    if not hits.size:
        raise ValueError(f"The start value {value!r} is not in the pool "
                         f"{values.tolist()}.")
    return int(hits[0])


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class ConvergenceConfig:
    """What to run: the pool, how the basis is fitted and who is added next.

    Attributes
    ----------
    pod : GlobalPODConfig
        The pool (``parameter`` and ``values``), how the basis is fitted
        (``centering``, ``weighting``, ...) and what is evaluated: the force
        errors (``force_tolerance``, ``force_error_metrics``) and the energy
        injection (``base`` and ``energy_comparison_metrics``), exactly as
        in the global POD. ``pod.n_modes_keep`` limits the basis if
        ``n_modes_max`` is not given.
    selection : str or None
        Criterion that decides which simulation is added next: the key of a
        :class:`~viv_rom.gpod.comparison.CriterionSpec` such as
        ``"force/normalized/rms"`` or ``"energy/total"``. ``None``: the first
        force criterion.
    n_modes_select : int or None
        Number of modes of the basis at which the simulations of the pool are
        compared for the selection. ``None`` (default): the modes the basis
        needs for the simulations it contains, i.e. the size a basis would
        have if it were truncated as soon as it describes its own members
        well enough. Then the simulation with the largest error at that size
        is the one the basis does not describe.
    start : str
        How the first simulation is chosen: a name in ``START_RULES``
        (``"first"``, ``"middle"``, ``"last"``, ``"most_demanding"`` (needs
        the most modes on its own), ``"value"`` (``start_value``)).
    start_value : int, float or None
        Sweep value to start with (``start="value"``).
    n_modes_max : int or None
        Modes of the basis that are analysed. Limits the cost (the
        energy-injection analysis is done per mode). A criterion that is not
        reached with them counts as "not reached". ``None``: ``pod.
        n_modes_keep`` (all modes if that is ``None`` too).
    max_cases : int or None
        Stop once the basis holds this many simulations. If ``None`` consider
        all simulations from the pool. Defaults to ``None``.
    report_ranks : sequence of int or None
        Numbers of modes at which the errors of the simulations that are not
        in the basis are reported. ``None``: a quarter, half and all of the
        modes the final (complete) basis needs for the selection criterion.
    """
    pod: GlobalPODConfig
    selection: str | None = None
    n_modes_select: int | None = None
    start: str = "middle"
    start_value: int | float | None = None
    n_modes_max: int | None = 100
    max_cases: int | None = None
    report_ranks: tuple[int, ...] | None = None

    def __post_init__(self):
        START_RULES.get(self.start)           # fail early on an unknown rule
        if self.start == "value" and self.start_value is None:
            raise ValueError('start="value" needs a start_value.')
        for name in ("n_modes_select", "n_modes_max", "max_cases"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}.")
        if self.report_ranks is not None:
            self.report_ranks = tuple(int(r) for r in self.report_ranks)
            if not self.report_ranks or min(self.report_ranks) < 1:
                raise ValueError("report_ranks must be positive integers.")

    @property
    def n_modes_kept(self) -> int | None:
        """Modes of the basis that are kept and analysed."""
        return (self.n_modes_max if self.n_modes_max is not None
                else self.pod.n_modes_keep)


# =============================================================================
# Results
# =============================================================================
@dataclass(frozen=True, eq=False)
class CriterionInfo:
    """A criterion of the analysis (see
    :class:`~viv_rom.gpod.comparison.CriterionSpec`)."""
    key: str
    quantity: str
    label: str
    tolerance: float

    @property
    def title(self) -> str:
        return f"{self.label} <= {100 * self.tolerance:g} %"


@dataclass(frozen=True, eq=False)
class ConvergenceStep:
    """The basis fitted to some simulations, seen by the whole pool.

    Attributes
    ----------
    added : int
        Sweep value added to the basis at this step (the first one for the
        first step).
    included : tuple of int
        Sweep values in the basis, in the order they were added.
    n_modes : int
        Modes of the basis (analysed).
    n_modes_total : int
        Modes of the basis (total).
    pooled_tolerance : int or None
        Modes to reach the force tolerance of the pooled energy of the
        simulations in the basis.
    n_select : int
        Number of modes at which the pool was compared for the selection.
    selection_error : ndarray, shape (n_pool,)
        Error of every simulation of the pool for the selection criterion
        with ``n_select`` modes.
    next_value : int or None
        The simulation added next (the one with the largest
        ``selection_error`` of those not in the basis; ``None`` at the end).
    required : dict of {str: ndarray of int, shape (n_pool,)}
        Per criterion: modes of this basis each simulation needs (``-1``:
        not reached with the modes analysed).
    curves : dict of {str: ndarray, shape (n_pool, n_modes + 1)}
        Per criterion: error of every simulation versus the number of modes
        ``r = 0..n_modes`` of this basis (``nan`` where not analysed).
    weights : ndarray, shape (n_cases,)
        Weights ``w_c`` of the simulations in the pooled covariance of this
        basis, in the order of ``included`` (needed to rank the local
        singular values the way the global POD does).
    """
    added: int
    included: tuple[int, ...]
    n_modes: int
    n_modes_total: int
    pooled_tolerance: int | None
    n_select: int
    selection_error: np.ndarray
    next_value: int | None
    required: dict[str, np.ndarray]
    curves: dict[str, np.ndarray]
    weights: np.ndarray

    @property
    def n_cases(self) -> int:
        return len(self.included)


@dataclass(frozen=True, eq=False)
class ConvergenceResult:
    """Everything computed by :func:`run_convergence`.

    Attributes
    ----------
    parameter : str
    values : ndarray
        The pool: sweep values (ascending).
    criteria : tuple of CriterionInfo
    selection : str
        Key of the criterion that selected the simulations.
    local_required : dict of {str: ndarray of int, shape (n_pool,)}
        Per criterion: modes each simulation needs with its *own* POD
        (``r_i``; ``-1``: not reached).
    local_sigma : tuple of ndarray
        Singular values of each simulation's own POD (in the order of
        ``values``), the same normalisation as the pooled matrix before the
        case weights are applied.
    steps : tuple of ConvergenceStep
    report_ranks : tuple of int
        Numbers of modes at which the unseen errors are reported.
    missing : tuple of int
        Requested values without a data file.
    """
    parameter: str
    values: np.ndarray
    criteria: tuple[CriterionInfo, ...]
    selection: str
    local_required: dict[str, np.ndarray]
    local_sigma: tuple[np.ndarray, ...]
    steps: tuple[ConvergenceStep, ...]
    report_ranks: tuple[int, ...]
    missing: tuple[int, ...] = ()

    # The pool and the order of addition
    @property
    def n_pool(self) -> int:
        return len(self.values)

    @property
    def order(self) -> np.ndarray:
        """Sweep values in the order they entered the basis."""
        return values_array([s.added for s in self.steps])

    @property
    def n_cases(self) -> np.ndarray:
        """Simulations in the basis at every step."""
        return np.array([s.n_cases for s in self.steps], dtype=int)

    def criterion(self, key: str) -> CriterionInfo:
        for c in self.criteria:
            if c.key == key:
                return c
        raise KeyError(f"No criterion {repr(key)} (have "
                       f"{[c.key for c in self.criteria]}).")

    def included_mask(self, step: int) -> np.ndarray:
        """Which simulations of the pool are in the basis of ``step``."""
        return np.isin(self.values, self.steps[step].included)

    # Modes required
    def _reduce(self, per_step: Callable[[int], np.ndarray],
                reduce: Callable[[np.ndarray], int | float]) -> np.ndarray:
        """``reduce`` applied to the counts of every step; ``-1`` if any of
        the counts is ``-1`` (not reached)."""
        out = []
        for i in range(len(self.steps)):
            counts = per_step(i)
            # One simulation that never reaches the tolerance makes the
            # max / sum meaningless, so the whole step is "not reached".
            out.append(-1 if np.any(counts < 0) else int(reduce(counts)))
        return np.array(out, dtype=int)

    def basis_required(self, key: str) -> np.ndarray:
        """Per step: modes the basis needs for *every simulation it
        contains* (``-1``: not reached)."""
        return self._reduce(
            lambda i: self.steps[i].required[key][self.included_mask(i)],
            np.max)

    def pool_required(self, key: str) -> np.ndarray:
        """Per step: modes the basis needs for *every simulation of the
        pool*, seen or not (``-1``: not reached)."""
        return self._reduce(lambda i: self.steps[i].required[key], np.max)

    def local_max(self, key: str) -> np.ndarray:
        """Per step ``max_i r_i`` over the simulations in the basis: what
        it would need if they shared one subspace."""
        return self._reduce(
            lambda i: self.local_required[key][self.included_mask(i)],
            np.max)

    def _cap(self, counts: np.ndarray) -> np.ndarray:
        """``counts`` limited to the modes of the basis of each step (a
        basis cannot hold more); ``-1`` (not reached) stays."""
        n_modes = np.array([s.n_modes_total for s in self.steps])
        return np.where(counts >= 0, np.minimum(counts, n_modes), -1)

    def local_sum(self, key: str) -> np.ndarray:
        """Per step ``sum_i r_i`` over the simulations in the basis: the
        modes it would need if their subspaces were mutually orthogonal *and*
        every simulation's modes came in one block. Capped at the modes of
        the basis.

        This is not a strict upper bound: the pooled POD ranks the modes of
        all simulations by their singular values, so unimportant modes of
        one simulation can precede the needed modes of another. See
        :meth:`local_ranked` for the bound that accounts for that.
        """
        return self._cap(self._reduce(
            lambda i: self.local_required[key][self.included_mask(i)],
            np.sum))

    def local_ranked(self, key: str) -> np.ndarray:
        """Per step the modes the basis would need if the subspaces of the
        simulations in it were mutually orthogonal (the upper bound for
        orthogonal subspaces), capped at the modes of the basis.

        For orthogonal subspaces the pooled POD only merges the local ones:
        its eigenvalues are the local ones, ``w_i sigma_ik**2``, sorted in
        descending order (``w_i``: case weights of the pooled matrix).
        Simulation ``i`` needs its first ``r_i`` local modes, i.e. the global
        basis up to the rank of the weakest of them in the merged list; the
        basis has to serve all simulations, so the largest of these ranks is
        the number of modes (see :func:`merged_rank_bound`). It is at least
        ``sum_i r_i`` and larger as soon as an unneeded mode of one
        simulation outranks a needed one of another.

        Exact for centering ``"case"``, where the local fluctuations are the
        blocks of the pooled matrix; for other centerings an approximation.
        """
        index = {canonical_value(v): j for j, v in enumerate(self.values)}
        bounds = []
        for step in self.steps:
            pool = [index[v] for v in step.included]
            bounds.append(merged_rank_bound(
                [self.local_sigma[j] for j in pool], step.weights,
                self.local_required[key][pool]))
        return self._cap(np.array(bounds, dtype=int))

    def sharing_index(self, key: str) -> np.ndarray:
        """Per step where the basis lies between the two bounds,

        ``(sum_i r_i - N) / (sum_i r_i - max_i r_i)``

        with ``N`` the modes it needs for its own simulations (``sum_i r_i``
        as in :meth:`local_sum`, i.e. capped at the modes of the basis): 1
        means the
        simulations behave as if they shared one subspace, 0 as if they were
        orthogonal. ``nan`` where the bounds coincide (one simulation, or
        simulations with the same count) or a count is missing. Not limited
        to [0, 1]: the pooled POD is optimal for the pooled energy, not for
        every simulation, so it may need more than ``sum_i r_i`` or fewer
        than ``max_i r_i``.
        """
        n, hi, lo = (self.basis_required(key), self.local_sum(key),
                     self.local_max(key))
        index = np.full(len(n), np.nan)
        # Defined only where all three counts exist and the bounds differ
        # (otherwise the denominator is zero: nothing to interpolate).
        ok = (n >= 0) & (hi >= 0) & (hi > lo)
        index[ok] = (hi[ok] - n[ok]) / (hi[ok] - lo[ok])
        return index

    def first_complete_step(self, key: str) -> int | None:
        """First step at which the basis reaches the tolerance for the whole
        pool (``None``: never)."""
        hit = np.flatnonzero(self.pool_required(key) >= 0)
        return int(hit[0]) if hit.size else None

    # Errors
    def error_at(self, key: str, rank: int) -> np.ndarray:
        """``(n_steps, n_pool)`` error of every simulation with the leading
        ``rank`` modes of the basis of every step (clipped to the modes the
        basis has)."""
        # A basis has at most ``n_modes`` modes: asking for more gives the
        # error with all of them (the last column of the curve).
        return np.array([s.curves[key][:, min(rank, s.curves[key].shape[1]
                                              - 1)] for s in self.steps])

    def unseen_error(self, key: str, rank: int) -> np.ndarray:
        """Like :meth:`error_at`, ``nan`` for the simulations in the basis."""
        err = self.error_at(key, rank)
        # The members were used to build the basis, so their error says
        # nothing about unseen simulations: mask them out.
        for i in range(len(self.steps)):
            err[i, self.included_mask(i)] = np.nan
        return err


# =============================================================================
# The algorithm
# =============================================================================
def merged_rank_bound(sigmas: Sequence[np.ndarray],
                      weights: Sequence[float], counts: Sequence[int]) -> int:
    """Modes a pooled basis needs if the simulations' subspaces are
    mutually orthogonal.

    The eigenvalues of the pooled covariance ``sum_i w_i D_i D_i^T`` are then
    the local ones, ``w_i sigma_ik**2``. The basis orders them by size, and
    contains the first ``N`` of them. Simulation ``i`` is reproduced as well
    as by its own POD once all of its first ``counts[i]`` modes are in, so
    ``N`` has to reach the rank of the weakest of them in the merged list;
    the largest such rank over all simulations is returned.

    Parameters
    ----------
    sigmas : sequence of ndarray
        Singular values of the local POD of every simulation (descending).
    weights : sequence of float
        Their weights ``w_i`` in the pooled covariance.
    counts : sequence of int
        Modes ``r_i`` each simulation needs with its own POD (``-1``: never
        reached).

    Returns
    -------
    int
        ``-1`` if a count is ``-1``, else the number of modes (0 if no
        simulation needs a mode). Equal eigenvalues count as ahead of each
        other, so the result is the largest the ordering can make it.
    """
    counts = np.asarray(counts, dtype=int)
    if np.any(counts < 0):
        return -1
    # Eigenvalues of every simulation in the normalisation of the pooled
    # matrix, and all of them in one list: the global spectrum.
    eigenvalues = [w * np.asarray(sig, dtype=float) ** 2
                   for w, sig in zip(weights, sigmas)]
    merged = np.concatenate(eigenvalues)
    worst = 0
    for eig, r in zip(eigenvalues, counts):
        if r == 0:
            continue                  # needs nothing but the mean field
        # The weakest mode simulation i needs, and its rank in the merged
        # list: how many eigenvalues are at least as large (the relative
        # tolerance keeps round-off from splitting equal eigenvalues).
        weakest = eig[min(r, len(eig)) - 1]
        worst = max(worst, int(np.count_nonzero(
            merged >= weakest * (1 - 1e-9))))
    return worst


def _required(items: Sequence, spec: CriterionSpec) -> np.ndarray:
    counts = [spec.count(item) for item in items]
    # ``None`` (tolerance not reached with the modes analysed, or not
    # analysed) becomes -1 so the counts fit in an integer array.
    return np.array([-1 if n is None else n for n in counts], dtype=int)


def _stack(curves: Sequence[np.ndarray | None]) -> np.ndarray:
    """``(n, longest)`` array of the curves, ``nan`` where one is missing or
    shorter."""
    # Energy-injection curves can be shorter than force curves if
    # ``energy_max_modes`` limits them: pad with nan up to the longest.
    length = max((len(c) for c in curves if c is not None), default=1)
    out = np.full((len(curves), length), np.nan)
    for i, c in enumerate(curves):
        if c is not None:
            out[i, :len(c)] = c
    return out


def _selection_rank(config: ConvergenceConfig, required: np.ndarray,
                    members: Sequence[int], n_modes: int) -> int:
    """Modes at which the pool is compared for the selection."""
    if config.n_modes_select is not None:
        return config.n_modes_select
    # Adaptive rank: the largest count among the simulations the basis
    # already contains. If one of them does not reach the tolerance at all,
    # compare with every mode there is.
    needed = required[list(members)]
    return n_modes if np.any(needed < 0) else int(needed.max())


def _next_case(error: np.ndarray, members: Sequence[int]) -> int | None:
    """Index of the simulation outside ``members`` with the largest error
    (the lowest index among equals)."""
    rest = [i for i in range(len(error)) if i not in members]
    if not rest:
        return None
    # Key: (error, -index). The largest error wins. On a tie the lowest index
    # does, so the order is reproducible. A nan error never wins.
    return max(rest, key=lambda i: (np.nan_to_num(error[i], nan=-np.inf), -i))


def default_report_ranks(n_required: int) -> tuple[int, ...]:
    """A quarter, half and all of ``n_required`` modes (distinct, >= 1)."""
    n = max(1, int(n_required))
    # ``-(-n // 4)`` is ceil(n / 4); the set drops duplicates for small n.
    return tuple(sorted({max(1, -(-n // 4)), max(1, -(-n // 2)), n}))


def _select_criteria(local, config: ConvergenceConfig
                     ) -> tuple[CriterionSpec, ...]:
    # ``local`` is any one local POD: it tells which analyses exist.
    specs = criterion_specs(local.force, local.energy,
                            config.pod.energy_comparison_metrics)
    # The fallback criterion of an old result (99 % of the energy) has no
    # error curve; the convergence analysis needs curves, so drop it.
    specs = tuple(s for s in specs if s.curve(local) is not None)
    if not specs:
        raise ValueError(
            "The convergence analysis needs the force-error analysis (force_"
            "error_metrics) or the energy-injection analysis of the "
            "simulations; both are switched off.")
    return specs


def run_convergence(cases: Sequence[CaseSnapshots], config: ConvergenceConfig,
                    missing: Sequence[int] = ()) -> ConvergenceResult:
    """Build the global basis simulation by simulation, worst first.

    Parameters
    ----------
    cases : sequence of CaseSnapshots
        The pool, see :func:`viv_rom.gpod.snapshots.load_snapshots`.
    config : ConvergenceConfig
    missing : sequence of int
        Requested values that had no file (only recorded in the result).

    Returns
    -------
    ConvergenceResult
        One :class:`ConvergenceStep` per simulation in the order in which it
        entered the basis. The last step (all simulations, unless
        ``max_cases`` stops earlier) is the ordinary global basis.
    """
    # 1. The pool
    # Work in ascending sweep order; every per-case array below (required,
    # curves, selection_error, ...) is indexed in this order, and ``members``
    # holds indices into it.
    cases = sorted(cases, key=lambda c: c.value)
    values = values_array([c.value for c in cases])
    if len(np.unique(values)) != len(values):
        raise ValueError(f"Duplicate sweep values in the pool: "
                         f"{values.tolist()}.")
    pod = config.pod
    # What is evaluated for each simulation at each step (force and
    # energy-injection errors; no phases).
    options = _diagnostics(config)

    # 2. Reference: every simulation on its own
    # The POD of simulation i alone gives r_i, the modes it needs for each
    # criterion. They are the two bounds of the analysis (max r_i: shared
    # subspace, sum r_i: orthogonal subspaces) and do not change while the
    # basis grows, so they are computed once.
    logger.info("Local PODs of the %d simulations of the pool ...", len(cases))
    local = [local_reference(c, options.energy, options.force)
             for c in cases]
    # The criteria that are evaluated at every step (all analysed ones).
    specs = _select_criteria(local[0], config)
    keys = [s.key for s in specs]
    # The one criterion that decides who is added next: the configured one,
    # else the first force criterion (else the first criterion there is).
    selection = config.selection or next(
        (s.key for s in specs if s.quantity == "force"), keys[0])
    if selection not in keys:
        raise ValueError(f"Unknown selection criterion {selection!r} (use "
                         f"one of {keys}).")
    local_required = {s.key: _required(local, s) for s in specs}
    # Singular values of the local PODs: they let the result rank the local
    # modes the way the pooled POD would if the subspaces were orthogonal
    # (ConvergenceResult.local_ranked).
    local_sigma = tuple(np.asarray(l.pod.sigma) for l in local)

    # 3. The first simulation
    # "Difficulty" = modes a simulation needs on its own for the selection
    # criterion (a huge number if it never reaches the tolerance), which the
    # "most_demanding" rule maximises; the other rules ignore it.
    # Note: if the tolerance is never reached, then local_required is -1
    difficulty = np.where(local_required[selection] < 0, np.iinfo(int).max,
                          local_required[selection])
    first = START_RULES.get(config.start)(values, difficulty,
                                          config.start_value)
    # The basis may hold at most this many simulations.
    max_cases = min(config.max_cases or len(cases), len(cases))

    # 4. The greedy loop
    # ``members``: indices of the simulations in the basis, in the order they
    # were added. One pass of the loop is one step of the result.
    members = [first]
    n_modes_total = cases[first].field.shape[0]
    steps: list[ConvergenceStep] = []
    while True:
        # (a) Fit the global basis to the current members only. The weights
        # and the centering are those of the ordinary global POD, so with all
        # simulations the basis is the usual one.
        training = [cases[i] for i in members]
        basis = fit_global_basis(training, centering=pod.centering,
                                 weighting=pod.weighting,
                                 n_modes_keep=config.n_modes_kept)

        # (b) Project *every* simulation of the pool onto it, members and
        # not-yet-added ones alike, and analyse the reconstruction with the
        # same force and energy-injection analyses as the local PODs.
        projections = [project(c, basis, options) for c in cases]

        # (c) Keep only what the result needs from the projections: the
        # modes each simulation needs per criterion, and its error curve
        # versus the number of modes. The projections themselves (raw
        # fields, coefficients) are large, so they are dropped.
        required = {s.key: _required(projections, s) for s in specs}
        curves = {s.key: _stack([s.curve(p) for p in projections])
                  for s in specs}
        del projections

        # (d) Selection. Compare the whole pool at one number of modes
        # ``rank`` (fixed, or what the members need) using the selection
        # criterion; ``curves[...][:, r]`` is the error with the first r
        # modes. The rank cannot exceed what the curve holds.
        rank = _selection_rank(config, required[selection], members,
                               basis.n_modes)
        rank = min(rank, curves[selection].shape[1] - 1)
        error = curves[selection][:, rank]
        # The next simulation is the worst-reproduced one that is not in the
        # basis yet; none if the pool is exhausted or ``max_cases`` is met.
        nxt = _next_case(error, members) if len(members) < max_cases \
            else None

        # (e) Record this step: who was added, who is in the basis, and all
        # per-simulation numbers of the pool, for the report and the figures.
        steps.append(ConvergenceStep(
            added=canonical_value(values[members[-1]]),
            included=tuple(canonical_value(values[i]) for i in members),
            n_modes=basis.n_modes, n_modes_total=n_modes_total,
            pooled_tolerance=basis.modes_for_energy(1.0 - pod.force_tolerance),
            n_select=rank, selection_error=error,
            next_value=None if nxt is None else canonical_value(values[nxt]),
            required=required, curves=curves, weights=basis.weights))
        # Progress line: modes needed by the members and by the whole pool
        # for the selection criterion (- = not reached).
        logger.info("  %2d simulation(s) in the basis (added %s = %s): "
                    "%s modes for its members, %s for the pool%s",
                    len(members), pod.parameter, steps[-1].added,
                    _show(_members_max(required[selection], members)),
                    _show(_pool_max(required[selection])),
                    "" if nxt is None else f"; next: {values[nxt]:g}")
        if nxt is None:
            break
        members.append(nxt)

    #  5. The result
    # The ranks of the unseen-error report are only a placeholder here: the
    # default depends on the final basis, so they are resolved afterwards.
    result = ConvergenceResult(
        parameter=pod.parameter, values=values,
        criteria=tuple(CriterionInfo(s.key, s.quantity, s.label,
                                     s.tolerance) for s in specs),
        selection=selection, local_required=local_required,
        local_sigma=local_sigma, steps=tuple(steps), report_ranks=(1,),
        missing=tuple(int(m) for m in missing))
    return _with_ranks(result, config)


def _with_ranks(result: ConvergenceResult, config: ConvergenceConfig
                ) -> ConvergenceResult:
    """``result`` with the ranks of the unseen-error report resolved."""
    if config.report_ranks is not None:
        ranks = config.report_ranks
    else:
        # Default: a quarter, half and all of the modes the final basis
        # needs for its simulations (all modes if it never reaches it).
        final = result.basis_required(result.selection)[-1]
        ranks = default_report_ranks(final if final > 0
                                     else result.steps[-1].n_modes)
    return dataclasses.replace(result, report_ranks=ranks)


def _diagnostics(config: ConvergenceConfig) -> DiagnosticsOptions:
    """What is evaluated for every simulation at every step: the force and
    energy-injection errors (no phases, no local reference)."""
    options = DiagnosticsOptions.from_config(config.pod, local=False)
    # The energy-injection analysis costs time per mode: analyse no more
    # modes than the basis keeps (nor more than ``energy_max_modes``).
    if options.energy is not None and config.n_modes_kept is not None:
        energy = dataclasses.replace(
            options.energy,
            max_modes=min(config.n_modes_kept,
                          options.energy.max_modes or config.n_modes_kept))
        options = dataclasses.replace(options, energy=energy)
    # Phases and the local reference are not needed per step (the local PODs
    # are computed once in ``run_convergence``).
    return dataclasses.replace(options, phases=None, local_reference=False)


def _members_max(required: np.ndarray, members: Sequence[int]) -> int:
    needed = required[list(members)]
    return -1 if np.any(needed < 0) else int(needed.max())


def _pool_max(required: np.ndarray) -> int:
    return -1 if np.any(required < 0) else int(required.max())


def _show(n: int) -> str:
    return "-" if n < 0 else str(n)
