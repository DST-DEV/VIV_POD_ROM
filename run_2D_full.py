import os

# Each worker process should use a single BLAS/OpenMP thread. Otherwise N
# processes x M threads oversubscribe the CPU and the speed-up disappears.
# This must be set BEFORE numpy/scipy are imported (workers inherit it).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
# Avoid GUI backends in worker processes (plots are only saved to disk)
os.environ.setdefault("MPLBACKEND", "Agg")

from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

from viv_rom.pod.config import PODConfig  # noqa: E402
from viv_rom.spectral.config import SpectralConfig  # noqa: E402
from viv_rom.pod.pipeline import run as run_pod  # noqa: E402
from viv_rom.spectral.pipeline import run as run_spectral  # noqa: E402


# =============================================================================
# User configuration
# =============================================================================
DATA_DIR = Path(__file__).parent / "data" / "a0p50_u18p00"
DO_SPECTRAL = True
DO_POD = True
OVERWRITE_EXISTING = False

FIELD_POD = "combined"
FIELD_SPECTRAL = "both"
FRAME_SPECTRAL = "motion"
NORMALIZATION = "work"

DT = .006  # [s] Time step of the simulations
F_FORCING = .67  # [Hz] Forcing frequency
N_SKIP_PERIODS = 2  # How many periods to skip at the beginning of each file

# Number of parallel worker processes (None -> all cores but one)
N_WORKERS = None

PER_PERIOD = 1/(DT*F_FORCING)
N_SKIP = int(np.floor(N_SKIP_PERIODS * PER_PERIOD))  # Time steps to skip

FILE_PATTERN = re.compile(
    r"p(?P<pitch>[-+]?\d*\.?\d+)i(?P<inclination>[-+]?\d*\.?\d+)"
    r"a(?P<amplitude>[-+]?\d*\.?\d+)u(?P<speed>[-+]?\d*\.?\d+)\.1HY$",
    re.IGNORECASE
)

OUTPUT_DIR_BASE = Path(__file__).parent / "results" / DATA_DIR.stem


# =============================================================================
# Single-case worker (runs in a separate process)
# =============================================================================
def process_case(file_name, pitch, inclination, amplitude, wind_speed):
    """Run spectral analysis and POD for one case. Returns log messages."""
    log = []
    output_dir_case = OUTPUT_DIR_BASE / (f"p{amplitude:.1f}_p{pitch:.2f}"
                                         f"_i{inclination:.2f}"
                                         f"_u{wind_speed:.2f}")

    # Run spectral analysis
    if DO_SPECTRAL:
        output_dir_spectral = output_dir_case / "spectral" / FRAME_SPECTRAL

        if not output_dir_spectral.is_dir() or OVERWRITE_EXISTING:
            config = SpectralConfig(data_dir=DATA_DIR,
                                    amplitude=amplitude,
                                    pitch=pitch,
                                    inclination=inclination,
                                    wind_speed=wind_speed,
                                    field=FIELD_SPECTRAL,
                                    frame=FRAME_SPECTRAL,
                                    do_frequency_sweep=False,
                                    n_skip=N_SKIP,
                                    )
            run_spectral(config=config, output_dir=output_dir_spectral)
        else:
            log.append("Skipping existing spectral analysis in: "
                       f"{output_dir_spectral.relative_to(OUTPUT_DIR_BASE)}")

    # Run POD
    if DO_POD:
        output_dir_pod = output_dir_case / "pod"
        if NORMALIZATION is None or NORMALIZATION == "" or NORMALIZATION == ():
            normalization = ()
            output_dir_pod /= "no_norm"
        else:
            if isinstance(NORMALIZATION, str):
                normalization = (NORMALIZATION,)
            elif isinstance(NORMALIZATION, (tuple, list)):
                normalization = tuple(NORMALIZATION)

            normalization_names = [norm if isinstance(norm, str)
                                   else norm.name
                                   for norm in normalization]
            output_dir_pod /= f"norm_{'__'.join(normalization_names)}"

        if not output_dir_pod.is_dir() or OVERWRITE_EXISTING:
            s = time.perf_counter()
            pod_config = PODConfig(data_dir=DATA_DIR,
                                   amplitude=amplitude,
                                   pitch=pitch,
                                   inclination=inclination,
                                   wind_speed=wind_speed,
                                   field=FIELD_POD,
                                   normalization=normalization,
                                   n_skip=N_SKIP,
                                   )
            run_pod(pod_config, output_dir=output_dir_pod)
            log.append(f"Case {file_name} took "
                       f"{time.perf_counter() - s:.1f} s")
        else:
            log.append("Skipping existing pod analysis in: "
                       f"{output_dir_pod.relative_to(OUTPUT_DIR_BASE)}")

    return log


# =============================================================================
# Main
# =============================================================================
def main():
    if not (DO_POD or DO_SPECTRAL):
        return  # Early exit

    # Collect all cases
    cases = []
    for file in sorted(DATA_DIR.iterdir()):
        match = FILE_PATTERN.match(file.name)
        if match:
            cases.append((file.name,
                          float(match.group("pitch")),
                          float(match.group("inclination")),
                          float(match.group("amplitude")),
                          float(match.group("speed"))))
        else:
            print(f"Skipping unrecognized filename: {file.name}")

    if not cases:
        print("No matching cases found.")
        return

    n_workers = N_WORKERS or max(1, (os.cpu_count() or 2) - 1)
    n_workers = min(n_workers, len(cases))
    print(f"Processing {len(cases)} cases with {n_workers} worker processes")

    t0 = time.perf_counter()
    failures = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(process_case, *case): case[0] for case in cases}
        for i, future in enumerate(as_completed(futures), start=1):
            name = futures[future]
            try:
                for line in future.result():
                    print(line)
                print(f"[{i}/{len(cases)}] done: {name}")
            except Exception:
                failures.append(name)
                print(f"[{i}/{len(cases)}] FAILED: {name}")
                traceback.print_exc()

    print(f"\nFinished in {time.perf_counter() - t0:.1f} s "
          f"({len(failures)} failed)")
    if failures:
        print("Failed cases:")
        for name in failures:
            print(f"  {name}")


if __name__ == "__main__":  # required for multiprocessing on Windows/macOS
    main()
