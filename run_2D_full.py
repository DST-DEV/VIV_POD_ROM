from pathlib import Path
import re
import time

from viv_rom.pod.config import PODConfig
from viv_rom.spectral.config import SpectralConfig
from viv_rom.pod.pipeline import run as run_pod
from viv_rom.spectral.pipeline import run as run_spectral


# =============================================================================
# User configuration
# =============================================================================
DATA_DIR = Path(__file__).parent / "data" / "a0p50_u18p00"  # folder containing the *.1HY files
DO_SPECTRAL = True
DO_POD = True
OVERWRITE_EXISTING = False

FIELD_POD = "combined"
FIELD_SPECTRAL = "both"
FRAME_SPECTRAL = "motion"
NORMALIZATION = "work"

FILE_PATTERN = re.compile(
    r"p(?P<pitch>[-+]?\d*\.?\d+)i(?P<inclination>[-+]?\d*\.?\d+)"
    r"a(?P<amplitude>[-+]?\d*\.?\d+)u(?P<speed>[-+]?\d*\.?\d+)\.1HY$",
    re.IGNORECASE
)

OUTPUT_DIR_BASE = Path(__file__).parent / "results" / DATA_DIR.stem

# =============================================================================
# Iterate over all files in the data directory
# =============================================================================
if not (DO_POD or DO_SPECTRAL):
    quit()  # Early exit

for file in DATA_DIR.iterdir():
    match = FILE_PATTERN.match(file.name)

    if match:
        # Extract case parameters
        pitch = float(match.group("pitch"))
        inclination = float(match.group("inclination"))
        amplitude = float(match.group("amplitude"))
        wind_speed = float(match.group("speed"))

        output_dir_case = OUTPUT_DIR_BASE / f"p{pitch:.2f}_i{inclination:.2f}"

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
                                        )
                spectral_res = run_spectral(config=config,
                                            output_dir=output_dir_spectral)
            else:
                print("Skipping existing spectral analysis in: "
                      f"{output_dir_spectral.relative_to(OUTPUT_DIR_BASE)}")

        # Run POD
        if DO_POD:
            output_dir_pod = output_dir_case / "pod"
            if NORMALIZATION is not None:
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
                                       )
                pod_res = run_pod(pod_config, output_dir=output_dir_pod)
                print(f"Case {file.name} took {time.perf_counter() - s} s")
            else:
                print(f"Skipping existing pod analysis in: "
                      f"{output_dir_pod.relative_to(OUTPUT_DIR_BASE)}")
    else:
        print(f"Skipping unrecognized filename: {file.name}")
