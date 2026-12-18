from pathlib import Path

import numpy as np

from viv_rom.pod.config import PODConfig
from viv_rom.spectral.config import SpectralConfig
from viv_rom.pod.pipeline import run as run_pod
from viv_rom.spectral.pipeline import run as run_spectral
from viv_rom.io.cfd.cfd_reader import HyReader
from viv_rom.io.results.export import save_result, load_result



# =============================================================================
# User configuration
# =============================================================================
DATA_DIR = Path("./data/p85i50_a1p00_usweep")  # folder with the .1HY files
AMPLITUDE = 1.0  # forced-motion amplitude
PITCH = 85  # pitch angle [deg]
INCLINATION = 50  # inclination angle [deg]
WIND_SPEED = 8  # free-stream wind speed [m/s]

Y_ROOT = 2.8  # drop stations with y < Y_ROOT [m] (None keeps all)
N_LAST = None  # Number of rows to retain after n_skip (None keeps all)
N_SKIP_CYCLES = 2  # Full motion cycles to skip instead of N_SKIP rows
F_FORCING = 0.67  # Motion frequency [Hz] (needed for N_SKIP_CYCLES, WHOLE_CYCLES)
WHOLE_CYCLES = True  # Crop to a whole number of motion cycles (the config default)
FIELD = "combined"

# Load some data (to test)
reader = HyReader(DATA_DIR)
force_field_file = reader.retrieve_force_field(
    amplitude=AMPLITUDE, pitch=PITCH,
    inclination=INCLINATION, wind_speed=WIND_SPEED,
    n_last=N_LAST, y_root=Y_ROOT,
    n_skip_cycles=N_SKIP_CYCLES, f_forcing=F_FORCING,
    whole_cycles=WHOLE_CYCLES)

# dy = np.diff(data.data.y)
# dy_unique = np.unique(np.round(dy, 3))
# print(f"N_unique: {len(dy_unique)}")

# =============================================================================
# Run Spectral Analysis
# =============================================================================

# config = SpectralConfig(amplitude=1, pitch=PITCH, inclination=INCLINATION,
#                         wind_speed=WIND_SPEED, data_dir=DATA_DIR,
#                         field="both")
# spectral_res = run_spectral(config=config)

# =============================================================================
# Run POD
# =============================================================================

config = PODConfig(amplitude=1, pitch=PITCH, inclination=INCLINATION,
                   wind_speed=WIND_SPEED, data_dir=DATA_DIR,
                   y_root=Y_ROOT, n_skip_cycles=N_SKIP_CYCLES, n_last=N_LAST,
                   whole_cycles=WHOLE_CYCLES, f_forcing=F_FORCING, field=FIELD)
pod_res = run_pod(config=config)

exp_path = Path(__file__).parent / "copy.npz"
save_result(pod_res, config, exp_path,
            include_raw=False)

pod_res_loaded = load_result(exp_path)
print("")
