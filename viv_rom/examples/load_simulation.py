from pathlib import Path

from viv_rom.io.cfd.cfd_reader import HyReader
from viv_rom.domain.data import ForceFieldFile


DATA_DIR = Path("./data/p85i50_a1p00_usweep")  # folder with the .1HY files
AMPLITUDE = 1.0  # forced-motion amplitude
PITCH = 85  # pitch angle [deg]
INCLINATION = 50  # inclination angle [deg]
WIND_SPEED = 8  # free-stream wind speed [m/s]

Y_ROOT = 2.8  # drop stations with y < Y_ROOT [m] (None keeps all)
Y_TIP = 98.9  # drop stations with y > Y_TIP [m] (None keeps all)
N_SKIP = 0  # Time steps to skip from the beginning of the simulation
N_LAST = None  # Number of rows to retain after n_skip (None keeps all)
N_SKIP_CYCLES = None  # Full motion cycles to skip instead of N_SKIP rows
F_FORCING = 0.67  # Motion frequency [Hz] (needed for N_SKIP_CYCLES, WHOLE_CYCLES)
WHOLE_CYCLES = True  # Crop to a whole number of motion cycles (the config default)


reader = HyReader(data_dir=DATA_DIR)
force_field_file: ForceFieldFile = reader.retrieve_force_field(
        amplitude=AMPLITUDE, pitch=PITCH,
        inclination=INCLINATION, wind_speed=WIND_SPEED,
        n_skip=N_SKIP, n_last=N_LAST, y_root=Y_ROOT, y_tip=Y_TIP,
        n_skip_cycles=N_SKIP_CYCLES, f_forcing=F_FORCING,
        whole_cycles=WHOLE_CYCLES)

pass
