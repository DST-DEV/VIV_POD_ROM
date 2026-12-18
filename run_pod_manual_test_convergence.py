from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from viv_rom.pod.config import PODConfig
from viv_rom.pod.pipeline import analyse as analyse_pod
from viv_rom.loading import load_case



# =============================================================================
# User configuration
# =============================================================================
DATA_DIR = Path("./data/p85i50_a1p00_usweep")  # folder containing the *.1HY files
PITCH = 85
INCLINATION = 50
WIND_SPEEDS = (9, 22)
FIELD = "combined"
N_SKIP = 400
NORMALIZATION = ("dynamic_pressure",)
ENERGY_TOLERANCE = .03
FORCE_TOLERANCE = .03

N_MODES_SHOW = 30

# =============================================================================
# Run POD
# =============================================================================
pod_res = []
fluc_energy = []
for ws in WIND_SPEEDS:
    config = PODConfig(amplitude=1, pitch=PITCH, inclination=INCLINATION,
                       wind_speed=ws, data_dir=DATA_DIR,
                       field=FIELD, normalization=NORMALIZATION,
                       energy_tolerance=ENERGY_TOLERANCE,
                       force_tolerance=FORCE_TOLERANCE,
                       n_skip=N_SKIP)
    res = analyse_pod(config=config, loader=load_case)
    pod_res.append(res)
    d = res.preprocessing.forward(res.field)
    fluc_energy.append(np.sum(np.diag(d @ d.T)))

print("Fluctuation energy:")
for ws, fluc_energy_i in zip(WIND_SPEEDS, fluc_energy):
    print(f"{ws:2g}: {fluc_energy_i:.0f}")
print("\n" + "-"*20 + "\n")

sing_vals = np.hstack([np.sort(res.pod.sigma) for res in pod_res])
sing_val_ws = np.hstack([np.full_like(res.pod.sigma, ws)
                         for ws, res in zip(WIND_SPEEDS, pod_res)])
global_idx = np.argsort(sing_vals)
global_mode_ownership = sing_val_ws[global_idx]

n_modes = len(sing_vals)/2
for i, (idx, owner) in enumerate(zip(global_idx, global_mode_ownership)):
    print(f"Global rank: {i+1:3g} | "
        #   f"Global idx: {idx+1:3g} | "
          f"Local rank: {idx % n_modes + 1:3g} | "
          f"Wind speed: {owner:3g} | ")

fig, ax = plt.subplots()
for ws, res in zip(WIND_SPEEDS, pod_res):
    line = ax.plot(np.arange(1, N_MODES_SHOW + 1), res.pod.sigma[:N_MODES_SHOW],
                   label=f"{ws} m/s")
    line_color = line[0].get_color()
    sigma_n_required = res.pod.sigma[res.n_required]
    ax.plot([0, res.n_required + 1], [sigma_n_required,]*2,
            ls="--", c=line_color)
    ax.plot([res.n_required + 1,]*2, [0, sigma_n_required],
            ls="--", c=line_color)
ax.grid()
ax.legend()
ax.set_xlabel("Mode")
ax.set_ylabel("Singular values")
plt.show()
fig.savefig(Path.cwd() / "results" / DATA_DIR.name / "pod_convergence"
            / "sigma_comparison.svg")
