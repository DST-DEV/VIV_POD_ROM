"""How much fluctuation-strength variation remains after normalizing by U^2?

For each simulation in the wind speed sweep:
    s_k = ||X'_k||_F / sqrt(N_t)   (X' = mean-removed snapshot matrix)
If forces scale with U^2, s_k / U^2 is constant over the sweep. The spread of
s_k / U^2 is the residual fluctuation that a normalization by s_k would still
remove, and the fitted exponent n in s ~ U^n shows how far the U^2 law is off.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from viv_rom.io.cfd.cfd_reader import HyReader
from viv_rom.domain.data import ForceFieldFile
from viv_rom.domain.motion import FIRST_EDGEWISE_MODE


DATA_DIR = Path(__file__).parent.parent / "data" / "p85i50_a1p00_usweep"
AMPLITUDE = 1.0
PITCH = 85
INCLINATION = 50
WIND_SPEEDS = np.arange(8, 23, 1)  # [m/s] adjust to the simulated speeds

F_FORCING = .67

Y_ROOT = 2.8
N_SKIP = 400
N_LAST = None



def load_snapshot_matrix(reader: HyReader, wind_speed: float) -> np.ndarray:
    ffile: ForceFieldFile = reader.retrieve_force_field(
        amplitude=AMPLITUDE, pitch=PITCH,
        inclination=INCLINATION, wind_speed=wind_speed,
        n_skip=N_SKIP, n_last=N_LAST, y_root=Y_ROOT)
    return np.vstack([ffile.data.Fx, ffile.data.Fz])  # (stations*2, N_t)


def fluctuation_strength(X: np.ndarray) -> float:
    """RMS of the mean-removed matrix: ||X'||_F / sqrt(N_t)."""
    Xp = X - X.mean(axis=1, keepdims=True)
    return np.linalg.norm(Xp) / np.sqrt(X.shape[1])


def energy_injection(reader):
    omega = 2*np.pi*F_FORCING
    vx, vz = None, None
    energy = []
    for wind_speed in WIND_SPEEDS:
        file = reader.retrieve_force_field(
                amplitude=AMPLITUDE, pitch=PITCH,
                inclination=INCLINATION, wind_speed=wind_speed,
                n_skip=N_SKIP, n_last=N_LAST, y_root=Y_ROOT)

        if vx is None:
            vx = FIRST_EDGEWISE_MODE.velocity("x", y=file.data.y, t=file.data.t,
                                              amplitude=AMPLITUDE,
                                              omega=omega)
        if vz is None:
            vz = FIRST_EDGEWISE_MODE.velocity("z", y=file.data.y, t=file.data.t,
                                              amplitude=AMPLITUDE,
                                              omega=omega)
        energy.append(np.trapezoid(np.trapezoid(
            file.data.Fx*vx + file.data.Fz*vz,
            file.data.t, axis=1),
            file.data.y))
    return energy


reader = HyReader(data_dir=DATA_DIR)
U = np.asarray(WIND_SPEEDS, dtype=float)
s = np.array([fluctuation_strength(load_snapshot_matrix(reader, u)) for u in U])

# Normalization by U^2, expressed relative to the sweep mean
s_norm = s / U**2
rel = s_norm / s_norm.mean()

# Fitted exponent s ~ U^n (n = 2 means the U^2 scaling is perfect)
n_fit, _ = np.polyfit(np.log(U), np.log(s), 1)

energy = energy_injection(reader)

print(f"{'U [m/s]':>8} {'s [N/m]':>12} {'s/U^2':>12} {'s/U^2 rel.':>11}")
for ui, si, sni, ri in zip(U, s, s_norm, rel):
    print(f"{ui:8.1f} {si:12.4e} {sni:12.4e} {ri:11.3f}")
print(f"\nResidual spread of s/U^2: std/mean = {rel.std():.1%}, "
      f"peak-to-peak = {rel.max() - rel.min():.1%} of mean")
print(f"Fitted exponent n in s ~ U^n: {n_fit:.2f} (U^2 scaling -> 2.00)")

print(f"{'U [m/s]':>8} {'E [J]':>11} ")
for ui, ei in zip(U, energy):
    print(f"{ui:8.1f} {ei:11.1f}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].loglog(U, s, "o-", label="s")
ax[0].loglog(U, s[0] * (U / U[0])**2, "k--", label=r"$\propto U^2$")
ax[0].set(xlabel="U [m/s]", ylabel="fluctuation strength s", title="Raw")
ax[0].legend()
ax[1].plot(U, rel, "o-")
ax[1].axhline(1.0, color="k", ls="--", lw=0.8)
ax[1].set(xlabel="U [m/s]", ylabel=r"$(s/U^2)\,/\,\mathrm{mean}$",
          title="After U$^2$ normalization")
fig.tight_layout()


fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(WIND_SPEEDS, energy)
ax.set(xlabel="U [m/s]", ylabel=r"E", title="Energy injection")
fig.tight_layout()
plt.show()
