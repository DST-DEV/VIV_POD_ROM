import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.animation import FuncAnimation

f = .67
omega = 2 * np.pi * f
T = 1/f
t = np.linspace(0, T, 1001)

n_space = 100
a_cos = np.cos(np.linspace(0,  2 * np.pi, n_space)) * np.linspace(1, 3, n_space)
a_sin = np.cos(np.linspace(0,  2 * np.pi, n_space) + np.pi/2)
# a_cos = np.ones(n_space)
# a_sin = np.ones(n_space)*2

x = np.arange(n_space)
y1 = np.atleast_2d(a_cos).T * np.cos(omega*t)
y2 = np.atleast_2d(a_sin).T * np.sin(omega*t)
y = y1 + y2
y_list = [y1, y2, y]

lines = []
fig_anim, ax = plt.subplots(figsize=(10, 5))
lines.append(ax.plot(x, y1[:, 0], color="b", ls="--", alpha=.8, label="cos"))
lines.append(ax.plot(x, y2[:, 0], color="r", ls="--", alpha=.8, label="sin"))
lines.append(ax.plot(x, y[:, 0], color="k", ls="-", alpha=.8, label="comb"))
title = ax.set_title("")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_ylim([np.min(y_list), np.max(y_list)])


def update(frame):
    for k in range(3):
        lines[k][0].set_data(x, y_list[k][:, frame])

    # Time of the first case is shown (cases are stepped frame by frame)
    title.set_text(f"t = {t[frame]:.2f} s")

    artists = [ln for comp in lines for ln in comp]
    return (*artists, title)


ani = FuncAnimation(
    fig_anim,
    update,
    frames=len(t),
    interval=1,
    blit=True
)

plt.show()
