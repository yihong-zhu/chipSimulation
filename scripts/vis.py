"""Animate snapshots from the 2D nonlinear heat solver as a GIF."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LogNorm, Normalize

# Grid and domain: must match the solver
nx, ny = 2002, 202          # grid points including ghost cells
L, H = 1.0, 0.1             # domain size (m)
data_dir = "../data/FOM"
out_file = "heat.gif"

# Color scale, fixed across all frames:
#   "linear": T from its global min to max (about 300 K to 400 K)
#   "log":    excess temperature T - 300 K on a log scale, so the late,
#             nearly uniform frames still show visible structure
color_scale = "log"

# Saved steps and their physical times, written by the solver
steps, times = np.loadtxt(f"{data_dir}/snapshot_times.txt", unpack=True)
steps = steps.astype(int)

# The solver saves every step early on, so the first frames are nearly identical.
# Keep a frame only if its time is at least 5% past the last kept frame.
keep = [0, 1]
for k in range(2, len(times)):
    if times[k] >= 1.05 * times[keep[-1]]:
        keep.append(k)
steps, times = steps[keep], times[keep]

# Load each frame and drop the ghost cells.
# Shape is (ny, nx) because i is the fastest-varying index in memory.
frames = [
    np.fromfile(f"{data_dir}/snapshot_{s:07d}.bin").reshape(ny, nx)[1:-1, 1:-1]
    for s in steps
]
print(f"Loaded {len(frames)} frames, t = {times[0]:.3g} s to {times[-1]:.3g} s")

if color_scale == "log":
    T_ref = 300.0
    floor = 0.1                                            # K; log scale needs positive values
    frames = [np.maximum(f - T_ref, floor) for f in frames]
    norm = LogNorm(vmin=floor, vmax=100.0)
    cbar_label = r"$T - 300$ (K)"
else:
    norm = Normalize(vmin=min(f.min() for f in frames), vmax=max(f.max() for f in frames))
    cbar_label = r"$T$ (K)"

# Figure: wide strip with a horizontal colorbar underneath
fig, ax = plt.subplots(figsize=(10, 2.6), layout="constrained")
im = ax.imshow(frames[0], origin="lower", extent=[0, L, 0, H], cmap="inferno", norm=norm)
cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.15, pad=0.15)
cbar.set_label(cbar_label)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$", rotation=0)
title = ax.set_title(f"Time = {times[0]:.3g} s")


def update(k):
    im.set_data(frames[k])                  # color limits stay fixed
    title.set_text(f"Time = {times[k]:.3g} s")
    return [im, title]


anim = FuncAnimation(fig, update, frames=len(frames), interval=50)
anim.save(out_file, writer="pillow", fps=20, dpi=150)   # lower dpi for a smaller file
print(f"Saved {out_file}")