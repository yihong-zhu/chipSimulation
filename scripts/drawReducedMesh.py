# ECSW reduced mesh on the 2D heat-conduction strip. Level 0: sampled cells (xi > 0), where residuals
# are evaluated and weighted, colored by xi. Level 1: their extra stencil neighbours (green), whose states
# and alpha(u) are also reconstructed every step to evaluate the level 0 fluxes.
# Data: data/ROM/GPU/reduced_mesh.bin, written by saveReducedMesh (include/IoData.h) in run_rom.cpp.
# Layout: nSample (int32), nMesh (int32), sampledCells_neighbors (nMesh int32, sampled cells
# first, global interior index k = (i-1) + (j-1)(nx-2)), xi of the sampled cells (nSample float64).

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle

nx, ny = 2002, 202            # grid points incl. ghost cells, must match include/params.h
L, H = 1.0, 0.1             # domain size (m)
script_dir = os.path.dirname(os.path.abspath(__file__))
mesh_file = os.path.join(script_dir, "..", "data", "ROM", "GPU", "reduced_mesh.bin")

with open(mesh_file, "rb") as f:
    nSample, nMesh = np.fromfile(f, dtype=np.int32, count=2)
    cells = np.fromfile(f, dtype=np.int32, count=nMesh)   # sampled cells first, then neighbours
    xi_s = np.fromfile(f, dtype=np.float64, count=nSample)

nI, nJ = nx - 2, ny - 2     # interior cells in x and y
N = nI * nJ
i = cells % nI              # 0-based interior indices
j = cells // nI
print(f"sampled cells (level 0): {nSample} of N = {N} ({100 * nSample / N:.2f}%), with neighbours (level 1): {nMesh}")
print(f"xi: min {xi_s.min():.3e}, max {xi_s.max():.3e}, sum {xi_s.sum():.4e}")

# Cell maps of shape (nJ, nI), NaN = cell not drawn (left transparent)
xi_map = np.full((nJ, nI), np.nan)
xi_map[j[:nSample], i[:nSample]] = xi_s
neighbor_map = np.full((nJ, nI), np.nan)
neighbor_map[j[nSample:], i[nSample:]] = 1.0

x_edges = np.linspace(0, L, nI + 1)
y_edges = np.linspace(0, H, nJ + 1)

fig, ax = plt.subplots(figsize=(10, 2.4), layout="constrained")
# log scale: ECSW weights can span several decades
# inferno cut at 85%: its near-white top end would make the largest-weight cells vanish on white
cmap = ListedColormap(plt.get_cmap("inferno")(np.linspace(0, 0.85, 256)))
im = ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(xi_map), cmap=cmap,
                   norm=LogNorm(vmin=xi_s.min(), vmax=xi_s.max()))
ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(neighbor_map), cmap=ListedColormap(["tab:green"]))
ax.add_patch(Rectangle((0, 0), L, H, fill=False, edgecolor="k", lw=0.8))
# horizontal colorbar under the strip (as in vis.py); a vertical one would be much taller than the 10:1 axes
cbar = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.5, aspect=40, pad=0.05)
cbar.set_label(r"ECSW Weight $\xi_e$")
ax.set_aspect("equal")
ax.set_xlim(0, L)
ax.set_ylim(0, H)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$", rotation=0)
# legend above the strip instead of a title; "outside" makes constrained layout reserve room for it
handles = [Patch(facecolor=cmap(0.6), label=f"Level 0: {nSample} sampled cells (colored by $\\xi_e$)"),
           Patch(facecolor="tab:green", label=f"Level 1: + {nMesh - nSample} stencil neighbors = {nMesh} of {N} cells")]
fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)

out_file = os.path.join(script_dir, "ReducedMesh.png")
plt.savefig(out_file, bbox_inches="tight", dpi=600)  # cells are ~2.7 px wide at 600 dpi; zoom in to see them
print(f"Saved {out_file}")
