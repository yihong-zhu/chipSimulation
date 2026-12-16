# Check: the first 11 values should match the C++ POD output
#   11822.4 2658.38 1302.8 632.04 317.546 174.555 81.3055 39.3811 17.7974 10.3897 5.3471

import os
import numpy as np
import matplotlib.pyplot as plt

nx, ny = 2002, 202          # grid points incl. ghost cells, must match include/params.h
threshold = 1 - 1e-7        # energy criterion used in run_rom.cpp
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "..", "data", "FOM")

steps = np.loadtxt(os.path.join(data_dir, "snapshot_times.txt"), usecols=0).astype(int)

# Snapshot matrix X (N x ns). Row-major reshape to (ny, nx) because i is the fastest index
# on disk; raveling the interior gives the same ordering (i-1) + (j-1)(nx-2) as the C++ code.
N = (nx - 2) * (ny - 2)
X = np.empty((N, len(steps)))
for n, step in enumerate(steps):
    u = np.fromfile(os.path.join(data_dir, f"snapshot_{step:07d}.bin")).reshape(ny, nx)
    X[:, n] = u[1:-1, 1:-1].ravel()
print(f"loaded {len(steps)} snapshots, N = {N}")

X -= X.mean(axis=1, keepdims=True)
sigma = np.linalg.svd(X, compute_uv=False)

energy = np.cumsum(sigma**2) / np.sum(sigma**2)
r = np.searchsorted(energy, threshold) + 1      # smallest r with energy[r-1] >= threshold
print(f"r = {r}")
print("first 11 singular values:", np.array2string(sigma[:11], precision=6))

plt.figure(figsize=(6, 4))
ax = plt.gca()
# Plot singular values
plt.plot(range(1, len(sigma) + 1), energy, marker='o', linestyle='-', color='b')
ax.axvline(r+0.5, color='0.4', ls='--', lw=1.0)
plt.yscale('log')  # Use logarithmic scale for better visualization
plt.xscale('log')
plt.xlabel('POD Mode Index')
plt.ylabel('Cumulative Energy of Singular Values')
# Add grid and legend
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.savefig('singular_values_plot.png', bbox_inches='tight', dpi=450)
