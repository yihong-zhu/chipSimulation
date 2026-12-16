import os
import numpy as np

nx, ny = 2002, 202          # grid points incl. ghost cells, must match include/params.h
threshold = 1 - 1e-7        # energy criterion used in run_rom.cpp
current_dir = os.path.dirname(os.path.abspath(__file__))
useGPU = True
print(f"Checking ROM results for {'GPU' if useGPU else 'CPU'} implementation...")

fom_data_dir = os.path.join(current_dir, "..", "data", "FOM")
rom_data_dir = os.path.join(current_dir, "..", "data", "ROM", "GPU" if useGPU else "CPU")

steps = np.loadtxt(os.path.join(fom_data_dir, "snapshot_times.txt"), usecols=0).astype(int)

# Snapshot matrices X (N x ns), interior cells only, ordering (i-1) + (j-1)(nx-2) as in the C++ code.
# FOM files hold the full grid incl. ghost cells: row-major reshape to (ny, nx) because i is the
# fastest index on disk, then strip the ghosts. ROM files already hold only the interior (uref + V q).
N = (nx - 2) * (ny - 2)
X_fom = np.empty((N, len(steps)))
X_rom = np.empty((N, len(steps)))
for n, step in enumerate(steps):
    u_fom = np.fromfile(os.path.join(fom_data_dir, f"snapshot_{step:07d}.bin")).reshape(ny, nx)
    X_fom[:, n] = u_fom[1:-1, 1:-1].ravel()
    X_rom[:, n] = np.fromfile(os.path.join(rom_data_dir, f"snapshot_{step:07d}.bin"))

print(f"loaded {len(steps)} snapshots, N = {N}")

# Relative L2 error of the ROM at each saved FOM time
rel_err = np.linalg.norm(X_fom - X_rom, axis=0) / np.linalg.norm(X_fom, axis=0)
print(f"max |u_fom - u_rom|: {np.max(np.abs(X_fom - X_rom)):.6e} K")
print(f"relative L2 error: max {rel_err.max():.3e} (step {steps[rel_err.argmax()]}), final {rel_err[-1]:.3e}")
