# 2D Finite Volume Nonlinear Heat Equation Solver and ROM
This project implements a 2D finite volume solver for the heat equation using both CPU and GPU. The solver uses forward Euler in time and central difference in space.
Hyperreduced ROM is implemented using ECSW on both CPU and GPU.

![FOM temperature field](scripts/heat.gif)

## Build and Run
On Sherlock, load the modules and build all three executables:

```bash
source env.sh     # cuda/12.4.0, gcc/12.4.0, eigen/3.4.0
make -j 4         # run_fom_gpu, run_fom_cpu, run_rom
mkdir -p data/FOM data/ROM/CPU data/ROM/GPU
```

Run the FOM to generate the snapshots, then the ROM, then compare them:

```bash
./run_fom_gpu                                     # FOM on the GPU, can write snapshots to data/FOM/ if SAVESNAPSHOT is set to true in run_fom_gpu.cu
./run_fom_cpu                                     # FOM on the CPU, timing only

./run_rom gpu                                     # POD, ECSW training and HPROM on the GPU
OMP_PROC_BIND=close OMP_PLACES=cores ./run_rom    # same on the CPU

python scripts/checkROM.py                        # HPROM vs FOM error
```

The simulation parameters (`nx`, `ny`, `maxSteps`, `saveRatio`, `ecsw_tol`) are set in `include/params.h`, and snapshot output is switched on and off with `SAVESNAPSHOT` at the top of `run_fom_gpu.cu` and `run_rom.cpp`. The grid size `nx, ny` is also hard-coded in the Python scripts and must match `params.h`.

## Full-Order Model (FOM)

### PDE Setup
The heat equation in 2D is given by

$$\frac{\partial u}{\partial t} = \nabla \cdot (\alpha(u) \nabla u)$$

where $\alpha(u)$ is the thermal diffusivity that may depend on $u$. Define the flux term as $F = \alpha(u) \nabla u$.

Discretize the spatial domain into cells of size $\Delta x \times \Delta y$, and let $u_{i,j}^{n}$ denote the temperature at grid point $(i,j)$ at time step $n$. Each flux divergence term $\nabla \cdot F$ can be approximated using central difference over its own cell:

$${(\nabla \cdot F)}_{ij} \approx \frac{F_{i+1/2,j} - F_{i-1/2,j}}{\Delta x} + \frac{F_{i,j+1/2} - F_{i,j-1/2}}{\Delta y}$$

where

$$F_{i+1/2, j} = \alpha_{i+1/2, j} \frac{u_{i+1,j} - u_{i,j}}{\Delta x}, \qquad F_{i-1/2, j} = \alpha_{i-1/2, j} \frac{u_{i,j} - u_{i-1,j}}{\Delta x}$$

$$F_{i, j+1/2} = \alpha_{i, j+1/2} \frac{u_{i,j+1} - u_{i,j}}{\Delta y}, \qquad F_{i, j-1/2} = \alpha_{i, j-1/2} \frac{u_{i,j} - u_{i,j-1}}{\Delta y}$$

Since $\alpha$ is only known at the node points, we approximate the values at the cell faces using the average of the two neighboring nodes:

$$\alpha_{i+1/2, j} = \frac{\alpha_{i,j} + \alpha_{i+1,j}}{2}, \qquad \alpha_{i-1/2, j} = \frac{\alpha_{i-1,j} + \alpha_{i,j}}{2}$$

$$\alpha_{i, j+1/2} = \frac{\alpha_{i,j} + \alpha_{i,j+1}}{2}, \qquad \alpha_{i, j-1/2} = \frac{\alpha_{i,j-1} + \alpha_{i,j}}{2}$$

Finally, the discretization of the heat equation using finite differences leads to the following update rule:

$$\frac{u_{i,j}^{n+1} - u_{i,j}^{n}}{\Delta t} = \frac{1}{\Delta x} \left[ F_{i+1/2,j}^n - F_{i-1/2,j}^n \right] + \frac{1}{\Delta y} \left[ F_{i,j+1/2}^n - F_{i,j-1/2}^n \right]$$

$$\frac{u_{i,j}^{n+1} - u_{i,j}^{n}}{\Delta t} = \frac{1}{\Delta x^2} \left[ \alpha_{i+1/2,j}^n (u_{i+1,j}^{n} - u_{i,j}^{n}) - \alpha_{i-1/2,j}^n (u_{i,j}^{n} - u_{i-1,j}^{n}) \right] + \frac{1}{\Delta y^2} \left[ \alpha_{i,j+1/2}^n (u_{i,j+1}^{n} - u_{i,j}^{n}) - \alpha_{i,j-1/2}^n (u_{i,j}^{n} - u_{i,j-1}^{n}) \right]$$

$$u_{i,j}^{n+1} = u_{i,j}^{n} + \frac{\Delta t}{\Delta x^2} \left[ \alpha_{i+1/2,j}^n (u_{i+1,j}^{n} - u_{i,j}^{n}) - \alpha_{i-1/2,j}^n (u_{i,j}^{n} - u_{i-1,j}^{n}) \right] + \frac{\Delta t}{\Delta y^2} \left[ \alpha_{i,j+1/2}^n (u_{i,j+1}^{n} - u_{i,j}^{n}) - \alpha_{i,j-1/2}^n (u_{i,j}^{n} - u_{i,j-1}^{n}) \right]$$

For demonstration purposes, we assume the material is silicon, which has a thermal diffusivity of approximately $8.8 \times 10^{-5} \text{ m}^2/\text{s}$ at room temperature. We assume a power law for the thermal diffusivity as a function of temperature:

$$\alpha(u) = \alpha_{300} \left( \frac{300}{u} \right)^{4/3}$$

where $\alpha_{300} = 8.8 \times 10^{-5} \text{ m}^2/\text{s}$ is the thermal diffusivity at 300 K. The 4/3 power law comes from Selberherr's model for silicon.
For numerical efficiency, the $(300/u)^{4/3}$ is computed using `cbrt(300/u)` raised to the fourth power, which is faster than using `pow(300.0/u, 4.0/3.0)`.

The time step $\Delta t$ is chosen based on the stability condition for the explicit scheme (using Von Neumann stability analysis):

$$\Delta t \leq \frac{1}{2\alpha_\text{max}} \left(\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}\right)^{-1}$$

where $\alpha_{\text{max}}$ is the maximum thermal diffusivity in the domain.

Let us assume a rectangular domain of size $L \times H$. The initial condition is a Gaussian distribution centered in the middle of the domain:

$$u(x,y,0) = 300 + 100 \exp\left(-\frac{(x-L/2)^2 + (y-H/2)^2}{2\sigma^2}\right)$$

where $\sigma$ controls the width of the Gaussian.

The boundary conditions are insulated (Neumann), $\partial u / \partial n = 0$. In discretized form, this means that the temperature at the boundary nodes is equal to the temperature at the adjacent interior nodes:

$$u_{0,j} = u_{1,j} \qquad u_{N_x-1,j} = u_{N_x-2,j} \qquad u_{i,0} = u_{i,1} \qquad u_{i,N_y-1} = u_{i,N_y-2}$$

### Convergence Criteria
In theory, the steady state solution is a constant temperature field

$$u_\infty=\frac{\sum_\text{interior} u_{ij}^{(0)}}{(N_x-2)(N_y-2)}$$

because the energy is equally distributed across the domain. Therefore, the simulation is considered converged when the deviation from the steady state solution is less than a specified relative tolerance, $|u - u_\infty| < \text{tol} \cdot |u_0 - u_\infty|$.

## Reduced-Order Model (ROM)

### POD-Galerkin ROM
A Galerkin ROM is constructed from the Proper Orthogonal Decomposition (POD) modes of the FOM solutions. Using an energy threshold of $1-10^{-7}$, the basis size is $r = 11$. The ROM is solved using the same forward Euler and finite-volume discretization as the FOM.

Let $V\in\mathbb{R}^{N\times r}$ denote the POD basis. We choose an affine approximation for the solution, $u\approx u_\mathrm{ref} + Vq$. The projected equation is

$$\frac{d(u_\mathrm{ref} + Vq)}{dt} = \nabla \cdot (\alpha(u_\mathrm{ref} + Vq) \nabla (u_\mathrm{ref} + Vq))$$

$$\frac{dq}{dt} = V^\top \nabla \cdot (\alpha(u_\mathrm{ref} + Vq) \nabla (u_\mathrm{ref} + Vq))$$

Using the same finite-volume formulation as the FOM, we have the update rule

$$q^{n+1} = q^n + V^\top R(u_\mathrm{ref} + Vq^n)$$

where

$$R(u^n) = \frac{\Delta t}{\Delta x^2} \left[ \alpha_{i+1/2, j}(u_{i+1,j}^n - u_{i,j}^n) - \alpha_{i-1/2, j}(u_{i,j}^n - u_{i-1,j}^n) \right] + \frac{\Delta t}{\Delta y^2} \left[ \alpha_{i, j+1/2}(u_{i,j+1}^n - u_{i,j}^n) - \alpha_{i, j-1/2}(u_{i,j}^n - u_{i,j-1}^n) \right]$$

Clearly, although we have reduced the number of unknowns to only $r$, we still need to compute the nonlinear fluxes on the full grid. This is a common problem in nonlinear ROMs, and can be addressed with hyper-reduction techniques such as ECSW.

### Hyper-Reduction with ECSW
Energy-Conserving Sampling and Weighting (ECSW) [Farhat et al., 2015] removes the full-grid cost from the ROM. DEIM-type methods first approximate $R$ and then project it. ECSW instead approximates the projected residual $V^\top R$ directly, as a weighted sum over a small subset of cells.

Each cell's residual $R_e$ depends only on its 5-point stencil, so the projected residual is a sum of per-cell contributions:

$$V^\top R(u) = \sum_{e=1}^{N} V_e^\top R_e(u)$$

where $e$ indexes cell $(i,j)$ and $V_e \in \mathbb{R}^{1\times r}$ is the corresponding row of $V$. ECSW keeps only a subset of cells $\tilde{E}$ and gives each one a positive weight:

$$V^\top R(u) \approx \sum_{e\in\tilde{E}} \xi_e\, V_e^\top R_e(u), \qquad \xi_e > 0$$

In structural mechanics, where ECSW was introduced, each entry of $V^\top R$ is the virtual work of the internal forces along one basis vector, a sum of element contributions. Here the analogous quantity is the projection of each cell's residual onto the basis vectors. ECSW approximates this cell-by-cell sum with a sparse set of positive weights, much like a quadrature rule, so every retained cell contributes with the same sign as in the full sum.

#### Offline training
The weights are trained on $n_s$ snapshots $q^{(k)} = V^\top(u^{(k)} - u_\mathrm{ref})$ taken from the FOM. For each cell and snapshot, compute the contribution

$$c_e^{(k)} = V_e^\top R_e\left(u_\mathrm{ref} + Vq^{(k)}\right) \in \mathbb{R}^{r}$$

and stack these contributions into a matrix $C \in \mathbb{R}^{r n_s \times N}$. Column $e$ of $C$ holds all snapshots for cell $e$. The exact projection corresponds to setting every weight to 1, which gives the target $d = C\mathbf{1}$. The weights then solve

$$\min_{\xi}\ \lVert\xi\rVert_0 \quad \text{s.t.} \quad \lVert C\xi - d\rVert_2 \le \varepsilon\,\lVert d\rVert_2, \qquad \xi \ge 0$$

This problem is NP-hard. In practice it is solved approximately with a sparse non-negative least-squares (NNLS) solver: a Lawson–Hanson active-set method that adds cells greedily and stops as soon as the tolerance $\varepsilon$ is met.

The NNLS solver is adapted from [eigen3-nnls](https://github.com/hmatuschek/eigen3-nnls/blob/master/src/nnls.h) and called from `trainECSW()` in `src/ecsw.cpp`.
It is modified to stop once $\lVert C\xi - d\rVert_2 \le \varepsilon \lVert d\rVert_2$ is reached, and to evaluate the gradient as $C^\top(d - C\xi)$ with two matrix-vector products instead of forming $C^\top C$ ($N\times N$), so the storage is a single copy of $C$.

#### Online evaluation
To evaluate $R_e$ at a sampled cell, we also need its four neighbors, because the face diffusivities $\alpha_{i\pm\frac12,j}$ and $\alpha_{i,j\pm\frac12}$ depend on them. The *reduced mesh* is therefore the set of sampled cells plus their stencil neighbors. Let $V_s$ and $u_{\mathrm{ref},s}$ be the rows of $V$ and $u_\mathrm{ref}$ on this reduced mesh. Each time step then consists of three operations:

1. Reconstruct the state on the reduced mesh only: $u_s = u_{\mathrm{ref},s} + V_s q^n$.
2. Evaluate the nonlinear residual $R_e(u_s)$ at the sampled cells.
3. Update the reduced coordinates: $q^{n+1} = q^n + \sum_{e\in\tilde{E}} \xi_e V_e^\top R_e(u_s)$.

The weighted operator $[\xi_e V_e^\top]_{e\in\tilde{E}}$ is precomputed offline. The online cost per step is therefore $\mathcal{O}(\lvert\tilde{E}\rvert\, r)$ rather than $\mathcal{O}(N r)$, and it no longer depends on the size of the full grid.

## Results

### Hardware
The GPU used here is a quarter of an NVIDIA A30 GPU, with 14 SM instead of 56 SM on the full card. The GPU has roughly 6GB of memory and 233 GB/s memory bandwidth.

<details>
<summary><code>nvidia-smi</code> output</summary>

```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.163.01             Driver Version: 550.163.01     CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA A30                     On  |   00000000:8A:00.0 Off |                   On |
| N/A   28C    P0             28W /  165W |      51MiB /  24576MiB |     N/A      Default |
|                                         |                        |              Enabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| MIG devices:                                                                            |
+------------------+----------------------------------+-----------+-----------------------+
| GPU  GI  CI  MIG |                     Memory-Usage |        Vol|      Shared           |
|      ID  ID  Dev |                       BAR1-Usage | SM     Unc| CE ENC DEC OFA JPG    |
|                  |                                  |        ECC|                       |
|==================+==================================+===========+=======================|
|  0    3   0   0  |              13MiB /  5952MiB    | 14      0 |  1   0    1    0    0 |
|                  |                 0MiB /  8191MiB  |           |                       |
+------------------+----------------------------------+-----------+-----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

</details>

The CPU used here has 24 cores with a base frequency of 2.3 GHz.
The CPU version of the code is written with OpenMP for parallelization.

<details>
<summary><code>lscpu</code> output</summary>

```
Architecture:          x86_64
CPU op-mode(s):        32-bit, 64-bit
Byte Order:            Little Endian
CPU(s):                24
On-line CPU(s) list:   0-23
Thread(s) per core:    1
Core(s) per socket:    12
Socket(s):             2
NUMA node(s):          2
Vendor ID:             GenuineIntel
CPU family:            6
Model:                 85
Model name:            Intel(R) Xeon(R) Gold 5118 CPU @ 2.30GHz
Stepping:              4
CPU MHz:               2743.743
CPU max MHz:           3200.0000
CPU min MHz:           1000.0000
BogoMIPS:              4600.00
Virtualization:        VT-x
L1d cache:             32K
L1i cache:             32K
L2 cache:              1024K
L3 cache:              16896K
NUMA node0 CPU(s):     0,2,4,6,8,10,12,14,16,18,20,22
NUMA node1 CPU(s):     1,3,5,7,9,11,13,15,17,19,21,23
Flags:                 fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc art arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc aperfmperf eagerfpu pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid dca sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm 3dnowprefetch epb cat_l3 cdp_l3 invpcid_single intel_ppin ssbd mba ibrs ibpb stibp tpr_shadow vnmi flexpriority ept vpid fsgsbase tsc_adjust bmi1 hle avx2 smep bmi2 erms invpcid rtm cqm mpx rdt_a avx512f avx512dq rdseed adx smap clflushopt clwb intel_pt avx512cd avx512bw avx512vl xsaveopt xsavec xgetbv1 cqm_llc cqm_occup_llc cqm_mbm_total cqm_mbm_local dtherm ida arat pln pts pku ospke md_clear spec_ctrl intel_stibp flush_l1d arch_capabilities
```

</details>

#### Peak memory bandwidth and FP64 throughput
The theoretical peak bandwidth of each device follows from its memory bus width and transfer rate, and the peak FP64 throughput from its number of FP64 units and clock rate:

| Device | Memory | Peak bandwidth | Peak FP64 throughput |
|:-------|:-------|:---------------|:---------------------|
| Full A30 | HBM2, 3072-bit bus, 1215 MHz, double data rate | $\frac{3072}{8}\ \text{bytes} \times 2 \times 1215\ \text{MHz} \approx 933\ \text{GB/s}$ | $56 \text{ SMs} \times 32 \text{ FP64 units} \times 2\ \text{flops} \times 1.44\ \text{GHz} \approx 5.2\ \text{TFLOPS}$ |
| 1/4 A30 (MIG slice used here) | 1 of 4 memory slices | $933 / 4 \approx 233\ \text{GB/s}$ | $14 \text{ SMs} \times 32 \text{ FP64 units} \times 2\ \text{flops} \times 1.44\ \text{GHz} \approx 1.3\ \text{TFLOPS}$ |
| 2 $\times$ Xeon Gold 5118 | DDR4-2400, 6 channels per socket, 8 bytes per transfer | $2 \text{ sockets}\times 6 \text{ DDR4 channels} \times 8\ \text{bytes} \times 2400\ \text{MT/s} \approx 230\ \text{GB/s}$ | $2 \text{ sockets} \times 12 \text{ cores} \times 16\ \text{flops/cycle} \times 2.3\ \text{GHz} \approx 0.88\ \text{TFLOPS}$ |

Both devices transfer at about 2400 MT/s (million transfers per second); the difference is the bus width, i.e. the number of bits moved per transfer. The full A30 has a 3072-bit bus, 4 times wider than the 768 bits of the CPU node (2 sockets $\times$ 6 channels $\times$ 64 bits). The MIG slice gets a quarter of the GPU memory controllers, effectively a 768-bit bus, so the GPU slice and the CPU node have nearly the same peak memory bandwidth. The CPU figure assumes all six channels per socket are populated at DDR4-2400, the maximum supported by the Xeon Gold 5118. Sustained bandwidth on both devices is lower than these peaks.

For FP64 throughput, each GPU FP64 unit and each CPU AVX-512 fused multiply-add counts as 2 flops; a Xeon Gold 5118 core has one AVX-512 FMA unit, which works on 8 doubles at once, so 16 flops per cycle. The FP64 tensor cores of the A30 double its throughput for matrix-matrix products in libraries such as cuSOLVER, while the CPU clock drops below 2.3 GHz under sustained AVX-512 load on all cores. The two devices are thus of the same order in compute and nearly identical in memory bandwidth, so the comparison is roughly matched in hardware.

### FOM: CPU vs GPU
|         Mesh size        |   Steps   | CPU wall clock (s) | CPU per step ($\mu\text{s}$) | GPU wall clock (s) | GPU per step ($\mu\text{s}$) |   Speedup    | GPU BW, GB/s (% of peak) |
|:------------------------:|:---------:|:------------------:|:----------------------------:|:------------------:|:----------------------------:|:------------:|:------------------------:|
|     $252 \times 27$      |  38,573   |        1.90        |             49.4             |       0.314        |             8.13             | $6.1\times$  |         34 (14%)         |
|     $502 \times 52$      |  153,976  |        17.4        |             113              |        1.64        |             10.6             | $10.6\times$ |         98 (42%)         |
|    $1002 \times 102$     |  614,946  |       171.7        |             279              |        12.3        |             20.1             | $13.9\times$ |        204 (87%)         |
|    $2002 \times 202$     | 2,458,825 |      2,288.8       |             931              |       215.1        |             87.5             | $10.6\times$ |        185 (79%)         |

CPU: 24 cores with OpenMP. GPU: 1/4 MIG slice of an NVIDIA A30. Both codes run to the same convergence threshold ($\max |u - u_\infty| < 10^{-4} \times \text{initial deviation}$), which takes $\approx 1400$ s of simulated time on every grid.
The timing includes the boundary-condition kernel, so these numbers understate the bandwidth achieved by the main compute kernels.

![CPU vs GPU FOM wall-clock time](scripts/performance_comparison.png)

#### Effective GPU memory bandwidth
Effective GPU memory bandwidth is calculated as follows. Each time step runs two kernels over the full grid; the ghost-cell kernel only writes the edges and is neglected. Assuming neighbor reads are served from cache, each grid point moves:

| Kernel               | Reads       | Writes         | Bytes per point |
|:---------------------|:------------|:---------------|:---------------:|
| `computeAlphaMatrix` | $u$         | $\alpha$       |       16        |
| `timeStepping`       | $u, \alpha$ | $u_\text{new}$ |       24        |
| **Total**            |             |                |     **40**      |

With $N$ grid points (including ghost cells), each step moves $40N$ bytes, so

$$\text{effective bandwidth} = \frac{40\ \text{bytes} \times N}{\text{time per step}}$$

### HPROM
The ROM with ECSW hyper-reduction is referred to as the hyper-reduced projection-based ROM (HPROM). All results are on the $2002 \times 202$ grid ($N = 400{,}000$ interior cells) with $m = 157$ FOM snapshots, POD energy threshold $1-10^{-7}$ and ECSW tolerance $\varepsilon = 10^{-4}$. The hardware is the same as for the FOM.

The POD computation is performed on the snapshot matrix $S$ of size $N \times m$.
Here $N=2000\times 200$ because we are only training on the interior points and $m=157$ because we sampled the solution more finely at the start and more coarsely at the end. This is justified since the solution changes rapidly at the start and slowly at the end.

The cumulative energy of the singular values determines the basis size $r$ (dashed line):

![Cumulative singular value energy](scripts/singular_values_plot.png)

| Quantity                                                        | Value                |
|:----------------------------------------------------------------|:---------------------|
| POD basis size $r$                                              | 11                   |
| ECSW training matrix $C$ ($r m \times N$)                       | 5.53 GB              |
| Sampled cells $\lvert\tilde{E}\rvert$ (level 0)                 | 41                   |
| Reduced mesh, sampled cells + stencil neighbors (level 1)       | 199 of 400,000       |
| ECSW residual $\lVert C\xi - d\rVert_2 / \lVert d\rVert_2$      | $6.45 \times 10^{-5}$  |

The CPU and GPU training give the same reduced mesh size and ECSW residual.

![Reduced mesh](scripts/ReducedMesh.png)

| Stage                                   | CPU (s)  | GPU (s) | Speedup      |
|:----------------------------------------|:--------:|:-------:|:------------:|
| FOM time stepping (2,458,825 steps)     | 2,288.8  | 215.1   | $10.6\times$ |
| POD                                     | 20.59    | 1.02    | $20.1\times$ |
| ECSW NNLS solve                         | 3.13     | 1.87    | $1.7\times$  |
| HPROM time stepping (2,458,825 steps)    | 14.74    | 4.95    | $3.0\times$  |
| **HPROM vs FOM time stepping speedup**   | $155\times$  | $43\times$ |              |

The POD and NNLS times are the mean of three runs; the HPROM times are from a single run. The CPU runs use 24 threads with `OMP_PROC_BIND=close OMP_PLACES=cores`. The NNLS time is the solver only and excludes copying $C$ to the GPU. The HPROM time excludes writing snapshots to disk.

The accuracy of the HPROM is measured by the relative error $\lVert u_\text{FOM} - u_\text{HPROM}\rVert_2 / \lVert u_\text{FOM}\rVert_2$ at each saved FOM snapshot (`scripts/checkROM.py`):

| Max relative error    | Final relative error  | Max pointwise error (K) |
|:---------------------:|:---------------------:|:-----------------------:|
| $5.09 \times 10^{-4}$ | $2.62 \times 10^{-4}$ |          0.239          |

The CPU and GPU HPROMs give the same errors.

## Conclusion
The benefit of GPU acceleration depends less on problem size than on how much computation is done per byte of data and how much independent work is available. The FOM and the POD offer both: many grid points or snapshot entries can be processed at once, and the SVD performs many operations on each entry it loads, so the GPU gives large speedups. 

The ECSW NNLS solve involves an equally large matrix, but each iteration reads the whole matrix to perform only a few operations per entry, and the iterations must run one after another. It is therefore limited by memory bandwidth, and since the GPU slice used here has a memory bandwidth similar to the CPU node's, the speedup is modest. 

The HPROM time stepping is the opposite case: hyper-reduction leaves so little work per step that the GPU cannot be filled, and its performance hinges on removing overheads such as per-step kernel launches, which we did by running the whole time loop in a single fused kernel.

Overall, the GPU and the ROM are complementary. The GPU accelerates the expensive offline stages (generating FOM snapshots, the POD, and ECSW training), while hyper-reduction makes the online cost independent of the full grid size, which gives the largest speedup of all over the FOM.

## References
- C. Farhat, T. Chapman and P. Avery, "Structure-preserving, stability, and accuracy properties of the energy-conserving sampling and weighting method for the hyper reduction of nonlinear finite element dynamic models", *International Journal for Numerical Methods in Engineering*, 102:1077–1110, 2015. [doi:10.1002/nme.4820](https://doi.org/10.1002/nme.4820)
- C. L. Lawson and R. J. Hanson, *Solving Least Squares Problems*, Prentice-Hall, 1974.
- H. Matuschek, eigen3-nnls, https://github.com/hmatuschek/eigen3-nnls
