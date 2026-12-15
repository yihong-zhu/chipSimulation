# 2D Finite Difference Heat Equation Solver
This project implements a 2D finite difference solver for the heat equation using both CPU and GPU. The solver uses forward Euler in time and central difference in space. 

# PDE Setup
The heat equation in 2D is given by:
$$ \frac{\partial u}{\partial t} = \nabla \cdot (\alpha(u) \nabla u) $$
where $\alpha(u)$ is the thermal diffusivity that may depend on $u$. Define the flux term as:
$$ F = \alpha(u) \nabla u $$
Discretize the spatial domain into cells of size $\Delta x \times \Delta y$, and let $u_{i,j}^{n}$ denote the temperature at grid point $(i,j)$ at time step $n$. Each flux divergence term $\nabla \cdot F$ can be approximated using central difference over its own cell:
$${(\nabla \cdot F)}_{ij} \approx \frac{F_{i+1/2,j} - F_{i-1/2,j}}{\Delta x} + \frac{F_{i,j+1/2} - F_{i,j-1/2}}{\Delta y}$$
where
$$\begin{align*}
F_{i+1/2, j} = \alpha_{i+1/2, j} \frac{u_{i+1,j} - u_{i,j}}{\Delta x} \\
F_{i-1/2, j} = \alpha_{i-1/2, j} \frac{u_{i,j} - u_{i-1,j}}{\Delta x} \\
F_{i, j+1/2} = \alpha_{i, j+1/2} \frac{u_{i,j+1} - u_{i,j}}{\Delta y} \\
F_{i, j-1/2} = \alpha_{i, j-1/2} \frac{u_{i,j} - u_{i,j-1}}{\Delta y}
\end{align*}$$
Since $\alpha$ is only known at the node points, we approximate the values at the cell faces using the average of the two neighboring nodes
$$\alpha_{i+1/2, j} = \frac{\alpha_{i,j} + \alpha_{i+1,j}}{2}$$
$$\alpha_{i-1/2, j} = \frac{\alpha_{i-1,j} + \alpha_{i,j}}{2}$$
$$\alpha_{i, j+1/2} = \frac{\alpha_{i,j} + \alpha_{i,j+1}}{2}$$
$$\alpha_{i, j-1/2} = \frac{\alpha_{i,j-1} + \alpha_{i,j}}{2}$$

Finally, the discretization of the heat equation using finite differences leads to the following update rule:
$$ \begin{align*}
\frac{u_{i,j}^{n+1} - u_{i,j}^{n}}{\Delta t} &= \frac{1}{\Delta x} \left[ F_{i+1/2,j}^n - F_{i-1/2,j}^n \right] + \frac{1}{\Delta y} \left[ F_{i,j+1/2}^n - F_{i,j-1/2}^n \right] \\
\frac{u_{i,j}^{n+1} - u_{i,j}^{n}}{\Delta t} &= \frac{1}{\Delta x^2} \left[ \alpha_{i+1/2,j}^n (u_{i+1,j}^{n} - u_{i,j}^{n}) - \alpha_{i-1/2,j}^n (u_{i,j}^{n} - u_{i-1,j}^{n}) \right] + \frac{1}{\Delta y^2} \left[ \alpha_{i,j+1/2}^n (u_{i,j+1}^{n} - u_{i,j}^{n}) - \alpha_{i,j-1/2}^n (u_{i,j}^{n} - u_{i,j-1}^{n}) \right] \\
u_{i,j}^{n+1} &= u_{i,j}^{n} + \frac{\Delta t}{\Delta x^2} \left[ \alpha_{i+1/2,j}^n (u_{i+1,j}^{n} - u_{i,j}^{n}) - \alpha_{i-1/2,j}^n (u_{i,j}^{n} - u_{i-1,j}^{n}) \right] + \frac{\Delta t}{\Delta y^2} \left[ \alpha_{i,j+1/2}^n (u_{i,j+1}^{n} - u_{i,j}^{n}) - \alpha_{i,j-1/2}^n (u_{i,j}^{n} - u_{i,j-1}^{n}) \right]
\end{align*} $$

For demonstration purposes, we will assume the material is silicon, which has a thermal diffusivity of approximately $8.8 \times 10^{-5} \text{ m}^2/\text{s}$ at room temperature. We will assume a power law for the thermal diffusivity as a function of temperature:
$$ \alpha(u) = \alpha_{300} \left( \frac{300}{u} \right)^{4/3} $$
where $\alpha_{300} = 8.8 \times 10^{-5} \text{ m}^2/\text{s}$ is the thermal diffusivity at 300K. And the 4/3 power law comes from Selberherr's model for silicon.

The time step $\Delta t$ is chosen based on the stability condition for the explicit scheme (using Von Neumann stability analysis):
$$ \Delta t \leq \frac{1}{2\alpha_\text{max}} \left(\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}\right)^{-1} $$
where $\alpha_{\text{max}}$ is the maximum thermal diffusivity in the domain.

Let us assume a rectangular domain of size $L \times H$ with Neumann boundary conditions. The initial condition is a Gaussian distribution centered in the middle of the domain:
$$ u(x,y,0) = 300 + 100 \exp\left(-\frac{(x-L/2)^2 + (y-H/2)^2}{2\sigma^2}\right) $$
where $\sigma$ controls the width of the Gaussian.

The boundary conditions are insulated:
$$ \frac{\partial u}{\partial n} = 0 $$
In discretized form, this means that the temperature at the boundary nodes is equal to the temperature at the adjacent interior nodes.
$$u_{0,j} = u_{1,j} \qquad u_{N_x-1,j} = u_{N_x-2,j} \qquad u_{i,0} = u_{i,1} \qquad u_{i,N_y-1} = u_{i,N_y-2}$$

## Implementation Details

### Convergence Criteria
In theory, the steady state solution will be a constant temperature field with 
$$u_\infty=\frac{\sum_\text{interior} u_{ij}^{(0)}}{(nx-2)(ny-2)}$$
because the energy is equally distributed across the domain. 

Therefore, convergence is monitored when the current deviation from the steady state solution is less than a specified relative tolerance:
$$|u - u_\infty| < \text{tol} \cdot |u_0 - u_\infty|$$

## Performance Analysis
The GPU used here is a quarter of an NVIDIA A30 GPU, with 14 SM instead of 56 SM on the full card. The GPU has roughly 6GB of memory and 233 GB/s memory bandwidth.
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

The CPU used here has 24 cores with a base frequency of 2.3 GHz. 
The CPU version of the code is written with OpenMP for parallelization, so the comparison between CPU and GPU is fair.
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

## Results
|         Mesh size        |   Steps   | CPU wall clock (s) | CPU per step ($\mu\text{s}$) | GPU wall clock (s) | GPU per step ($\mu\text{s}$) |   Speedup    | GPU BW, GB/s (% of peak) |
|:------------------------:|:---------:|:------------------:|:----------------------------:|:------------------:|:----------------------------:|:------------:|:------------------------:|
|     $252 \times 27$      |  38,573   |        2.87        |             74.5             |       0.345        |             8.95             | $8.3\times$  |         30 (13%)         |
|     $502 \times 52$      |  153,976  |        28.8        |             187              |        2.10        |             13.6             | $13.8\times$ |         77 (33%)         |
|    $1002 \times 102$     |  614,946  |       332.5        |             541              |        19.7        |             32.0             | $16.9\times$ |        128 (55%)         |
|    $2002 \times 202$     | 2,458,825 |      4,664.9       |            1,897             |       316.2        |            128.6             | $14.8\times$ |        127 (54%)         |


CPU: 24 cores with OpenMP. GPU: 1/4 MIG slice of an NVIDIA A30. Both codes run to the same convergence threshold ($\max |u − u_\infty| < 10^{-4} \times \text{initial deviation}$), which takes $\approx 1400 s$ of simulated time on every grid.
The timing includes the boundary-condition kernel, these numbers understate the bandwidth achieved by the main compute kernels.

### Effective GPU memory bandwidth

Effective GPU memory bandwidth is calculated as follows. Each time step runs two kernels over the
full grid; the ghost-cell kernel only writes the edges and is neglected. Assuming neighbor reads are
served from cache, each grid point moves:

| Kernel               | Reads       | Writes         | Bytes per point |
|:---------------------|:------------|:---------------|:---------------:|
| `computeAlphaMatrix` | $u$         | $\alpha$       |       16        |
| `timeStepping`       | $u, \alpha$ | $u_\text{new}$ |       24        |
| **Total**            |             |                |     **40**      |

With $N$ grid points (including ghost cells):

$$
\text{bytes per step} = 40\ \text{B} \times N
$$

$$
\text{effective bandwidth} = \frac{\text{bytes per step}}{\text{time per step}}
$$

## POD Speedup
The POD computation is performed on the snapshot matrix $S$ of size $N \times m$. 
Here $N=1000\times 100$ because we are only training on the interior points and $m=276$ because we sampled the solution more finely at the start and more coarsely at the end. This is justified since the solution changes rapidly at the start and slowly at the end.

The comparison is on the same hardware as the FOM table above. The CPU version uses 24 cores, while the GPU version uses a quarter of an A30 GPU.

|         | Time (sec)     | 
|:--------|:---------------|
| CPU     | $12.49$        |
| GPU     | $0.43$         |
| Speedup | $29.0\times$   |