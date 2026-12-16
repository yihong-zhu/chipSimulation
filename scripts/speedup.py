import numpy as np
import matplotlib.pyplot as plt

meshSize = [252*27, 502*52, 1002*102, 2002*202]
cpu_time = [1.904, 17.392, 171.721, 2288.814]
gpu_time = [0.314, 1.638, 12.337, 215.104]

plt.figure(figsize=(6, 4))
plt.plot(meshSize, cpu_time, marker='o', label='CPU')
plt.plot(meshSize, gpu_time, marker='o', label='GPU')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Mesh Size (number of grid points)')
plt.ylabel('Time (seconds)')
plt.title('CPU vs GPU Performance')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig('performance_comparison.png', dpi=450, bbox_inches='tight')