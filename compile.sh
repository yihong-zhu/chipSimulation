nvcc -O3 -Iinclude src/fom_gpu.cu src/diagnostics.cpp run_fom_gpu.cu -o run_fom_gpu

g++ -O3 -DNDEBUG -Wall -Wextra -fopenmp -Iinclude run_fom_cpu.cpp src/fom_cpu.cpp src/diagnostics.cpp -o run_fom_cpu

nvcc -O3 -Iinclude -Xcompiler "-fopenmp -Wall -Wextra" src/pod_gpu.cu src/pod.cpp src/fom_cpu.cpp src/hrom_cpu.cpp src/hrom_gpu.cu src/ecsw.cpp src/ecsw_gpu.cu run_rom.cpp -o run_rom -lcusolver -lcublas