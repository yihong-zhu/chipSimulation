nvcc -O3 -Iinclude src/fom_gpu.cu src/diagnostics.cpp run_fom_gpu.cu -o run_fom_gpu

g++ -O3 -DNDEBUG -Wall -Wextra -fopenmp -Iinclude run_fom_cpu.cpp src/fom_cpu.cpp src/diagnostics.cpp -o run_fom_cpu
g++ -O3 -Wall -Wextra -fopenmp -Iinclude run_rom.cpp src/pod.cpp -o run_rom