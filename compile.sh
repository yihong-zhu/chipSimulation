nvcc -O3 -Iinclude src/fom_gpu.cu src/diagnostics.cpp main.cu -o main_gpu
g++ -O3 -DNDEBUG -Wall -Wextra -fopenmp -Iinclude main.cpp src/fom_cpu.cpp src/diagnostics.cpp -o main_cpu