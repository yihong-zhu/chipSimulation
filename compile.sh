nvcc main.cu -o main_gpu -use_fast_math
g++ -O3 -DNDEBUG -Wall -Wextra -fopenmp -Iinclude main.cpp src/fom_cpu.cpp src/diagnostics.cpp -o main_cpu