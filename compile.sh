nvcc main.cu -o main_gpu -use_fast_math
g++ -O3 -DNDEBUG -fopenmp main.cpp -o main_cpu