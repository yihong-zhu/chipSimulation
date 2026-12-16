# Usage: make -j 4            (all three executables)
#        make -j 4 run_rom    (just one)
#        make clean
nvflags_rom = -O3 -Iinclude -Xcompiler "-fopenmp -Wall -Wextra"
nvflags_fom = -O3 -Iinclude
cxxflags_fom = -O3 -DNDEBUG -Wall -Wextra -fopenmp -Iinclude
depflags = -MMD -MP# write .d files listing each object's headers, so editing a header rebuilds its users

rom_src = src/pod_gpu.cu src/pod.cpp src/fom_cpu.cpp src/hrom_cpu.cpp src/hrom_gpu.cu \
          src/ecsw.cpp src/ecsw_gpu.cu run_rom.cpp
fom_gpu_src = src/fom_gpu.cu src/diagnostics.cpp run_fom_gpu.cu
fom_cpu_src = run_fom_cpu.cpp src/fom_cpu.cpp src/diagnostics.cpp

# separate object dirs: fom_cpu.cpp and diagnostics.cpp are built with different flags per target
rom_obj = $(patsubst %,build/rom/%.o,$(rom_src))
fom_gpu_obj = $(patsubst %,build/fom_gpu/%.o,$(fom_gpu_src))
fom_cpu_obj = $(patsubst %,build/fom_cpu/%.o,$(fom_cpu_src))

all: run_fom_gpu run_fom_cpu run_rom

run_rom: $(rom_obj)
	nvcc $^ -o $@ -lcusolver -lcublas -lgomp

run_fom_gpu: $(fom_gpu_obj)
	nvcc $^ -o $@

run_fom_cpu: $(fom_cpu_obj)
	g++ -fopenmp $^ -o $@

build/rom/%.o: %
	@mkdir -p $(dir $@)
	nvcc $(nvflags_rom) $(depflags) -c $< -o $@

build/fom_gpu/%.o: %
	@mkdir -p $(dir $@)
	nvcc $(nvflags_fom) $(depflags) -c $< -o $@

build/fom_cpu/%.o: %
	@mkdir -p $(dir $@)
	g++ $(cxxflags_fom) $(depflags) -c $< -o $@

clean:
	rm -rf build run_rom run_fom_gpu run_fom_cpu

-include $(rom_obj:.o=.d) $(fom_gpu_obj:.o=.d) $(fom_cpu_obj:.o=.d)

.PHONY: all clean
