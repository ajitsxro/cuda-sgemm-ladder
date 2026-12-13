# Builds and runs the SGEMM benchmark. Set ARCH for your GPU:
# T4 sm_75, V100 sm_70, A100 sm_80, A10 / RTX 30xx sm_86, L4 / RTX 40xx sm_89, H100 sm_90.

NVCC ?= nvcc
ARCH ?= sm_75
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Isrc

KERNEL_SRC = $(wildcard src/kernels/*.cu)
SRC = src/main.cu src/benchmark.cu src/utils.cpp $(KERNEL_SRC)
HEADERS = $(wildcard src/*.h src/kernels/*.h)

sgemm: $(SRC) $(HEADERS)
	$(NVCC) $(FLAGS) -o sgemm $(SRC) -lcublas

run: sgemm
	mkdir -p results
	./sgemm | tee results/benchmark_output.txt

info:
	for f in $(KERNEL_SRC); do $(NVCC) $(FLAGS) -Xptxas -v -c $$f -o /dev/null; done

profile: sgemm
	bash scripts/profile.sh 4096

plot:
	python3 scripts/plot.py

clean:
	rm -f sgemm

.PHONY: run info profile plot clean
