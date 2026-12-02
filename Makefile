# transkun.c — pure C inference engine (audio -> MIDI), verified vs Yujia-Yan/Transkun 2.0.1
# NOTE: recipe lines MUST be indented with real TABs (make requirement).
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -std=gnu11 -Wall -Wextra -Wno-unused-parameter
LDFLAGS ?= -lm -lpthread
AR      ?= ar
PYTHON  ?= python3

SRC := src/wav.c src/resample.c src/fft.c src/mel.c src/arena.c src/gemm_f32.c \
       src/conv.c src/attention.c src/norm.c src/posemb.c src/model.c src/semicrf.c \
       src/attrs.c src/stitch.c src/midi.c src/tkw.c src/cpu.c src/threadpool.c \
       src/main.c
LIBSRC := $(filter-out src/main.c,$(SRC))
ifeq ($(CUDA),1)
CFLAGS += -DTKC_CUDA -Ibuild $(shell $(PYTHON) tools/cuda_config.py --cflags)
LDFLAGS += $(shell $(PYTHON) tools/cuda_config.py --libs)
SRC += src/cuda.c
LIBSRC += src/cuda.c
endif
LIBOBJ := $(LIBSRC:src/%.c=build/%.o)
HEADERS := include/tkc.h $(if $(filter 1,$(CUDA)),build/cuda_kernels.h)
ifeq ($(CUDA),1)
HEADERS += cuda-prepare
endif

all: tkc

# Flags select the backend, so rebuild when a caller switches CUDA=1 on or off.
.PHONY: FORCE
FORCE:

tkc: $(SRC) $(HEADERS) FORCE
	$(CC) $(CFLAGS) -Iinclude -o $@ $(SRC) $(LDFLAGS)

# Keep the default CPU binary intact when the playground builds its GPU backend.
tkc-cuda: FORCE
	$(MAKE) CUDA=1 tkc-cuda-build

tkc-cuda-build: $(SRC) $(HEADERS) FORCE
	$(CC) $(CFLAGS) -Iinclude -o tkc-cuda $(SRC) $(LDFLAGS)

cuda-prepare:
	$(PYTHON) tools/cuda_config.py --prepare

test-cuda: tkc-cuda
	$(MAKE) CUDA=1 test-cuda-run

test-cuda-run: tests/test_cuda.c $(LIBSRC) $(HEADERS)
	$(CC) $(CFLAGS) -Iinclude -o build/test_cuda tests/test_cuda.c $(LIBSRC) $(LDFLAGS)
	./build/test_cuda "$(WEIGHTS)"

build/cuda_kernels.h: src/cuda_kernels.cu tools/embed_cuda.py | build
	$(PYTHON) tools/embed_cuda.py $< $@

libtkc.so: $(LIBSRC) $(HEADERS) FORCE
	$(CC) $(CFLAGS) -shared -fPIC -Iinclude -o $@ $(LIBSRC) $(LDFLAGS)

build:
	mkdir -p $@

build/%.o: src/%.c include/tkc.h | build
	$(CC) $(CFLAGS) -Iinclude -c -o $@ $<

libtkc.a: $(LIBOBJ)
	rm -f $@
	$(AR) rcs $@ $(LIBOBJ)

test_all: tests/test_all.c $(LIBSRC) include/tkc.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tests/test_all.c $(LIBSRC) $(LDFLAGS)

test_gemm: tests/test_gemm.c src/gemm_f32.c src/cpu.c include/tkc.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tests/test_gemm.c src/gemm_f32.c src/cpu.c $(LDFLAGS)

test_frontend: tests/test_frontend.c $(LIBSRC) include/tkc.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tests/test_frontend.c $(LIBSRC) $(LDFLAGS)

test_conv: tests/test_conv.c $(LIBSRC) include/tkc.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tests/test_conv.c $(LIBSRC) $(LDFLAGS)

test: tkc test_all test_gemm test_frontend test_conv
	./test_all
	./test_gemm
	./test_frontend
	./test_conv

# Regenerate the synthetic container so a stale /tmp file can never be used.
rand-weights:
	python3 tools/gen_random_weights.py /tmp/rand.tkw

e2e: tkc test_all rand-weights
	./test_all /tmp/rand.tkw

bench: tests/bench_kernels.c $(LIBSRC) include/tkc.h
	$(CC) $(CFLAGS) -Iinclude -o bench_kernels tests/bench_kernels.c $(LIBSRC) $(LDFLAGS)
	./bench_kernels

WEIGHTS ?= transkun-v2.tkw
GPU ?= auto
GPU_BACKEND ?= auto

playground: tkc
	$(PYTHON) playground/server.py --binary ./tkc --weights "$(WEIGHTS)" --gpu "$(GPU)" --gpu-backend "$(GPU_BACKEND)"

test-playground:
	$(PYTHON) -m unittest discover -s tests -p 'test_playground*.py'

SANFLAGS := -O1 -g -std=gnu11 -Iinclude -fsanitize=address,undefined \
            -fno-sanitize-recover=all -fno-omit-frame-pointer
test_asan: tests/test_all.c $(LIBSRC) include/tkc.h
	$(CC) $(SANFLAGS) -o test_asan tests/test_all.c $(LIBSRC) -lm -lpthread
asan: test_asan
	./test_asan
# Full synthetic pipeline under ASan/UBSan (slower; short test segments).
asan-e2e: test_asan rand-weights
	./test_asan /tmp/rand.tkw

clean:
	rm -rf build
	rm -f tkc tkc-cuda libtkc.a libtkc.so test_all test_gemm test_frontend test_conv test_asan bench_kernels

.PHONY: all test e2e bench asan asan-e2e clean rand-weights playground test-playground tkc-cuda tkc-cuda-build cuda-prepare test-cuda test-cuda-run
