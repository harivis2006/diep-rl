# diepsim build. `make` builds everything; `make test` runs the C tests;
# `make parity DIEPCUSTOM=../refs/diepcustom` compares against diepcustom
# (`make parity-double` does it with a double-precision build of the C core).
CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -Wno-unused-function
UNAME := $(shell uname)
DIEPCUSTOM ?= ../refs/diepcustom
PYTHON ?= $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)
TANKDEFS_JSON ?= $(DIEPCUSTOM)/src/Const/TankDefinitions.json

ifeq ($(UNAME),Darwin)
  LIB := build/libdiep.dylib
  SHARED := -dynamiclib
  RAYLIB ?= $(shell brew --prefix raylib 2>/dev/null)
  VIEWER_LIBS := -L$(RAYLIB)/lib -lraylib -framework Cocoa -framework IOKit -framework OpenGL
  GUARD := DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib
else
  LIB := build/libdiep.so
  SHARED := -shared -fPIC
  RAYLIB ?= /usr/local
  VIEWER_LIBS := -L$(RAYLIB)/lib -lraylib -lGL -lpthread -ldl -lrt -lX11
  GUARD :=
  SAN := -fsanitize=address
endif

HDRS := src/diep.h src/tankdefs.h

all: $(LIB) build/bench build/viewer build/trace_c build/test_core

build:
	mkdir -p build

# src/tankdefs.h is checked in; `make tankdefs` regenerates it from diepcustom
tankdefs:
	@test -f $(TANKDEFS_JSON) || (echo "need $(TANKDEFS_JSON) (clone diepcustom) to regenerate tankdefs.h" && false)
	python3 tools/gen_tankdefs.py $(TANKDEFS_JSON) > src/tankdefs.h

$(LIB): src/vecenv.c $(HDRS) | build
	$(CC) $(CFLAGS) -O3 $(SHARED) -o $@ src/vecenv.c -lm -lpthread

build/bench: src/bench.c $(HDRS) | build
	$(CC) $(CFLAGS) -O3 -o $@ src/bench.c -lm

build/viewer: src/viewer.c $(HDRS) | build
	$(CC) $(CFLAGS) -I$(RAYLIB)/include -o $@ src/viewer.c $(VIEWER_LIBS) -lm

build/trace_c: parity/trace_c.c $(HDRS) | build
	$(CC) $(CFLAGS) -o $@ parity/trace_c.c -lm

build/test_core: tests/test_core.c $(HDRS) | build
	$(CC) -O1 -g -fsanitize=undefined -fno-sanitize-recover=undefined $(SAN) -fno-omit-frame-pointer -Wall -Wno-unused-function -o $@ tests/test_core.c -lm

test: build/test_core
	$(GUARD) ./build/test_core $(or $(FUZZ_STEPS),200000)
	PYTHONPATH=python "$(PYTHON)" tests/test_python.py
	PYTHONPATH=python:. "$(PYTHON)" tests/test_app.py

parity: build/trace_c
	python3 parity/run_parity.py "$(DIEPCUSTOM)"

# the same scenarios against a double-precision build of the C core (logic without float32 rounding)
parity-double: | build
	python3 parity/run_parity.py "$(DIEPCUSTOM)" --double

bench: build/bench
	./build/bench 5 6000 80 8 0
	./build/bench 5 6000 80 4 4
	./build/bench 5 22300 1000 8 40

serve: $(LIB)
	PYTHONPATH=python:. "$(PYTHON)" -m app

clean:
	rm -rf build

.PHONY: tankdefs all test parity parity-double bench clean serve
