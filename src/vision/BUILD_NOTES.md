# Building and testing the vision pathway

The Makefile and CMakeLists are deliberately untouched by the vision work (repo
policy for this change); until they grow a `test_vit` target, build it with the
commands below, which use exactly the flags and pattern the Makefile applies to
every other engine object. Run from the repository root.

## Objects

The Makefile's generic pattern rule already compiles the shared engine objects:

```sh
make build/src/core/k3_ops.o build/src/io/k3_st.o
```

The two vision objects use the same flags plus `-Isrc/vision`:

```sh
mkdir -p build/src/vision bin
cc -O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter \
   -march=native -fopenmp -ffp-contract=off \
   -Iinclude -Iinclude/k3 -Ithird_party -Isrc/core -Isrc/io -Isrc/vision \
   -c src/vision/k3_vit.c -o build/src/vision/k3_vit.o
cc -O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter \
   -march=native -fopenmp -ffp-contract=off \
   -Iinclude -Iinclude/k3 -Ithird_party -Isrc/core -Isrc/io -Isrc/vision \
   -c src/vision/k3_vit_bind.c -o build/src/vision/k3_vit_bind.o
```

`-ffp-contract=off` is not optional: the fixture tolerance assumes the summation
behaviour documented in `src/core/k3_ops.c`, and FMA contraction changes it.
`-march=native` is the usual repo default; drop it (or use `-mavx2 -mfma`) for a
portable binary, exactly as `make portable` does.

## Test binary

```sh
cc -O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter \
   -march=native -fopenmp -ffp-contract=off \
   -Iinclude -Iinclude/k3 -Ithird_party -Isrc/core -Isrc/io -Isrc/vision \
   tests/unit/test_vit.c \
   build/src/vision/k3_vit.o build/src/vision/k3_vit_bind.o \
   build/src/core/k3_ops.o build/src/io/k3_st.o \
   -o bin/test_vit -lm -fopenmp

./bin/test_vit tests/fixtures/vit
```

Expected output ends with `34 passed, 0 failed` / `VIT: PASS`, exit code 0. The
binder's error-path checks intentionally print `k3_vit_bind: cannot resolve ...`
lines to stderr; they are the test passing, not failing. Results are identical at
any `OMP_NUM_THREADS` (verified at 1 and 7): every parallel loop is over
independent outputs, the same property `k3_matmul` documents.

## Regenerating the fixture

Only needed when the reference architecture changes; the fixture is committed.

```sh
python3 tools/emit_vit_fixture.py      # needs torch (CPU build is fine)
```

torch is a tools/ dev dependency exactly like the existing `tools/k3_ref.py`
pipeline; the C build needs nothing beyond libc, libm and OpenMP.

## Future Makefile integration (when the freeze lifts)

A `test_vit` rule would mirror `test_st`'s shape:

```make
$(BIN)/test_vit: tests/unit/test_vit.c $(BUILD)/src/vision/k3_vit.o \
                 $(BUILD)/src/vision/k3_vit_bind.o $(BUILD)/src/core/k3_ops.o \
                 $(BUILD)/src/io/k3_st.o | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) -Isrc/vision $^ -o $@ $(LDFLAGS)
```

plus `test_vit` in `UNIT_TESTS` and a
`./$(BIN)/test_vit $(FIXTURES)/vit` line in the `test` target. CMake would add the
two sources to the `k3` library, `src/vision` to its include dirs, and a
`k3_add_test(test_vit ...)` entry.
