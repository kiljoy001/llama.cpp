# SYCL VMM pool and the oneDNN scratchpad on Ternary Bonsai

This note records why the SYCL build aborted in `ggml_sycl_pool_vmm::free` on
Ternary Bonsai 2 27B, what the per-call scratchpad fix changes, and how the
patched builds were run and measured.

Line numbers are on branch `tern-vmm-fix` at `5e2e4d565` unless noted. The
pre-fix line numbers refer to its parent `2b03e826a` (`local/tern-xmx-wip`).

## Symptom

On the pre-fix WIP build, the first request after loading
`Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf` aborted in the SYCL backend:

```
ggml/src/ggml-sycl/ggml-sycl.cpp:1806:
GGML_ASSERT(ptr == reinterpret_cast<void *>(pool_addr + pool_used)) failed
```

The assert is in `ggml_sycl_pool_vmm::free`; the caller was
`ggml_sycl_op_mul_mat_sycl`. The same build ran when
`GGML_SYCL_ENABLE_VMM=0`, which selects the legacy pool instead.

## Why the VMM pool is selected

`ggml-sycl.cpp` compiles the VMM pool when the SYCL implementation advertises
the virtual-memory extension:

- `:44` `#if SYCL_EXT_ONEAPI_VIRTUAL_MEM`, which defines
  `GGML_SYCL_SUPPORT_VMM`
- `:146` `info.devices[i].vmm = device.has(sycl::aspect::ext_oneapi_virtual_mem);`
- `:316` `g_ggml_sycl_enable_vmm = ggml_sycl_get_env("GGML_SYCL_ENABLE_VMM", 1);`
- `:1890-1896` `new_pool_for_device()` returns `ggml_sycl_pool_vmm` when VMM is
  enabled and the device reports the aspect, otherwise `ggml_sycl_pool_leg`

oneAPI 2026.2 exposes `ext_oneapi_virtual_mem` on the Arc Pro B50. With the
default `GGML_SYCL_ENABLE_VMM=1`, the VMM pool is therefore in use. An older
oneAPI or driver that does not expose the aspect falls back to the legacy pool.

## Pool contract

`ggml_sycl_pool_vmm` is a bump allocator over one reserved virtual range:

- `alloc` hands out `pool_addr + pool_used` and advances `pool_used`
  (`:1787-1789`)
- `free` subtracts the allocation size and requires the freed pointer to be the
  new top of the stack (`:1798-1806`)

All allocations must therefore be freed in reverse order. The legacy pool
(`ggml_sycl_pool_leg`, `:1559`) caches blocks by size and does not check order,
which is why `GGML_SYCL_ENABLE_VMM=0` hid the bug.

## Root cause

The oneDNN scratchpad was cached for the lifetime of the backend context
instead of being allocated per call.

Pre-fix `DnnlGemmWrapper::gemm` did this:

```cpp
// gemm.hpp:69-70 on 2b03e826a
auto scratchpad_md = matmul_pd.scratchpad_desc();
auto scratchpad_mem = ctx.get_scratchpad_mem(scratchpad_md, eng, q);
```

`get_scratchpad_mem` (common.hpp:413-430 on `2b03e826a`) lazily created a
`ggml_sycl_pool_alloc<uint8_t>` in `scratchpad_map` from `this->pool()`,
`realloc`ed it as the descriptor grew, and kept it until the context was
destroyed. The map member was at `common.hpp:435`.

`ggml_sycl_op_mul_mat_sycl` (`:2668`) allocates its src0/src1 conversion
buffers from the same device pool before it calls `row_gemm`:

- F16 build: `src0_as_f16` (`:2727`) and `src1_as_f16` (`:2741`)
- non-F16 build, which was the failing one: `src0_ddq_as_f32` (`:2775`) and
  `src1_ddq_as_f32` (`:2776`)

`row_gemm` calls `gemm`, which allocated the persistent scratchpad above those
buffers. When `ggml_sycl_op_mul_mat_sycl` returned, its conversion buffers were
destroyed first while the persistent scratchpad was still on top of the VMM
stack. The first `free` saw a non-top pointer and asserted.

Ternary prefill reaches this path for PTQ1_0 and PQ2_0, which is why Bonsai 2
27B hit it on the first prompt.

## Fix

Commit `5e2e4d565` ports the upstream fix from #28704 (`661643e43`):

- `gemm.hpp:69-72` allocates the scratchpad as a scoped per-call buffer:

```cpp
const auto scratchpad_md = matmul_pd.scratchpad_desc();
ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
void * scratchpad_ptr = scratchpad_md.get_size() > 0 ? scratchpad.alloc(scratchpad_md.get_size()) : nullptr;
auto scratchpad_mem = dnnl::memory(scratchpad_md, eng, scratchpad_ptr);
```

- `common.hpp` no longer has `get_scratchpad_mem` or `scratchpad_map`.

The scratchpad is now allocated inside the GEMM call, after the caller's
buffers, and destroyed before the GEMM returns. It is always above the caller's
live allocations, so the strict LIFO order holds. The VMM pool itself is
unchanged and stays enabled; a future non-LIFO free will still assert, which is
the intended behavior.

The WIP XMX activation path is separate: it uses
`new_unordered_pool_for_device()` (`:1899-1901`), which always returns the
legacy pool, for activations that are freed out of order. That path was not part
of this failure.

## Measured speeds at the real 200k config

Model: `Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf`, ctx-size 204800, q4_0 KV,
flash attention on, draft-mtp, 34k-token prompt, Arc Pro B50 16 GB.

| build | toolchain | VMM | prompt t/s | gen t/s |
|---|---|---|---|---|
| clean `origin/prism` `343b82727` (contains #28704) | oneAPI 2026.2 | 1 | 175 | 2.6 |
| fast WIP `local/tern-xmx-wip` (serving 8080) | oneAPI 2026.1 | 0 | 422 | 16 |

The two rows are not a controlled A/B: they are different branches and
toolchains. They do show that the clean build is correct at VMM=1 but too slow
to replace the WIP build for serving, so 8080 remains on the WIP build with
`GGML_SYCL_ENABLE_VMM=0`.

Branch `tern-vmm-fix` is the WIP kernels plus this fix. The window-4 harness is
prepared to measure that build at 200k with VMM=1 and VMM=0 on the same prompt;
those numbers are separate from the table above.

## Commands

### Build the clean tree (oneAPI 2026.2)

In the clean worktree:

```sh
source /opt/intel/oneapi/setvars.sh --force
cmake -S . -B build-bonsai-sycl -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_SYCL=ON \
  -DGGML_SYCL_DNN=ON \
  -DGGML_SYCL_F16=OFF \
  -DLLAMA_OPENSSL=OFF \
  -DLLAMA_CURL=OFF \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx
cmake --build build-bonsai-sycl --target llama-server test-backend-ops -j 16
```

### Build `tern-vmm-fix` (oneAPI 2026.1, matching the fast WIP build)

```sh
source /opt/intel/oneapi/compiler/2026.1/env/vars.sh
source /opt/intel/oneapi/mkl/2026.1/env/vars.sh
source /opt/intel/oneapi/tbb/2023.1/env/vars.sh
cmake -S . -B build-tern-vmm -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_SYCL=ON \
  -DGGML_SYCL_DNN=ON \
  -DGGML_SYCL_F16=OFF \
  -DLLAMA_OPENSSL=OFF \
  -DLLAMA_CURL=OFF \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DDNNL_DIR=/opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-tern-vmm --target llama-server -j 16
```

`LLAMA_BUILD_UI=OFF` and `LLAMA_USE_PREBUILT_UI=OFF` are needed because the WIP
tree asks for UI build `b10`, which is no longer in the HF bucket; the `latest`
fallback has incompatible asset names. The API server does not need the
embedded UI.

### Run the clean server on 8085

Use a private copy of the config so the real one is never edited:

```sh
mkdir -p /tmp/bonsai-xdg-clean/llama.cpp
cp ~/.config/llama.cpp/config.ini /tmp/bonsai-xdg-clean/llama.cpp/config.ini
source /opt/intel/oneapi/setvars.sh --force
XDG_CONFIG_HOME=/tmp/bonsai-xdg-clean \
GGML_SYCL_ENABLE_VMM=1 \
LD_LIBRARY_PATH="$PWD/build-bonsai-sycl/bin:$LD_LIBRARY_PATH" \
./build-bonsai-sycl/bin/llama-server \
  -m /home/scott/models/bonsai/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf \
  --alias Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf \
  --port 8085 --host 127.0.0.1
```

The config supplies ctx-size 204800, q4_0 K/V, draft-mtp and the chat template.

### Run the WIP+fix server on 8085

Build with the 2026.1 component environment, but run with the unified
`setvars.sh`. The 2026.1 component env alone does not set the Level Zero/UR
adapter paths; SYCL then fails with `E SYCL: failed to initialize:
ggml_sycl_init` and the server exits with `invalid device: SYCL0`. The working
8080 service also sources the unified setvars for its 2026.1-built binary.

```sh
source /opt/intel/oneapi/setvars.sh --force
XDG_CONFIG_HOME=/tmp/bonsai-xdg-tern \
GGML_SYCL_ENABLE_VMM=1 \
LD_LIBRARY_PATH="$PWD/build-tern-vmm/bin:$LD_LIBRARY_PATH" \
./build-tern-vmm/bin/llama-server \
  -m /home/scott/models/bonsai/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf \
  --alias Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf \
  --port 8085 --host 127.0.0.1
```

Set `GGML_SYCL_ENABLE_VMM=0` for the legacy-pool run.

### Device check

Useful before a model run, and safe while another server owns the GPU: both
commands only query the driver.

```sh
source /opt/intel/oneapi/setvars.sh --force
LD_LIBRARY_PATH="$PWD/build-tern-vmm/bin:$LD_LIBRARY_PATH" \
  ./build-tern-vmm/bin/llama-server --list-devices
sycl-ls
```

Expect `level_zero:gpu` in `sycl-ls` and
`SYCL0: Intel(R) Arc(TM) Pro B50 Graphics` in `--list-devices`.

### Ternary MUL_MAT check at n > 32

```sh
GGML_SYCL_ENABLE_VMM=1 ./build-bonsai-sycl/bin/test-backend-ops test \
  -b SYCL0 -o MUL_MAT \
  -p "type_a=(ptq1_0|pq2_0),type_b=f32,m=256,n=(64|100),k=(1024|5120)"
```

Repeat with `GGML_SYCL_ENABLE_VMM=0`. Both runs should pass on the patched
build; the pre-fix WIP build aborts at `ggml-sycl.cpp:1806` with VMM=1.

### Prompt harnesses

The 200k runs used a deterministic 138,728-byte prompt (480 archive
paragraphs, code word `KESTREL-4827` once at paragraph 240, final question).
The harness scripts were kept outside the repository:

```sh
bash /tmp/opencode/window3.sh          # clean build, VMM=1, 200k
timeout 720 bash /tmp/opencode/window4.sh  # tern-vmm-fix, VMM=1 then VMM=0
```

Both refuse to start if 8080 is listening, use only 127.0.0.1:8085, and kill
the server before exiting.
