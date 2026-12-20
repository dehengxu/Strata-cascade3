# engine/src/cascade3/docker/Dockerfile - the Cascade-3 container image for work deployment:
# one build stage that compiles the whole engine/src/cascade3 tree on NVIDIA's CUDA 13.0.2
# devel image (the GPU side for sm_120 - the execution engine in gpu/ and the three kernel
# libraries - everything else CPU-only, like in a source checkout), one runtime stage that
# carries only the compiled results on the CUDA 13.0.2 runtime image, as a non-root user.  No
# weights and no secrets are ever baked in: the model directory is mounted read-only at
# /models (see README.md).
#
# The build context is engine/src/cascade3, not the repo root:
#
#   podman build -f engine/src/cascade3/docker/Dockerfile -t strata-cascade3:latest engine/src/cascade3
#
# Nothing outside this docker/ directory is needed or touched: loader/ and serve/ keep
# building as their own standalone trees, the way their CMakeLists.txt are written.  The runtime
# stage is the compile-and-test artifact plus the engine binary: strata-cascade3 builds CPU-only
# by default, so its build turns the CUDA side on (-DSTRATA_CASCADE3_CUDA=ON); the gpu/ directory
# then folds into its tree and the binary links the libc3_gpu_engine.a execution engine (which
# compiles the three kernel families itself) plus the c3_gpu_bridge.cu facade - never the three
# standalone c3_<name>_cuda libraries, whose definitions would collide with it.

ARG CUDA_DEVEL_IMAGE=docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04
ARG CUDA_RUNTIME_IMAGE=docker.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04

# --- build stage: CUDA 13.0.2 devel (nvcc and the gcc toolchain; no GPU needed) ---
FROM ${CUDA_DEVEL_IMAGE} AS build

# The GPU family to compile the kernels for; 120 = sm_120 (Blackwell).
ARG CUDA_ARCHS=120

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src/cascade3

# The main tree: the config layer and the six folded-in subdirs (mamba2, attn, moe, weights,
# plan, runtime).  Its project() declares CXX only, so this build stays CPU-only even with
# the toolkit on the machine - the CUDA kernels build below, standalone.
RUN cmake -S cascade3 -B build/main -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build/main

# The engine binary, strata-cascade3: the same tree configured with the CUDA side on, which
# enables the CUDA language before the subdirs fold in, folds the gpu/ execution engine's
# directory in too (its CPU unit test builds beside the others), and links the binary against
# libc3_gpu_engine.a with the c3_gpu_bridge.cu facade compiled in (--target builds just that
# target and its dependencies; the eight test binaries above are the CPU build's output).
RUN cmake -S cascade3 -B build/engine -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
    && cmake --build build/engine --target strata-cascade3

# loader/ and serve/ as their own standalone trees (their CMakeLists.txt are written to be
# folded into the top-level tree by a later ticket).
RUN cmake -S cascade3/loader -B build/loader -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build/loader

RUN cmake -S cascade3/serve -B build/serve -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build/serve

# The GPU side (mamba2, attn, moe, gpu), built the standalone way their CMakeLists.txt use
# when a toolkit is on the machine; the arch flag overrides their sm_80 standalone default.
# gpu/ is the execution engine the binary links; the three kernel libraries are the sibling
# dirs' own compile checks (the binary never links them beside the engine - the kernel
# definitions would collide).
RUN set -eux; \
    for d in mamba2 attn moe gpu; do \
      cmake -S "cascade3/$d" -B "build/$d-cuda" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS"; \
      cmake --build "build/$d-cuda"; \
    done

# Collect what the runtime stage carries: the CPU test binaries (the gpu/ dir's LRU test
# rides along from the standalone build), the engine binary and the GPU archives.
RUN set -eux; \
    mkdir -p /out/bin /out/lib; \
    cp build/main/c3_config_test build/main/c3_e2e_test /out/bin/; \
    cp build/main/mamba2/c3_mamba2_ref_test \
       build/main/attn/c3_attn_ref_test \
       build/main/moe/c3_moe_ref_test \
       build/main/weights/c3_weights_spec_test \
       build/main/plan/c3_memory_plan_test \
       build/main/runtime/c3_forward_test /out/bin/; \
    cp build/loader/c3_safetensors_test build/serve/c3_serve_proto_test /out/bin/; \
    cp build/gpu-cuda/c3_gpu_lru_test /out/bin/; \
    cp build/engine/strata-cascade3 /out/bin/; \
    cp build/engine/gpu/libc3_gpu_engine.a \
       build/mamba2-cuda/libc3_mamba2_cuda.a \
       build/attn-cuda/libc3_attn_cuda.a \
       build/moe-cuda/libc3_moe_cuda.a /out/lib/

# --- runtime stage: CUDA 13.0.2 runtime (driver glue only; no compiler, no toolkit) ---
FROM ${CUDA_RUNTIME_IMAGE} AS runtime

LABEL org.opencontainers.image.title="strata-cascade3" \
      org.opencontainers.image.description="Strata Cascade-3 (nemotron_h_moe) CPU test binaries, the strata-cascade3 engine binary (the gpu/ BF16/cuBLAS execution engine linked) and sm_120 GPU archives from engine/src/cascade3; no weights, no secrets" \
      org.opencontainers.image.source="https://github.com/kingdonb/Strata" \
      org.opencontainers.image.licenses="MIT"

# Non-root user; /models is the mount point for the weights (read-only bind mount, empty here).
RUN set -eux; \
    useradd --create-home --shell /usr/sbin/nologin cascade3; \
    install -d -o cascade3 -g cascade3 /models

COPY --from=build /out/bin/ /opt/cascade3/bin/
COPY --from=build /out/lib/ /opt/cascade3/lib/

USER cascade3
WORKDIR /home/cascade3

# Default command: the CPU test sweep.  Every c3_*_test binary runs; the first failure stops
# the run and fails the container.  Override it for anything else (see README.md).
CMD ["/bin/sh", "-ec", "for t in /opt/cascade3/bin/c3_*_test; do echo \"== $t\"; \"$t\"; done; echo '== all Cascade-3 CPU tests passed'"]
