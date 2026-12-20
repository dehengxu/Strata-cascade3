# Cascade-3 container image

The multi-stage image for the Cascade-3 engine tree (`engine/src/cascade3`, the
Nemotron-Labs Cascade-3-30B-A3B / `nemotron_h_moe` sibling engine). One build stage compiles
the whole tree on NVIDIA's CUDA 13.0.2 devel image; one runtime stage carries only the
compiled results on the CUDA 13.0.2 runtime image. The image bakes in no weights and no
secrets: the model directory is mounted read-only at `/models`.

## What gets built

- The Cascade-3 CPU tree: the config layer, the memory plan, the 52-block trunk, the
  safetensors shard reader (`loader/`) and the serve line protocol (`serve/`) — eleven
  `c3_*_test` binaries in `/opt/cascade3/bin/` (the gpu/ directory's LRU test rides along).
- The GPU side, compiled standalone for the GPU family the `CUDA_ARCHS` build-arg names
  (default `120` = sm_120, Blackwell; compile-checked for sm_120 on this base image): the
  BF16/cuBLAS execution engine in `gpu/` — which is what the `strata-cascade3` server binary
  links, with its `c3_gpu_bridge.cu` facade — plus the three sibling kernel libraries
  (`mamba2`, `attn`, `moe`), which are the sibling dirs' own compile checks (the binary never
  links them beside the engine: the kernel definitions would collide). They land in
  `/opt/cascade3/lib/`; the engine binary arrives in `/opt/cascade3/bin/`.

`loader/` and `serve/` build as their own standalone trees, the way their `CMakeLists.txt`
are written (folding them into the top-level tree is a separate ticket). No file outside
this `docker/` directory is needed or touched.

## Build

The build context is `engine/src/cascade3`, not the repo root. From the repo root:

```sh
podman build -f engine/src/cascade3/docker/Dockerfile -t strata-cascade3:latest engine/src/cascade3
docker build -f engine/src/cascade3/docker/Dockerfile -t strata-cascade3:latest engine/src/cascade3
```

The build needs no GPU: the kernels compile for sm_120 without a Blackwell card on hand.

Another GPU family, via the `CUDA_ARCHS` build-arg:

```sh
podman build -f engine/src/cascade3/docker/Dockerfile \
  --build-arg CUDA_ARCHS="80;90;120" \
  -t strata-cascade3:latest engine/src/cascade3
```

The pinned base images can be swapped with the `CUDA_DEVEL_IMAGE` and `CUDA_RUNTIME_IMAGE`
build-args.

## CPU test run

The default command runs every CPU test and exits non-zero on the first failure, so a bare
run validates the image:

```sh
podman run --rm strata-cascade3:latest
docker run --rm strata-cascade3:latest
```

One binary at a time:

```sh
podman run --rm strata-cascade3:latest /opt/cascade3/bin/c3_e2e_test
```

## GPU run

Podman hands a GPU to the container through CDI. Generate the CDI spec once per machine
(`nvidia-ctk` ships with the NVIDIA container toolkit), then run with `--device`:

```sh
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
nvidia-ctk cdi list    # the device names CDI offers

podman run --rm --device nvidia.com/gpu=all strata-cascade3:latest
```

Docker uses its own flag:

```sh
docker run --rm --gpus all strata-cascade3:latest
```

Smoke-check the handoff either way (`nvidia-smi` rides along with the images' utility
capability):

```sh
podman run --rm --device nvidia.com/gpu=all strata-cascade3:latest nvidia-smi
docker run --rm --gpus all strata-cascade3:latest nvidia-smi
```

## Weights (mounted, never baked in)

```sh
podman run --rm \
  --mount type=bind,src=/data/models/cascade3-30b,target=/models,readonly \
  strata-cascade3:latest
```

`/models` is empty in the image and owned by the non-root `cascade3` user the image runs as.
Nothing under it is copied into any layer, and no secret ever goes into one.

## Layout in the image

```text
/opt/cascade3/bin/   the eleven c3_*_test binaries + the strata-cascade3 engine binary
/opt/cascade3/lib/   libc3_gpu_engine.a (what the binary links), libc3_mamba2_cuda.a,
                     libc3_attn_cuda.a, libc3_moe_cuda.a (sm_120 compile checks)
/models/             empty mount point for the weights
```

## Serving on the GPU

The binary in the image serves `--backend cuda` (the default) on the card: with a model
mounted, it loads the BF16 trunk to the device, pins all 2944 routed experts in host RAM
(about 54.7 GiB — size the host accordingly), computes the VRAM expert pool from the free
VRAM and serves greedy (argmax) generations:

```sh
podman run -i --rm --device nvidia.com/gpu=all \
  --mount type=bind,src=/data/models/cascade3-30b,target=/models,readonly \
  strata-cascade3:latest /opt/cascade3/bin/strata-cascade3 --serve --model-dir /models
```

A host with less RAM, or a smaller VRAM expert pool: `--vram-experts-mb N`; a failed GPU
start that should fall back to the CPU references instead of exiting: `--cpu-fallback`.
