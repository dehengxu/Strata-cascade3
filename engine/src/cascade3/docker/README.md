# Cascade-3 container image

The multi-stage image for the Cascade-3 engine tree (`engine/src/cascade3`, the
Nemotron-Labs Cascade-3-30B-A3B / `nemotron_h_moe` sibling engine). One build stage compiles
the whole tree on NVIDIA's CUDA 13.0.2 devel image; one runtime stage carries only the
compiled results on the CUDA 13.0.2 runtime image. The image bakes in no weights and no
secrets: the model directory is mounted read-only at `/models`.

## What gets built

- The Cascade-3 CPU tree: the config layer, the memory plan, the 52-block trunk, the
  safetensors shard reader (`loader/`) and the serve line protocol (`serve/`) — ten
  `c3_*_test` binaries in `/opt/cascade3/bin/`.
- The three CUDA kernels (`mamba2`, `attn`, `moe`), compiled standalone for the GPU family
  the `CUDA_ARCHS` build-arg names (default `120` = sm_120, Blackwell; the three kernels
  were compile-checked for sm_120 on this base image). They land in `/opt/cascade3/lib/` as
  the static archives the `strata-cascade3` server binary will link against; that binary
  arrives with its own tickets.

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
/opt/cascade3/bin/   the ten c3_*_test binaries
/opt/cascade3/lib/   libc3_mamba2_cuda.a, libc3_attn_cuda.a, libc3_moe_cuda.a (sm_120)
/models/             empty mount point for the weights
```
