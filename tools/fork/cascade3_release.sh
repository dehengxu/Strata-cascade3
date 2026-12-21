#!/bin/sh
# tools/fork/cascade3_release.sh - the fork's release build of strata-cascade3 for Linux x86_64, CUDA 13.
# Run inside docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04 with the repository at /w/src:
#
#   git archive --format=tar HEAD engine tools/packaging terminal/strata_control tools/fork | ssh chudmax 'mkdir -p ~/cascade3-release/src && tar -x -C ~/cascade3-release/src'
#   podman run --rm -e COMMIT=<short sha> -v ~/cascade3-release:/w:Z docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04 sh /w/src/tools/fork/cascade3_release.sh
#
# Set CASCADE3_CUDA_ARCHS="120" for a fast single-arch RTX 50-series build; default is "75;80;86;89;120".
set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends cmake ninja-build python3 libgomp1 >/dev/null
cd /w/src
archs="${CASCADE3_CUDA_ARCHS:-75;80;86;89;120}"
cmake -S engine/src/cascade3 -B /w/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DCMAKE_INSTALL_RPATH='$ORIGIN' \
  -DSTRATA_CASCADE3_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$archs"
cmake --build /w/build --target strata-cascade3 -j "$(nproc)"
exe=/w/build/strata-cascade3
ver="$("$exe" --version | awk '{print $2}')"
[ -n "$ver" ] || { echo "strata-cascade3 --version returned empty version"; exit 1; }
stage=/w/stage; rm -rf "$stage"; mkdir -p "$stage"
cp "$exe" "$stage/"
cuda=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
echo "{\"version\": \"$ver\", \"shape\": \"cascade3\", \"source\": \"kingdonb/Strata tools/fork/cascade3_release.sh\", \"commit\": \"${COMMIT:-unknown}\", \"archs\": \"$archs\", \"cuda\": \"$cuda\", \"portable\": true}" > "$stage/BUILD.json"
python3 tools/packaging/collect_libs.py --binary "$exe" --search /usr/local/cuda/lib64 --search /usr/lib/x86_64-linux-gnu --out "$stage" --also "libcublasLt.so*" --also "libgomp.so*"
rm -rf /w/out; mkdir -p /w/out
arch_flags=""
IFS=';'
for a in $archs; do arch_flags="$arch_flags --arch sm_$a"; done
unset IFS
# shellcheck disable=SC2086
python3 tools/packaging/package_engine.py --src "$stage" --backend cuda --version "$ver" --out /w/out \
  $arch_flags --arch compute_120 \
  --min-driver nvidia=580.65 --variant cuda13 --platform linux-x86_64 --build-id "${COMMIT:-unknown}+cuda$cuda" \
  --include SYSTEM-LIBS.txt --shape cascade3
for d in /w/out/*/; do python3 tools/packaging/package_engine.py --verify "$d"; python3 tools/packaging/binary_deps.py "$d"; done
ls -la /w/out/*/
