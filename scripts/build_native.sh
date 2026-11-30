#!/usr/bin/env bash
# Compile the two C++/SIMD native cores (`mgm_simd` and `rpctri_turbo`) on Linux / WSL2.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
detected_cpus="$(nproc)"
default_jobs="$(( detected_cpus > 1 ? detected_cpus / 2 : 1 ))"
jobs="${FSP3D_BUILD_JOBS:-${default_jobs}}"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Native C++ cores must be compiled on Linux or WSL2." >&2
  exit 1
fi
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export PATH="${CONDA_PREFIX}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
  export CMAKE_PREFIX_PATH="${CONDA_PREFIX}"
  export PKG_CONFIG_PATH="${CONDA_PREFIX}/lib/pkgconfig:${CONDA_PREFIX}/share/pkgconfig"
  unset CMAKE_FIND_ROOT_PATH
fi

mgm_source="${root}/fsp3d/native/mgm_simd"
cmake --fresh -S "${mgm_source}" -B "${mgm_source}/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build "${mgm_source}/build" --parallel "${jobs}"
ctest --test-dir "${mgm_source}/build" --output-on-failure

tri_source="${root}/fsp3d/native/rpctri_turbo"
cmake --fresh -S "${tri_source}" -B "${tri_source}/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRPCTRI_TURBO_PYTHON=ON -DRPCTRI_TURBO_TESTS=ON -DRPCTRI_TURBO_BENCH=OFF \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build "${tri_source}/build" --parallel "${jobs}"
ctest --test-dir "${tri_source}/build" --output-on-failure

echo "Native build complete:"
"${mgm_source}/build/mgm" --version
PYTHONPATH="${tri_source}/python" python -c \
  "import rpctri_turbo; print('rpctri_turbo SIMD kernel:', rpctri_turbo.active_kernel())"
