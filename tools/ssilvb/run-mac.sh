#!/bin/sh
# Run at the repository root. Homebrew provides MoltenVK, the Vulkan loader and validation layer.
set -eu
prefix=$(brew --prefix)
build="$PWD/build-ssilvb-tools"
mkdir -p "$build"
if [ ! -d "$build/venv" ]; then uv venv "$build/venv" --python 3.12; fi
uv pip install --python "$build/venv/bin/python" -r tools/ssilvb/requirements.txt
if [ ! -d "$build/wgpu-native/.git" ]; then
    git clone --depth 1 --branch v29.0.1.1 --recurse-submodules --shallow-submodules \
        https://github.com/gfx-rs/wgpu-native.git "$build/wgpu-native"
fi
(cd "$build/wgpu-native" && WGPU_NATIVE_VERSION=v29.0.1.1 cargo +stable build --locked -j 2 \
    --no-default-features --features wgsl,wgc/vulkan-portability)
export WGPU_LIB_PATH="$build/wgpu-native/target/debug/libwgpu_native.dylib"
export DYLD_FALLBACK_LIBRARY_PATH="$prefix/lib"
export VK_DRIVER_FILES="$prefix/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json"
export VK_LAYER_PATH="$prefix/opt/vulkan-validationlayers/share/vulkan/explicit_layer.d"
exec "$build/venv/bin/python" tools/ssilvb/harness.py "${1:-build-harness}"
