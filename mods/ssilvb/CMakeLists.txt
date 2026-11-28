# SSILVB — Screen Space Indirect Lighting with Visibility Bitmask (Therrien et al. 2023).
# Service-only (gfx/camera/config/ui/resource/log), no game headers or hooks. The mod SDK is
# configured once by the top-level CMakeLists.
add_mod(ssilvb
    FEATURES webgpu
    SOURCES  src/mod.cpp src/capture.cpp
    MOD_JSON mod.json
    RES_DIR  res
)

target_include_directories(ssilvb PRIVATE "${CMAKE_SOURCE_DIR}/common")
find_package(ZLIB REQUIRED)
target_link_libraries(ssilvb PRIVATE ZLIB::ZLIB)
