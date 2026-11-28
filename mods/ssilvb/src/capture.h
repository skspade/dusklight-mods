#pragma once
#include "mods/svc/config.h"
#include "mods/svc/gfx.h"

namespace capture {
ModResult initialize(const GfxDeviceInfo &device, ConfigVarHandle setting);
void begin(); // Game thread, just before the effect's first resolve.
void after_composite(WGPUTexture raw, WGPUTexture filtered, bool comparable,
                     uint32_t phase);
void shutdown();
} // namespace capture
