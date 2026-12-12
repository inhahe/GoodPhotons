// OptiX's loading, shared by ftrace's users of it (the denoiser, optix_denoise.h; the tracer,
// optix_trace.h): optixInit once a process, and the one copy of the function table it fills
// (optix_function_table_definition.h, which only one translation unit may include).
#pragma once

#include <string>

namespace optixcore {

// Load the display driver's OptiX, once; the verdict is kept. False, with the reason in `err`,
// when there is no CUDA device or the driver's OptiX does not load (a driver older than the
// headers' ABI needs).
bool init(std::string& err);

// Whether init() has touched CUDA, making the device's primary context current.
bool usedCuda();

// Whether environment switch `name` is on: set, and neither empty nor starting with '0'.
bool envSet(const char* name);

}  // namespace optixcore
