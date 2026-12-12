// OptiX's loading: see optix_core.h.
#ifndef NOMINMAX
#define NOMINMAX   // optix_stubs.h brings <windows.h>, whose min/max macros would eat std::max
#endif
#include "optix_core.h"

#include <cstdlib>

#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

namespace optixcore {

namespace {
bool g_usedCuda = false;
}  // namespace

bool init(std::string& err) {
    static bool tried = false, ok = false;
    static std::string why;
    if (!tried) {
        tried = true;
        if (cudaFree(nullptr) != cudaSuccess) {
            why = "no CUDA device";
        } else {
            g_usedCuda = true;
            const OptixResult r = optixInit();
            if (r != OPTIX_SUCCESS)
                why = std::string("optixInit failed (") + std::to_string((int)r) +
                      "): the display driver's OptiX did not load";
            else
                ok = true;
        }
    }
    if (!ok) err = why;
    return ok;
}

bool usedCuda() { return g_usedCuda; }

bool envSet(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && *v != '0';
}

}  // namespace optixcore
