// What ftrace's OptiX translation units share beyond loading OptiX (optix_core.h): device memory
// owned by an object, and an OptiX or CUDA call's failure as a message. Includes OptiX's headers,
// so only those units (optix_denoise.cpp, optix_trace.cpp, optix_bench.cpp) include it.
#pragma once

#include <cuda_runtime.h>
#include <optix.h>
#include <optix_stubs.h>

#include <cstddef>
#include <string>

namespace optixcore {

// True when `r` succeeded; otherwise false, with "<what>: <OptiX's name for the error>" in `err`.
inline bool check(OptixResult r, const char* what, std::string& err) {
    if (r == OPTIX_SUCCESS) return true;
    err = std::string(what) + ": " + optixGetErrorName(r);
    return false;
}
// The same for a CUDA runtime call.
inline bool check(cudaError_t r, const char* what, std::string& err) {
    if (r == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(r);
    return false;
}

// Device memory freed with its owner (moved, never copied). `p` is null and `bytes` 0 while it
// holds nothing.
struct DevBuf {
    CUdeviceptr p = 0;
    size_t bytes = 0;

    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) { o.p = 0; o.bytes = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            release();
            p = o.p;
            bytes = o.bytes;
            o.p = 0;
            o.bytes = 0;
        }
        return *this;
    }
    ~DevBuf() { release(); }

    void release() {
        if (p) cudaFree(reinterpret_cast<void*>(p));
        p = 0;
        bytes = 0;
    }
    // `n` bytes in place of what it held (at least one, so `p` is never null after a success).
    bool alloc(size_t n, std::string& err) {
        release();
        void* q = nullptr;
        if (!check(cudaMalloc(&q, n ? n : 1), "cudaMalloc", err)) return false;
        p = reinterpret_cast<CUdeviceptr>(q);
        bytes = n;
        return true;
    }
    // A copy of `n` bytes of host memory at `src`, in place of what it held.
    bool upload(const void* src, size_t n, std::string& err) {
        return alloc(n, err) &&
               check(cudaMemcpy(reinterpret_cast<void*>(p), src, n, cudaMemcpyHostToDevice), "cudaMemcpy", err);
    }
    template <class T>
    T* as() const { return reinterpret_cast<T*>(p); }
};

}  // namespace optixcore
