// -rtbench: OptiX's traversal on the RT cores against the CUDA walk the renderer traces by
// (GPU-RT-CORES in known-issues.md), on the same rays through the same scene.
//
// Three sets of rays: the camera's (one through each pixel's centre), a cosine bounce from each
// surface those meet, and a shadow ray from each such surface to a point drawn in the scene's box.
// Each set is traced `reps` times by both, paired within a repetition (which goes first alternates)
// after a launch of each to warm up, and the hits compared: what each found, and where they differ.
// Built only with OptiX's headers (HAVE_OPTIX); in its own translation unit, so they stay out of main.cpp.
#pragma once

struct Scene;
struct Camera;

// Run the benchmark for `cam` at resX x resY; returns the process's exit code (0 measured, 2 when
// OptiX cannot trace the scene or the GPU is not there).
int rtBenchReport(const Scene& scene, const Camera& cam, int resX, int resY, int reps);
