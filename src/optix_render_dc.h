// The direct callables of the OptiX render build (optix_render_dev.cu; GPU-RT-CORES), in their shader
// binding table order. One list for the device code's ids (DOtDc, render_cuda_dev.cuh), the programs
// (optix_render_dev.cu) and the host's program groups (optix_render.cpp), so the three cannot drift.
//
// Why there are any: OptiX compiles a function holding an OptiX call (a trace, the launch index, a direct
// call) into each of its callers, recursively, whatever `__noinline__` says, so every function on the way
// to a trace is copied into every call site -- 157 M PTX lines for mode R's raygen with none, where the
// module is 0.3 M. A direct callable is a program of its own, which no caller inlines, compiled once.
//
// Why so few: a direct call costs the caller its live registers, saved to local memory and loaded back, and
// that traffic was the shading's time (RT-SHADE, design.md). The functions a walk calls at every vertex --
// light and environment sampling, the interaction, the dielectric step, the medium step -- are inlined into
// the walks, a copy at each of its call sites; the module compiles in about two minutes (the driver caches
// it). What stays a program is the walks themselves: the hero loop and the single-wavelength walk, which the
// raygen calls once a path (under `-herosplit`, once a wavelength where the path splits from its start), and
// the split loop, which runs the hero loop for each wavelength it splits off at a dispersive vertex; a gather
// ray's walks are compiled out with the gathers. So does each stub of what the build compiles out (hair,
// the gathers), whose body traps: a trap that never returns, inlined into a walk or out of line in a plain
// function, moves the warps' reconvergence points (the walks ran 2-3x slower, a few lanes in 32 active); as a
// program of its own it does not.
//
// X(label, function): `label` names the program __direct_callable__<label>; `function` is the body it runs
// (render_cuda_dev.cuh, FT_OT_DC), read only by the device code.
#pragma once

#define FT_OT_DC_LIST(X)                                                                  \
    X(bkRadianceHeroLoop, (bkRadianceHeroLoop_otdc<false, 0>))                           \
    X(bkRadianceHeroLoopSplit, (bkRadianceHeroLoop_otdc<true, 0>))                       \
    X(bkRadiance, (bkRadiance_otdc<0>))                                                  \
    X(bkInteractHair, (bkInteractHair_otdc))                                             \
    X(bkGiGather, (bkGiGather_otdc))                                                     \
    X(bkGiGatherHero, (bkGiGatherHero_otdc))                                             \
    X(bkHairHeroStep, (bkHairHeroStep_otdc))
