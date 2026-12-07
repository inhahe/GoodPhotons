// The direct callables of the OptiX render build (optix_render_dev.cu; GPU-RT-CORES), in their shader
// binding table order. One list for the device code's ids (DOtDc, render_cuda_dev.cuh), the programs
// (optix_render_dev.cu) and the host's program groups (optix_render.cpp), so the three cannot drift.
//
// Why there are any: OptiX compiles a function holding an OptiX call (a trace, the launch index, a direct
// call) into each of its callers, recursively, whatever `__noinline__` says, so every function on the way
// to a trace would be copied into every call site -- 157 M PTX lines for mode R's raygen, where the module
// is 0.3 M. A direct callable is a program of its own, which no caller inlines: these are the heaviest
// functions on the tracing paths, each called through its dispatcher (dOtCall), each compiled once.
//
// X(label, function): `label` names the program __direct_callable__<label>; `function` is the body it runs
// (render_cuda_dev.cuh, FT_OT_DC), read only by the device code. A template's instances are consecutive,
// in the order its dispatcher computes (dOtDcOf).
#pragma once

#define FT_OT_DC_LIST(X)                                                                  \
    X(bkRadianceHeroLoop_0_0, (bkRadianceHeroLoop_otdc<false, 0>))                       \
    X(bkRadianceHeroLoop_0_1, (bkRadianceHeroLoop_otdc<false, 1>))                       \
    X(bkRadianceHeroLoop_1_0, (bkRadianceHeroLoop_otdc<true, 0>))                        \
    X(bkRadianceHeroLoop_1_1, (bkRadianceHeroLoop_otdc<true, 1>))                        \
    X(bkRadiance_0, (bkRadiance_otdc<0>))                                                \
    X(bkRadiance_1, (bkRadiance_otdc<1>))                                                \
    X(bkInteract_0, (bkInteract_otdc<false>))                                            \
    X(bkInteract_1, (bkInteract_otdc<true>))                                             \
    X(bkInteractHair, (bkInteractHair_otdc))                                             \
    X(bkGiGather, (bkGiGather_otdc))                                                     \
    X(bkGiGatherHero, (bkGiGatherHero_otdc))                                             \
    X(bkNeeLight, (bkNeeLight_otdc))                                                     \
    X(bkNeeLightHero, (bkNeeLightHero_otdc))                                             \
    X(bkNeeEnv, (bkNeeEnv_otdc))                                                         \
    X(bkNeeEnvHero, (bkNeeEnvHero_otdc))                                                 \
    X(bkNeeVolumeHero, (bkNeeVolumeHero_otdc))                                           \
    X(bkNeeEnvVolumeHero, (bkNeeEnvVolumeHero_otdc))                                     \
    X(bkHairHeroStep, (bkHairHeroStep_otdc))                                             \
    X(bkMediumHeroStep, (bkMediumHeroStep_otdc))                                         \
    X(dDielectricStep, (dDielectricStep_otdc))                                           \
    X(bkEmitterGeom, (bkEmitterGeom_otdc))
