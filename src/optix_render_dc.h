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
// the split loop, which runs the hero loop for each wavelength it splits off at a dispersive vertex. Mode W's
// gathers are programs too (reach GI), and so are their rays' walks -- the same three a depth further (GiDepth 1),
// which a gather runs a ray each: inlined, each gather would hold a second whole walk. A trap that never returns,
// inlined into a walk or out of line in a plain function, moves the warps' reconvergence points (the walks ran 2-3x
// slower, a few lanes in 32 active), so a stub of what a build compiled out was a program of its own.
//
// Every family's list holds the `cavity` probe (dCavityAt, reach CAVITY): a walk calls it where it gets a hit whose
// material reads `cavity` (render_cuda_dev.cuh, dFillCavity), as the probe traces and a fill at the patterns'
// reading would copy every shading helper into each walk. The families whose walks bend rays -- the backward walk's,
// the forward trace's and the gathers', none of them split by reach -- hold the gradient-index march (dGrinMarch,
// reach GRIN), which traces a ray a step: inlined, a copy at each of the walks' call sites; BDPT's and VCM's modes
// refuse such a scene (main.cpp, modeRendersGrin).
//
// X(label, function, reach): `label` names the program __direct_callable__<label>; `function` is the body it runs
// (render_cuda_dev.cuh, FT_OT_DC), read only by the device code; `reach` what a render must reach to call it
// (FT_OT_REACH_<reach>, optix_reach.h): a render that cannot has a stack that leaves its frames out, and in a family
// split by reach its module is its own.
//
// A list a family of programs: each is compiled from optix_render_dev.cu on its own (FT_OT_FAMILY), its module
// loaded when a render first wants it -- the backward walk's (mode R's raygen, __raygen__backward), the forward
// trace's (the photon passes', __raygen__forward), the gathers' (mode M's camera side, __raygen__gather, and
// mode S's, __raygen__sppmVisible and __raygen__sppmGather), BDPT's (modes D's and J's, __raygen__bdpt, and
// mode J's surface light pass, __raygen__jsLight) and VCM's (mode U's light and camera passes, __raygen__vcmLight
// and __raygen__vcmCamera).
// FT_OT_DC_LIST is the family's being compiled; FT_OT_DC_LIST_OTHER the others', whose dispatchers the device code
// still declares (never called there).
#pragma once

#include "optix_reach.h"   // a list entry's reach: FT_OT_REACH_<reach>

#define FT_OT_FAMILY_BACKWARD 0
#define FT_OT_FAMILY_FORWARD 1
#define FT_OT_FAMILY_GATHER 2
#define FT_OT_FAMILY_BDPT 3
#define FT_OT_FAMILY_VCM 4
#ifndef FT_OT_FAMILY
#define FT_OT_FAMILY FT_OT_FAMILY_BACKWARD
#endif

#define FT_OT_DC_LIST_BACKWARD(X)                                                         \
    X(bkRadianceHeroLoop, (bkRadianceHeroLoop_otdc<false, 0>), NONE)                     \
    X(bkRadianceHeroLoopSplit, (bkRadianceHeroLoop_otdc<true, 0>), SPLIT)                \
    X(bkRadiance, (bkRadiance_otdc<0>), NONE)                                            \
    X(bkInteractHair, (bkInteractHair_otdc), HAIR)                                       \
    X(bkGiGather, (bkGiGather_otdc), GI)                                                 \
    X(bkGiGatherHero, (bkGiGatherHero_otdc), GI)                                         \
    X(bkHairHeroStep, (bkHairHeroStep_otdc), HAIR)                                       \
    X(bkCavity, (dCavityAt_otdc), CAVITY)                                                \
    X(bkGrin, (dGrinMarch_otdc), GRIN)                                                   \
    X(bkRadianceGi, (bkRadiance_otdc<1>), GI)                                            \
    X(bkRadianceHeroLoopGi, (bkRadianceHeroLoop_otdc<false, 1>), GI)                     \
    X(bkRadianceHeroLoopSplitGi, (bkRadianceHeroLoop_otdc<true, 1>), GI_SPLIT)

// The forward trace's: a photon's walk, the single-wavelength one and the hero bundle's, each a program as the
// backward walks are (shadeStep, which each calls at every bounce, inlined into it); and the splats to the
// cameras, which a walk calls from a dozen sites: inlined, each site's copy of the camera connections made the
// walks 16 M PTX lines. A splat's dispatcher makes no call where there is no camera (a photon pass). The
// specular splat (fwCamSpecular) queues its connections for kSphConnect (dSpecAsk): its connectors, compiled in,
// took OptiX over a quarter of an hour.
#define FT_OT_DC_LIST_FORWARD(X)                                                          \
    X(fwPhoton, (fwPhoton_otdc), NONE)                                                   \
    X(fwPhotonHero, (traceHeroPhoton_otdc), NONE)                                        \
    X(fwSplatSurface, (splatSurfaceAll_otdc), CAMERAS)                                   \
    X(fwSplatSurfaceHero, (splatSurfaceAllHero_otdc), CAMERAS)                           \
    X(fwSplatSurfaceHair, (splatSurfaceAllHair_otdc), CAMERAS)                           \
    X(fwSplatVolume, (splatVolumeAll_otdc), CAMERAS)                                     \
    X(fwCamSpecular, (camSpecularSplatAllVtxN_otdc), CAMERAS)                            \
    X(fwCavity, (dCavityAt_otdc), CAVITY)                                                \
    X(fwGrin, (dGrinMarch_otdc), GRIN)

// The photon map's gather: the camera's walk to its gathering surfaces, a program as the backward walks are; and
// the footprint's coverage, which the walk calls from four sites -- inlined, each copied the footprint's walks
// and their crossing queries, a quarter more code than the gather without them (and its first launch waited).
// Mode S's visible points (sppmVisibleSamples) are one too: in their raygen their frame was the continuation's,
// which every launch of the family reserves on top of the deepest chain.
#define FT_OT_DC_LIST_GATHER(X)                                                           \
    X(gaGather, (dPhotonGather_otdc), NONE)                                              \
    X(gaCoverage, (dGatherCoverage_otdc), NONE)                                          \
    X(gaSppmVisible, (sppmVisibleSamples_otdc), NONE)                                    \
    X(gaCavity, (dCavityAt_otdc), CAVITY)                                                \
    X(gaGrin, (dGrinMarch_otdc), GRIN)

// BDPT's (modes D and J): a sample of each instantiation (bdSample, render_cuda_bdpt.cuh; mode D's scalar and hero
// bundle and mode J's merges, each at the default stack and at the deep one), each a program whose frame holds its
// vertex stacks -- the deep ones' only in a deep render's stack (DEEP), the merges' only in mode J's (MERGE), each
// in a module of its own (FT_OT_FAMILY_SPLITS) -- with the connections it makes, which it calls a hundred times a
// sample, inlined into it; the subpaths' walk (dRandomWalk), which each subpath calls once or twice, a program
// rather than a copy in each; the point merges' footprint (dSurfFootprint: its probes' crossing queries), as the
// gather's coverage is; and mode J's surface light pass's subpath (jsLightPath, __raygen__jsLight's), its vertex
// stack in its frame as the samples' are, at each depth.
#define FT_OT_DC_LIST_BDPT(X)                                                             \
    X(bdWalk, (dRandomWalk_otdc), NONE)                                                  \
    X(bdSample, (bdSample_otdc<0, BDPT_MAXDEPTH, false>), NONE)                          \
    X(bdSampleHero, (bdSample_otdc<BDPT_NSEC, BDPT_MAXDEPTH, false>), NONE)              \
    X(bdSampleDeep, (bdSample_otdc<0, BDPT_DEEPDEPTH, false>), DEEP)                     \
    X(bdSampleHeroDeep, (bdSample_otdc<BDPT_NSEC, BDPT_DEEPDEPTH, false>), DEEP)         \
    X(bdSampleJ, (bdSample_otdc<0, BDPT_MAXDEPTH, true>), MERGE)                         \
    X(bdSampleJDeep, (bdSample_otdc<0, BDPT_DEEPDEPTH, true>), MERGE_DEEP)               \
    X(bdFootprint, (dSurfFootprint_otdc), MERGE)                                         \
    X(jsLight, (jsLightPath_otdc<BDPT_MAXDEPTH>), MERGE)                                 \
    X(jsLightDeep, (jsLightPath_otdc<BDPT_DEEPDEPTH>), MERGE_DEEP)                       \
    X(bdCavity, (dCavityAt_otdc), CAVITY)

// Mode U's (VCM): its light pass is its raygen's work (vcmLightSamples, render_cuda_dev2.cuh), its walk inlined
// there; its camera pass a path a call (vcmCameraPath, the single wavelength's and the hero bundle's), a program
// whose frame holds the walk's state as BDPT's sample's does -- inlined into its raygen, the walk's state spilled
// to the continuation stack, and the pass ran 1.5x the CUDA kernel's time; and its inline merges' footprint
// (dSurfFootprint: its probes' crossing queries), a program as BDPT's is.
#define FT_OT_DC_LIST_VCM(X)                                                              \
    X(vcFootprint, (dSurfFootprint_otdc), NONE)                                          \
    X(vcCamera, (vcmCameraPath_otdc<0>), NONE)                                           \
    X(vcCameraHero, (vcmCameraPath_otdc<BDPT_NSEC>), NONE)                               \
    X(vcCavity, (dCavityAt_otdc), CAVITY)

// Whether family `f`'s programs answer the footprint walk's crossing queries (kOtCrossing; optix_render_dev.cu's
// FT_OT_CROSSINGS, the host's FamilyDesc::triAnyHit): every family whose code reaches the footprint
// (dWalkSegment, dFaceKindsAt): the gather's, BDPT's (mode J's point merges' footprint, dSurfFootprint) and VCM's
// (mode U's inline merges' footprint). A family that reaches it unnamed here fails when its module is created, on
// the unresolved dOtTraceFaceKinds.
#define FT_OT_FAMILY_CROSSINGS(f) \
    ((f) == FT_OT_FAMILY_GATHER || (f) == FT_OT_FAMILY_BDPT || (f) == FT_OT_FAMILY_VCM)
// Whether family `f`'s programs answer a camera leg's occlusion query through the faces light passes straight on
// (kOtPassStraight; occludedGeometry's skipPassThrough): the forward trace's, whose camera splats walk such legs.
// Another family's occludedGeometry traps on one. Either kind of family puts the any-hit program
// (__anyhit__filter) on its plain triangles' hit group.
#define FT_OT_FAMILY_PASS_STRAIGHT(f) ((f) == FT_OT_FAMILY_FORWARD)
// Whether family `f`'s module is split by reach: a module a reach among its callables' (optix_render_dev.cu's
// FT_OT_PART), the base's (FT_OT_REACH_NONE) also holding its raygens and its hit, miss and exception programs, so
// a render's pipeline links -- and its launches reserve the largest frame of -- only the callables it can reach.
// A launch reserves its modules' largest frame beside its stack, linked or not: BDPT's are mode J's deep samples'
// 55.4 KB against mode D's 14.7. The others' reach-only frames are no larger than their base's, or nearly.
#define FT_OT_FAMILY_SPLITS(f) ((f) == FT_OT_FAMILY_BDPT)

#if FT_OT_FAMILY == FT_OT_FAMILY_FORWARD
#define FT_OT_DC_LIST FT_OT_DC_LIST_FORWARD
#define FT_OT_DC_LIST_OTHER(X) \
    FT_OT_DC_LIST_BACKWARD(X) FT_OT_DC_LIST_GATHER(X) FT_OT_DC_LIST_BDPT(X) FT_OT_DC_LIST_VCM(X)
#elif FT_OT_FAMILY == FT_OT_FAMILY_GATHER
#define FT_OT_DC_LIST FT_OT_DC_LIST_GATHER
#define FT_OT_DC_LIST_OTHER(X) \
    FT_OT_DC_LIST_BACKWARD(X) FT_OT_DC_LIST_FORWARD(X) FT_OT_DC_LIST_BDPT(X) FT_OT_DC_LIST_VCM(X)
#elif FT_OT_FAMILY == FT_OT_FAMILY_BDPT
#define FT_OT_DC_LIST FT_OT_DC_LIST_BDPT
#define FT_OT_DC_LIST_OTHER(X) \
    FT_OT_DC_LIST_BACKWARD(X) FT_OT_DC_LIST_FORWARD(X) FT_OT_DC_LIST_GATHER(X) FT_OT_DC_LIST_VCM(X)
#elif FT_OT_FAMILY == FT_OT_FAMILY_VCM
#define FT_OT_DC_LIST FT_OT_DC_LIST_VCM
#define FT_OT_DC_LIST_OTHER(X) \
    FT_OT_DC_LIST_BACKWARD(X) FT_OT_DC_LIST_FORWARD(X) FT_OT_DC_LIST_GATHER(X) FT_OT_DC_LIST_BDPT(X)
#else
#define FT_OT_DC_LIST FT_OT_DC_LIST_BACKWARD
#define FT_OT_DC_LIST_OTHER(X) \
    FT_OT_DC_LIST_FORWARD(X) FT_OT_DC_LIST_GATHER(X) FT_OT_DC_LIST_BDPT(X) FT_OT_DC_LIST_VCM(X)
#endif
