// What a render may reach that the OptiX render build's stack holds only for a render that can (a mask:
// DOtCommon::reach; the host's optixrender::kReach*, the device's gpu::kOtReach*, take these values): the split loops
// of a render that splits at dispersion (-herosplit), the hair code, the forward trace's camera splats, BDPT's deep
// vertex stacks, mode J's merges, the `cavity` probe, the gradient-index (GRIN) march and mode W's gathers. Each
// direct callable's list entry names one (optix_render_dc.h, which says what they are for), MERGE_DEEP and GI_SPLIT
// both of their bits. A header of their own, so the CUDA units, which take gpu::kOtReach* from them, do not depend
// on the callable lists.
#pragma once

#define FT_OT_REACH_NONE 0
#define FT_OT_REACH_SPLIT 1
#define FT_OT_REACH_HAIR 2
#define FT_OT_REACH_CAMERAS 8
#define FT_OT_REACH_DEEP 16
#define FT_OT_REACH_MERGE 32
#define FT_OT_REACH_MERGE_DEEP 48
#define FT_OT_REACH_CAVITY 64
#define FT_OT_REACH_GRIN 128
#define FT_OT_REACH_GI 256          // mode W's gathers and their rays' walks
#define FT_OT_REACH_GI_SPLIT 257    // a gather ray's split loop: both bits
// The reaches whose callables a family split by reach (FT_OT_FAMILY_SPLITS) keeps in its base module rather than a
// module of their own: a small callable every one of its programs may call, whose frame only the stack heeds.
#define FT_OT_REACH_IN_BASE FT_OT_REACH_CAVITY
