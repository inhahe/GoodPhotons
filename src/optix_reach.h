// What a render may reach that the OptiX render build's stack holds only for a render that can (a mask:
// DOtCommon::reach; the host's optixrender::kReach*, the device's gpu::kOtReach*, take these values): the split loops
// of a render that splits at dispersion (-herosplit), the hair code, the forward trace's camera splats, BDPT's deep
// vertex stacks and mode J's merges. Each direct callable's list entry names one (optix_render_dc.h, which says what
// they are for), MERGE_DEEP both of its bits. A header of their own, so the CUDA units, which take gpu::kOtReach*
// from them, do not depend on the callable lists.
#pragma once

#define FT_OT_REACH_NONE 0
#define FT_OT_REACH_SPLIT 1
#define FT_OT_REACH_HAIR 2
#define FT_OT_REACH_CAMERAS 8
#define FT_OT_REACH_DEEP 16
#define FT_OT_REACH_MERGE 32
#define FT_OT_REACH_MERGE_DEEP 48
