// The round-cone test's band overlap, shared by its two twins -- curve.h curveSegCrossings (the host's, and
// -checkcurve's float instantiation) and render_cuda_dev.cuh intersectCurveSeg (the device's) -- so the tolerance
// -checkcurve section 6 validates is the one the GPU runs.
//
// Each piece of the hull (the lateral cone, the cap at p0, the cap at p1) accepts a crossing whose axial
// coordinate y lies within this of its own range, so a crossing at a cap's rim, which the cap's root and the lateral
// root each place a rounding apart, is offered by one or both rather than by neither. y's terms are of the order of
// the segment's length squared (m0), so the overlap is this many ulps of it, at the scalar's own epsilon.
#pragma once

#include <cfloat>

#define FT_CURVE_BAND_ULPS 64
#define FT_CURVE_BAND_TOL(S, m0) \
    ((m0) * (S)FT_CURVE_BAND_ULPS * (S)(sizeof(S) == sizeof(float) ? FLT_EPSILON : DBL_EPSILON))
