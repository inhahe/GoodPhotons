// Spectral -> XYZ -> sRGB. CIE 1931 CMFs via the analytic multi-Gaussian fit
// (Wyman, Sloan, Shirley, JCGT 2013) — accurate and compact, no big data table.
#pragma once
#include <cmath>
#include <cfloat>
#include <algorithm>
#include "linalg.h"

inline double gaussPiece(double x, double mu, double s1, double s2) {
    double t = (x - mu) * ((x < mu) ? s1 : s2);
    return std::exp(-0.5 * t * t);
}
inline double cieX(double w) {
    return 0.362 * gaussPiece(w, 442.0, 0.0624, 0.0374)
         + 1.056 * gaussPiece(w, 599.8, 0.0264, 0.0323)
         - 0.065 * gaussPiece(w, 501.1, 0.0490, 0.0382);
}
inline double cieY(double w) {
    return 0.821 * gaussPiece(w, 568.8, 0.0213, 0.0247)
         + 0.286 * gaussPiece(w, 530.9, 0.0613, 0.0322);
}
inline double cieZ(double w) {
    return 1.217 * gaussPiece(w, 437.0, 0.0845, 0.0278)
         + 0.681 * gaussPiece(w, 459.0, 0.0385, 0.0725);
}

// Wavelength integration range (nm).
constexpr double LAMBDA_MIN = 360.0;
constexpr double LAMBDA_MAX = 830.0;

// Integral of ybar over the range — luminance normaliser so an equal-energy
// spectrum has Y = 1. Computed once.
inline double cieYIntegral() {
    static double v = [] {
        double s = 0;
        for (double w = LAMBDA_MIN; w <= LAMBDA_MAX; w += 1.0) s += cieY(w);
        return s;
    }();
    return v;
}

inline Vec3 xyzToLinearSrgb(const Vec3& xyz) {
    // Standard XYZ (D65) -> linear sRGB matrix.
    return {
         3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z,
        -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z,
         0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z
    };
}

inline double srgbGamma(double c) {
    c = std::max(0.0, c);
    return (c <= 0.0031308) ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

// The tone map's highlight shoulder: a knee `k` on a pixel's brightest channel m, applied to the
// EXPOSED linear colour just before srgbGamma and the 8-bit clamp. At or below the knee the pixel
// is left exactly as it is; above it, all three channels are scaled by one factor -- so the hue is
// kept -- that brings m down the curve
//     y = k + (1-k)(m-k) / ((m-k) + (1-k))
// which leaves the knee with slope 1 and approaches 1 as m grows. Highlights that a hard clip
// flattened to #FFFFFF therefore roll off and keep their colour, while everything below the knee
// encodes to the same bytes as without it. k >= 1 is no shoulder (a plain per-channel clip). An
// infinite m is left alone, to clip to white as it would with no shoulder.
//
// The four tone sites call this: filmToRgb8 and the ANSI -preview (main.cpp) and the rasterizer's
// toneLinearPixel (raster.h). raster_cuda.cu's toneLinear is its device twin, the same
// operations in the same order through explicit round-to-nearest intrinsics so the GPU preview
// stays byte-identical to the CPU one: change one, change the other (-checkrastertone compares
// them bit for bit).
//
// The auto-exposure's target: the level it gives a frame's 99th-percentile brightest channel
// (exposure = kAutoExposureTarget / p99). Every auto-exposure site reads it -- filmToRgb8's
// (autoExposureOf), the ANSI -preview's, the rasterizer's exposeAndEncodeT and its CUDA twin's.
constexpr double kAutoExposureTarget = 0.90;
// The default knee is that level, so the ~99 % of an auto-exposed frame at or below it encode as
// they would with no shoulder; retuning the target moves the knee with it.
constexpr double kToneShoulderDefault = kAutoExposureTarget;
inline void toneShoulder(double& r, double& g, double& b, double k) {
    if (k >= 1.0) return;
    double m = r;                           // comparisons, not std::max: the device twin's NaN
    if (g > m) m = g;                       // handling must be the same, and fmax's is not
    if (b > m) m = b;
    if (!(m > k) || m > DBL_MAX) return;
    const double d = m - k;
    const double w = 1.0 - k;
    const double s = (k + w * d / (d + w)) / m;
    r *= s; g *= s; b *= s;
}
// Whether `k` is a knee a scene or the command line may ask for: in (0, 1), or 1, which is no
// shoulder. (`off` is spelled as a word and stored as 1.)
inline bool toneShoulderKneeOk(double k) { return k > 0.0 && k <= 1.0; }

// Inverse of srgbGamma: decode a display-encoded sRGB channel to linear.
inline double srgbToLinear(double c) {
    c = std::clamp(c, 0.0, 1.0);
    return (c <= 0.04045) ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

// HSV -> RGB. Hue is in [0, 1] (turns), and *wraps*, so a hue swept over a loop
// cycles the whole wheel seamlessly (matches loom's colour convention); s and v
// are clamped to [0, 1]. Returns RGB in [0, 1].
inline Vec3 hsvToRgb(double h, double s, double v) {
    s = std::clamp(s, 0.0, 1.0);
    v = std::clamp(v, 0.0, 1.0);
    h -= std::floor(h);                 // wrap hue into [0, 1)
    double x = h * 6.0;
    int    i = static_cast<int>(std::floor(x)) % 6;
    double f = x - std::floor(x);
    double p = v * (1.0 - s);
    double q = v * (1.0 - s * f);
    double t = v * (1.0 - s * (1.0 - f));
    switch (i) {
        case 0:  return {v, t, p};
        case 1:  return {q, v, p};
        case 2:  return {p, v, t};
        case 3:  return {p, q, v};
        case 4:  return {t, p, v};
        default: return {v, p, q};
    }
}

// HSL -> RGB. Same [0,1] wrapping hue as hsvToRgb; l is lightness (0.5 = the pure
// hue, 1 = white, 0 = black), s and l clamped to [0, 1]. Returns RGB in [0, 1].
inline Vec3 hslToRgb(double h, double s, double l) {
    s = std::clamp(s, 0.0, 1.0);
    l = std::clamp(l, 0.0, 1.0);
    h -= std::floor(h);                 // wrap hue into [0, 1)
    double c = (1.0 - std::abs(2.0 * l - 1.0)) * s;     // chroma
    double x = h * 6.0;
    int    i = static_cast<int>(std::floor(x)) % 6;
    double second = c * (1.0 - std::abs(std::fmod(x, 2.0) - 1.0));
    double m = l - 0.5 * c;
    double r, g, b;
    switch (i) {
        case 0:  r = c; g = second; b = 0;      break;
        case 1:  r = second; g = c; b = 0;      break;
        case 2:  r = 0; g = c; b = second;      break;
        case 3:  r = 0; g = second; b = c;      break;
        case 4:  r = second; g = 0; b = c;      break;
        default: r = c; g = 0; b = second;      break;
    }
    return {r + m, g + m, b + m};
}
