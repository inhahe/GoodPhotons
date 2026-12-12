// Progress hook for chunked samples-per-pixel renderers (mode R backward reference,
// mode D BDPT). These renderers accumulate radiance as a SUM over samples, so the
// requested spp can be split into chunks that accumulate into the same buffer without
// changing the result: brightness tracks the sample count and only graininess falls.
//
// A renderer that is handed a non-null SppProgress runs its work in chunks and, after
// each chunk, calls report() with the running SUM film and the spp completed so far.
// The host (main.cpp) uses that to rewrite the output image, print a status line / ANSI
// preview, and decide when to stop (wall-clock budget, noise target, or Ctrl-C). When
// report() returns true the renderer stops after the current chunk. `final` is true on
// the chunk that reaches the requested spp (the converged frame) so the host can do its
// exposure-anchored final write there.
//
// A null SppProgress (or one with no report) means "render all spp in a single shot",
// which is the historical, bit-identical path.
#pragma once
#include <chrono>
#include <climits>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include "scene_film.h"

// A progress poller's pause between reports, which its owner ends at once: wait() sleeps up to
// `d` and returns whether stop() was called, and stop() wakes it. The join that ends a pass waits
// on the poller, so a sleep it could only poll out of would add its own length to every pass
// (mode J's refresh runs hundreds of light passes a render).
struct PollStop {
    bool wait(std::chrono::milliseconds d) {
        std::unique_lock<std::mutex> lk(m_);
        return cv_.wait_for(lk, d, [this] { return stopped_; });
    }
    // ...or up to a time point (the steady clock's).
    bool waitUntil(std::chrono::steady_clock::time_point t) {
        std::unique_lock<std::mutex> lk(m_);
        return cv_.wait_until(lk, t, [this] { return stopped_; });
    }
    void stop() {
        { std::lock_guard<std::mutex> lk(m_); stopped_ = true; }
        cv_.notify_all();
    }
private:
    std::mutex m_;
    std::condition_variable cv_;
    bool stopped_ = false;
};

// The key of a pixel's camera sample, which seeds its random stream on the device as on the host
// (backward.h): the sample's ABSOLUTE index -- the count of the pixel's samples before it, in this
// render and any it resumes -- times the image's pixel count, plus the pixel. However a render is
// split into calls, resumes and chunks, a sample keeps its key, so a resumed render is the
// uninterrupted one; no two samples of an image share one; and every pixel's first sample comes
// before any pixel's second (-checkjsurfw's tap records the first n keys).
#ifdef __CUDACC__
__host__ __device__
#endif
inline long long sampleKey(long long absIdx, long long nPix, long long pix) { return absIdx * nPix + pix; }

// `nPix`, the key's multiplier for an image of that many pixels whose samples' absolute indices run
// below `sampleEnd`, checked: a render whose keys would pass the int64 range is refused rather than
// given streams that collide.
inline long long sampleKeyPixels(long long nPix, long long sampleEnd) {
    if (nPix <= 0 || sampleEnd < 0 || sampleEnd > LLONG_MAX / nPix)
        throw std::runtime_error("the render's sample keys would overflow: " + std::to_string(sampleEnd) +
                                 " samples a pixel at " + std::to_string(nPix) + " pixels");
    return nPix;
}

struct SppProgress {
    // report(sumFilm, sppDone, final) -> stop?
    //   sumFilm : accumulated SUM over sppDone samples (display divides by sppDone)
    //   sppDone : samples-per-pixel completed so far
    //   final   : true when sppDone has reached the requested spp target
    // Return true to stop after the current chunk (host requested an early stop).
    std::function<bool(const Film& sumFilm, long long sppDone, bool final)> report;

    // The absolute index of the call's first sample (mode R / D / W / P disk resume, mode P's
    // batches): the count of samples a pixel already holds, so the call draws the samples after
    // them -- the samples' keys (sampleKey). 0 = fresh render.
    long long sampleBase = 0;

    // Where a mode-J render under the wall-clock refresh keeps the count of light-side
    // realizations its film holds, the loaded ones included, so the checkpoint the reporter
    // writes records it (main.cpp kLightEpochTag). Null: nobody keeps one.
    long long* lightEpochs = nullptr;

    // The render ends on the clock (-time, -forever, or -noise where it is not a sample count), so
    // it has no total to split: cpuSppChunks then sizes its chunks by the clock even under
    // -radcache, whose fixed schedule needs one.
    bool clockEnds = false;

    // Set by a light-side refresh loop (modes J and M) that stopped short because a refresh
    // traced nothing: the caller then reports a failed render, not a finished one. Null: no one
    // asks.
    bool* failed = nullptr;

    // When the -time budget runs out; the clock's epoch (the default) for no budget. `report`
    // still decides every stop, but it is asked only between chunks, and a GPU mode D/J chunk is
    // at least one sample of the whole frame -- minutes, on a costly scene. So gpuSppChunks cuts
    // the chunk in flight at this moment and drops it, as a -stop does, once this session has a
    // sample of its own in the film (`sessionSpp` or this call's): the first sample a session
    // renders is finished, or a render would have no image and a resumed session, sliced shorter
    // than a sample, would never add one. A refresh loop's epochs pass on their caller's.
    std::chrono::steady_clock::time_point deadline{};
    // Of `sampleBase`, the samples this session has already put in the caller's film -- a
    // refresh loop's earlier epochs -- as against a resumed checkpoint's.
    long long sessionSpp = 0;

    // A call that learns its length from its first chunk: mode J's epoch 0, which prices a sample
    // on it before it knows how many to render, so the samples it then runs on to need no second
    // call (on the device, another upload of every map). Asked by the chunkers after each chunk
    // lands, before `report`, with the samples the call holds; returns how many it renders in all,
    // held between those and the call's spp. A call with a span renders one sample first, whatever
    // FTRACE_CHUNK_SPP says, so its length never depends on the chunking. Null: all of them.
    std::function<long long(long long sppDone)> span;

    // Mode J on the device under -beamepochs: one surface-photon realization a sample, each salted
    // by the sample's absolute index alone (renderBdptCuda's surfBlock), so every frame of a
    // flight draws them for the same samples, however its calls and chunks fall. Off: a
    // realization covers the block of samples the device's counts size.
    bool surfPerSample = false;
};

// Progress through a phase that has NO pixels yet.
//
// SppProgress can only exist once there is a film to hand back, which in mode M is the
// GATHER — but a showcase mode-M render spends most of its wall clock BEFORE that, in the
// photon deposit and the map/beam builds. Those phases used to be one long silence: the
// live window sat on a frozen "tracing photons…" caption for however many minutes the
// deposit took, which is indistinguishable from a wedged render, and the console said
// nothing either. StageProgress is the hook that makes them legible.
//
// `text` names the phase; `done`/`total` measure progress within it and are both 0 when
// the phase has no meaningful measure (a BVH build). Reporting is best-effort and purely
// informational — unlike SppProgress::report there is no return value, because a stage is
// stopped through the ordinary ft::stopRequested() flag, not by the reporter.
struct StageProgress {
    // `partial`, when non-null, is a PARTIALLY-FILLED film the host should draw instead of
    // the dark placeholder, normalised by `divisor` (the samples every COVERED pixel holds;
    // the pixels the phase has not reached yet are still zero, so the image fills in as it
    // goes). Pass nullptr from a phase that has no pixels at all — a deposit or a BVH build.
    //
    // This exists because "no pixels yet" was only ever true of the deposit and the map
    // builds. A mode-M GATHER has a film from its first launch, but the SppProgress that
    // would show it only fires on a COMPLETE chunk, and a chunk is one whole spp: measured
    // on gallery_rain with -beams that is ~30 minutes, so the window sat on a dark
    // placeholder for half an hour with a render in perfect health behind it. Naming the
    // phase in the title fixed the "is it wedged?" question; it did not give back the thing
    // the live window is FOR, which is watching the image arrive.
    std::function<void(const char* text, long long done, long long total,
                       const Film* partial, double divisor)> report;

    // Progress from INSIDE a single unit of work, where no honest rate exists.
    //
    // Same caption and same throttles as `report`, but it prints no rate and no ETA, and — the
    // reason it is a separate entry point rather than a flag — it does not feed the trailing
    // rate window at all. Call it while a long operation is still running; call `report` when
    // one completes.
    //
    // The mode-M gather is why. At 960x540 it is ONE kernel launch per spp, so `report` fired
    // exactly once per spp and the caption sat at 0% for the whole launch. A device-side
    // counter now exposes retired samples mid-launch — but that curve is steeply CONVEX,
    // because the kernel is wildly divergent and most threads retire long before the handful
    // of rays crossing the thickest cloud do. Measured on gallery_rain: 39% of the frame in
    // the first minute, 10% in the second, 1% in the third. Fed to the trailing window that
    // collapsed the reported rate to 145/s and put the ETA at ~59 min with about one minute
    // actually left; fed to a cumulative average it under-reads instead, because extrapolating
    // linearly from the fast opening cannot see the tail coming. NEITHER estimator survives a
    // convex curve, and the same convexity would poison the rate for the per-launch reports
    // that come after it. So the honest thing — the same judgement the `rate > 0` branch of
    // `report` already makes — is to show the percentage and the clock and admit there is no
    // usable ETA. The percentage is what answers "is it wedged?", which is the whole point.
    std::function<void(const char* text, long long done, long long total)> reportLive;

    // True when a `partial` would actually be DRAWN if one were supplied now.
    //
    // The renderer must ask before assembling one, because on the GPU that means a
    // device->host copy of the whole film. The window refreshes at ~4 Hz and a slice can be
    // far shorter than that, so without this gate the copy would run many times per frame
    // painted. A host with no live window answers false forever and pays nothing.
    std::function<bool()> wantFilm;

    // Re-base the elapsed clock (and the log/window throttles) to NOW.
    //
    // `report`'s rate and ETA are done/elapsed and (total-done)/rate, measured from when the
    // StageProgress was made — which is correct for the FIRST phase it covers and wrong for
    // every one after it, because each later phase starts with `done` back at 0 while
    // `elapsed` still carries all its predecessors. One StageProgress spans the deposit, the
    // map builds and the gather, so without this the gather's first line would report a rate
    // divided by the deposit's minutes and an ETA to match. Call it when a phase begins.
    std::function<void()> reset;
};

// NARRATION GATE FOR A LIGHT-SIDE REFRESH EPOCH (0.253.0).
//
// Set by the mode-J and mode-M refresh loops for every epoch AFTER the first, cleared again as
// soon as that epoch's pass returns. The GPU paths narrate the SHAPE of the caches they build
// — the adaptive gather radius they settled on, the caustic map's population, the aimed pass's
// yield, the beam map's sub-beam and BVH counts. That shape is a property of the whole render,
// not of one epoch: a refresh redraws the map, it does not re-size it (and since 0.253.0 the
// radii are literally pinned — see PmRadiiPin in render_cuda.h). So reprinting it per refresh
// wedges a paragraph of unchanging text between every pair of progress lines, and on a cheap
// scene that refreshes every second or so it buries the -interval status entirely.
//
// This is the device twin of the `quiet` argument the CPU paths already pass to buildBeamMap.
// It lives HERE rather than in render_cuda.h for one reason: mode J's epoch loop is ordinary
// host code with the CUDA call buried inside renderEpoch, so it sets the flag from outside any
// #ifdef HAVE_CUDA and a CPU-only build has to still compile. A CPU-only build simply has
// nothing that reads it.
inline bool g_gpuQuietRebuild = false;
