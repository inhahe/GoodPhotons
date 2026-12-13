// Binned-SAH bounding volume hierarchy over an arbitrary primitive list.
// The BVH stores only bounding boxes and a primitive-index permutation; the
// caller supplies a leaf callback that intersects the actual primitive. This
// keeps the acceleration structure decoupled from primitive types (tris/spheres
// today, meshes tomorrow). It must not change the image vs the linear scan.
#pragma once
#include <array>
#include <vector>
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <atomic>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "linalg.h"
#include "geometry.h"
#include "parallel.h"    // ft::stopRequested — cooperative `-stop` during a long build

// Read once: a scene builds many trees and getenv is not free in a loop.
inline bool bvhTimeEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("FTRACE_BVH_TIME");
        return e && *e && *e != '0';
    }();
    return on;
}

// FTRACE_BVH_THREADS=<n> caps the build's thread count, for scaling measurements. 0/unset =
// hardware. Exists to tell apart the two things that can limit a parallel build -- memory
// bandwidth saturation, which flattens the curve early and is not worth fighting, from
// per-fork copying overhead, which can make high thread counts actively worse.
inline int bvhThreadOverride() {
    static const int n = [] {
        const char* e = std::getenv("FTRACE_BVH_THREADS");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return n;
}

// FTRACE_BVH_VERIFY=1 makes every build re-run itself serially and compare, so the
// parallel==serial invariant is checked on REAL scene geometry rather than on the synthetic
// primitives of -checkbvhparallel. Roughly triples build time, so it is a debugging switch,
// not something to leave on; but it is the only check that covers the trees an actual scene
// produces — degenerate centroids, coincident boxes, hair segments, split beams — none of
// which a generated point cloud reproduces faithfully.
inline bool bvhVerifyEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("FTRACE_BVH_VERIFY");
        return e && *e && *e != '0';
    }();
    return on;
}

// Branch-free component fetch (Vec3 is standard-layout with x,y,z contiguous —
// same trick as Vec3::operator[]); the old two-branch ternary showed up in
// profiles via the slab test's 6 calls per node.
inline double vget(const Vec3& v, int a) { return (&v.x)[a]; }

struct Aabb {
    Vec3 lo{ DBL_MAX,  DBL_MAX,  DBL_MAX};
    Vec3 hi{-DBL_MAX, -DBL_MAX, -DBL_MAX};

    void expand(const Vec3& p) {
        lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
        hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
    }
    // The union with the set of points `b` holds. A box inverted on any axis holds none, as area() and overlaps()
    // take it, and leaves this one as it is: an empty bin in the build's SAH sweep, the intersection of disjoint
    // boxes. Any other is taken axis by axis, so an axis on which `b` is NaN is ignored, that axis alone.
    void expand(const Aabb& b) {
        if (b.lo.x > b.hi.x || b.lo.y > b.hi.y || b.lo.z > b.hi.z) return;
        mergeAxes(b);
    }
    // lo with b.lo, hi with b.hi, whatever `b` is: the merge of partial unions over runs of boxes, which must be the
    // union of all of them -- a run whose boxes were all NaN on one axis is inverted on that axis alone, and its
    // other axes count.
    void mergeAxes(const Aabb& b) {
        lo.x = std::min(lo.x, b.lo.x); lo.y = std::min(lo.y, b.lo.y); lo.z = std::min(lo.z, b.lo.z);
        hi.x = std::max(hi.x, b.hi.x); hi.y = std::max(hi.y, b.hi.y); hi.z = std::max(hi.z, b.hi.z);
    }
    Vec3 center() const { return (lo + hi) * 0.5; }
    // Whether box `o` meets this one, faces touching included; an empty box meets nothing. The box query's
    // test (Bvh::traverseBox) and its callers' exact one alike, so the two cannot disagree.
    bool overlaps(const Aabb& o) const {
        return !(lo.x > o.hi.x || o.lo.x > hi.x || lo.y > o.hi.y || o.lo.y > hi.y || lo.z > o.hi.z ||
                 o.lo.z > hi.z);
    }
    // Squared distance from `p` to the nearest point of the box; 0 when inside. The
    // building block of the sphere-overlap traversal below, and exact rather than a
    // centre-plus-radius approximation — an approximate reject would silently drop
    // primitives that really do intersect the ball, which is the one failure a
    // footprint measurement cannot tolerate (it would under-count area and so
    // over-brighten, indistinguishably from the defect it is meant to fix).
    double dist2To(const Vec3& p) const {
        double d = 0.0, v;
        v = p.x < lo.x ? lo.x - p.x : (p.x > hi.x ? p.x - hi.x : 0.0); d += v * v;
        v = p.y < lo.y ? lo.y - p.y : (p.y > hi.y ? p.y - hi.y : 0.0); d += v * v;
        v = p.z < lo.z ? lo.z - p.z : (p.z > hi.z ? p.z - hi.z : 0.0); d += v * v;
        return d;
    }
    double area() const {
        Vec3 d = hi - lo;
        if (d.x < 0 || d.y < 0 || d.z < 0) return 0.0;   // empty
        return 2.0 * (d.x * d.y + d.y * d.z + d.z * d.x);
    }
    int largestAxis() const {
        Vec3 d = hi - lo;
        if (d.x >= d.y && d.x >= d.z) return 0;
        return d.y >= d.z ? 1 : 2;
    }
    // Slab test against [tmin, tmax]. Returns true if the ray overlaps the box;
    // tEnter is the near intersection distance (>= tmin). Fully unrolled over the
    // three axes (was a for-loop with vget component indirection — this is one of
    // the hottest functions in every CPU mode, and the straight-line form keeps
    // each axis's operands in registers). Per axis the arithmetic, the swap, and
    // the early-out compare are IDENTICAL to the old loop body in the same x,y,z
    // order, so results are bit-identical.
    bool hit(const Ray& r, const Vec3& invD, double tmin, double tmax, double& tEnter) const {
        double te = tmin, tx = tmax;
        double t0 = (lo.x - r.o.x) * invD.x;
        double t1 = (hi.x - r.o.x) * invD.x;
        if (t0 > t1) { double tt = t0; t0 = t1; t1 = tt; }
        te = t0 > te ? t0 : te;
        tx = t1 < tx ? t1 : tx;
        if (tx < te) return false;
        t0 = (lo.y - r.o.y) * invD.y;
        t1 = (hi.y - r.o.y) * invD.y;
        if (t0 > t1) { double tt = t0; t0 = t1; t1 = tt; }
        te = t0 > te ? t0 : te;
        tx = t1 < tx ? t1 : tx;
        if (tx < te) return false;
        t0 = (lo.z - r.o.z) * invD.z;
        t1 = (hi.z - r.o.z) * invD.z;
        if (t0 > t1) { double tt = t0; t0 = t1; t1 = tt; }
        te = t0 > te ? t0 : te;
        tx = t1 < tx ? t1 : tx;
        if (tx < te) return false;
        tEnter = te;
        return true;
    }
};

struct BvhNode {
    Aabb box;
    int left = -1, right = -1;   // internal children
    int first = 0, count = 0;    // leaf: primIdx[first .. first+count)
    bool isLeaf() const { return count > 0; }
};

// Diagnostic counters for a single traversal (see -bvhstats). Optional; passing
// nullptr keeps the hot path branch-free in normal renders.
struct TraversalStats { long long nodeVisits = 0; long long leafTests = 0; };

struct Bvh {
    std::vector<BvhNode> nodes;
    std::vector<int> primIdx;    // permutation of [0, nPrims)
    static constexpr int LEAF_SIZE = 4;
    static constexpr int NUM_BINS = 16;
    // The deepest a leaf may lie (the root at 0). Every walk of a tree keeps a fixed stack and pushes
    // a node's children together, so it holds at most one pending sibling a level: a leaf at depth D
    // needs D + 1 entries. The smallest stack is the device's BLAS walks' 48 (render_cuda_dev.cuh); the
    // host's walks and the device's others keep 64. The build holds every tree to this, so none of
    // them can overrun or drop a subtree.
    static constexpr int MAX_DEPTH = 46;
    // The walks' stacks, which hold MAX_DEPTH + 1 entries: the device's BLAS walks' (render_cuda_dev.cuh), and the
    // host's and the device's others'.
    static constexpr int BLAS_WALK_STACK = 48;
    static constexpr int WALK_STACK = 64;
    static_assert(MAX_DEPTH + 1 <= BLAS_WALK_STACK && BLAS_WALK_STACK <= WALK_STACK,
                  "a tree's walk must fit every traversal stack");

    // How many levels below a node holding `count` primitives a median-split subtree needs before
    // every leaf holds LEAF_SIZE or fewer: the least any split can do, as each level at most halves.
    static int levelsNeeded(int count) {
        int levels = 0;
        while (count > LEAF_SIZE) { count = (count + 1) / 2; ++levels; }
        return levels;
    }
    // The depth of the deepest leaf, by a walk of the nodes (0 for an empty or one-leaf tree).
    int depth() const {
        if (nodes.empty()) return 0;
        int deepest = 0;
        std::vector<std::pair<int, int>> todo{{0, 0}};
        while (!todo.empty()) {
            const int i = todo.back().first, d = todo.back().second;
            todo.pop_back();
            const BvhNode& n = nodes[(size_t)i];
            if (n.isLeaf()) { deepest = std::max(deepest, d); continue; }
            todo.push_back({n.left, d + 1});
            todo.push_back({n.right, d + 1});
        }
        return deepest;
    }

    struct BuildPrim { Aabb box; Vec3 centroid; int idx; };

    // Set when a `-stop` landed mid-build, so the caller can tell a finished tree from an
    // abandoned one without inspecting it. The tree is still STRUCTURALLY VALID either way
    // (see buildRecursive) — this says only that it is coarse, not that it is unusable.
    bool stopped = false;

    // `maxThreads` exists for the parallel-vs-serial self-test (-checkbvhparallel), which has
    // to build the SAME primitives both ways inside one process to compare the node arrays.
    // Default -1 = use the hardware count.
    void build(const std::vector<Aabb>& boxes, int maxThreads = -1) {
        int n = (int)boxes.size();
        nodes.clear();
        primIdx.clear();
        stopped = false;
        if (n == 0) return;
        // FTRACE_BVH_TIME=1 reports every build costing more than a tenth of a second.
        // Off by default because a scene builds many small trees and the noise would bury
        // the one that matters; on, it is the only way to see this cost at all, since the
        // build happens before the first pixel and no existing line reports it. Measure with
        // this rather than inferring from wall clock, which on this machine varied 4.5x across
        // one session and 2x even idle, because a concurrent render moves it. The thread count
        // it reports is the CAP, not an observed occupancy: a tree too small or too lopsided
        // to fork simply never spends the budget.
        const bool timeIt = bvhTimeEnabled();
        const auto t0 = timeIt ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
        std::vector<BuildPrim> bp(n);
        for (int i = 0; i < n; ++i) { bp[i].box = boxes[i]; bp[i].centroid = boxes[i].center(); bp[i].idx = i; }
        nodes.reserve(2 * n);
        // One less than the hardware count: this thread is already one of the workers.
        unsigned hw = ft::workerCount();   // -t's cap (parallel.h)
        int threads = (hw < 2) ? 1 : (int)hw;
        if (maxThreads > 0) threads = maxThreads;
        else if (bvhThreadOverride() > 0) threads = bvhThreadOverride();
        BuildCtx ctx;
        ctx.totalN = n;
        ctx.budget.store(threads - 1, std::memory_order_relaxed);
        unsigned tick = 0;
        buildRange(bp, 0, n, 0, nodes, tick, ctx);
        stopped = ctx.stop.load(std::memory_order_relaxed);
        primIdx.resize(n);
        for (int i = 0; i < n; ++i) primIdx[i] = bp[i].idx;
        // Shadow serial rebuild, compared node for node. Skipped when the build never forked
        // (threads == 1, or a `-stop` landed and made the tree coarse by a path that depends
        // on timing and so legitimately differs between runs).
        if (bvhVerifyEnabled() && threads > 1 && !stopped) {
            std::vector<BvhNode> parNodes = nodes;
            std::vector<int> parPrim = primIdx;
            std::vector<BuildPrim> bp2(n);
            for (int i = 0; i < n; ++i) {
                bp2[i].box = boxes[i]; bp2[i].centroid = boxes[i].center(); bp2[i].idx = i;
            }
            nodes.clear(); nodes.reserve(2 * n);
            BuildCtx sctx;                       // budget 0 == never forks == the serial build
            unsigned stick = 0;
            buildRange(bp2, 0, n, 0, nodes, stick, sctx);
            primIdx.resize(n);
            for (int i = 0; i < n; ++i) primIdx[i] = bp2[i].idx;
            size_t bad = 0;
            if (nodes.size() != parNodes.size() || primIdx.size() != parPrim.size()) {
                bad = (size_t)-1;
            } else {
                for (size_t i = 0; i < nodes.size(); ++i) {
                    const BvhNode& x = nodes[i];
                    const BvhNode& y = parNodes[i];
                    if (x.left != y.left || x.right != y.right || x.first != y.first ||
                        x.count != y.count || std::memcmp(&x.box, &y.box, sizeof(Aabb)) != 0) ++bad;
                }
                for (size_t i = 0; i < primIdx.size(); ++i)
                    if (primIdx[i] != parPrim[i]) ++bad;
            }
            if (bad == (size_t)-1)
                std::printf("[bvh-verify] FAIL: %d prims -- serial %zu nodes vs parallel %zu\n",
                            n, nodes.size(), parNodes.size());
            else if (bad)
                std::printf("[bvh-verify] FAIL: %d prims -- %zu of %zu nodes/indices differ\n",
                            n, bad, nodes.size());
            else
                std::printf("[bvh-verify] ok: %d prims, %zu nodes identical\n", n, nodes.size());
            nodes.swap(parNodes); primIdx.swap(parPrim);   // keep the parallel result
        }
        if (timeIt) {
            const double el = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - t0).count();
            if (el >= 0.1)
                std::printf("[bvh] scan: root %.3f s (critical path ~2x that), "
                            "%.2f s summed over nodes >= %d prims\n",
                            (double)ctx.rootScanNs.load(std::memory_order_relaxed) * 1e-9,
                            (double)ctx.scanNs.load(std::memory_order_relaxed) * 1e-9,
                            PAR_SCAN_MIN);
                std::printf("[bvh] %d prims -> %zu nodes in %.2f s, up to %d threads "
                            "(%.1f MB of BuildPrim)\n", n, nodes.size(), el, threads,
                            (double)(n * sizeof(BuildPrim)) / (1024.0 * 1024.0));
        }
    }

    // PARALLEL BUILD. Left and right recursions own DISJOINT ranges of `bp` (std::partition
    // has already split them), so they can run at once without touching each other's
    // primitives. What they cannot share is the node array: a node's index is its position at
    // push time, so two threads appending to one vector would interleave and the layout would
    // depend on who won.
    //
    // BIT-IDENTITY comes from giving each side a PRIVATE buffer and splicing afterwards.
    // Sequentially the array reads: parent at k, the whole left subtree at k+1.., then the
    // whole right subtree. Splicing lbuf at k+1 and rbuf at k+1+lbuf.size() reproduces exactly
    // that, provided every internal node's child indices are shifted by its buffer's base.
    // Leaves carry `first`/`count` into `bp`, which are absolute and need no remap.
    //
    // The budget, not a fixed fork depth, is what bounds the threads. A fixed depth is easy to
    // reason about but balances badly: subtree sizes differ by orders of magnitude, so depth 4
    // hands one thread a tenth of the tree and eleven threads nothing. Spawning depth-first
    // while a counter allows it lets the split follow the tree's real shape, and the counter
    // caps total threads at the build's thread count no matter how lopsided it gets. A thread
    // gives its share back as soon as its own half is built, not when the parent joins it: SAH's
    // splits are lopsided (a few far primitives peeled off the many), so the forked half is often
    // the small one, whose thread would otherwise hold a share idle while the large half is built.
    // Deliberately NOT members. A std::atomic member deletes Bvh's implicit copy-assignment,
    // and scene.h:2508 assigns one Bvh to another -- so the build state lives in build()'s frame
    // and travels down the recursion by pointer instead. Caught at compile time, which is the
    // good case; a Bvh that silently stopped being copyable would have been a worse bug.
    struct BuildCtx {
        std::atomic<int> budget{0};
        std::atomic<bool> stop{false};
        // Nanoseconds spent in the bounds+bin+partition scan of LARGE nodes, summed across
        // threads. This is the quantity that decides whether parallelising those passes is
        // worth writing: bounds and binning are min/max reductions and so could be split
        // without disturbing bit-identity, but the partition beneath them cannot, so the
        // reachable win is bounded by this number and is smaller than it.
        std::atomic<long long> scanNs{0};
        // The ROOT scan alone, which is the part genuinely on the critical path: while it
        // runs nothing else can. Summed-across-threads time cannot answer that, because
        // most large-node scans already overlap with other subtrees.
        std::atomic<long long> rootScanNs{0};
        int totalN = 0;
    };
    static constexpr int PAR_SCAN_MIN = 100000;   // "large" for the measurement above

    // A node of PAR_BIN_MIN primitives or more reduces its bounds and its bins on several threads, a run of
    // PAR_BIN_RUN primitives each: the runs' min/max and counts, merged in order, are exactly the serial loop's.
    // The reason: SAH's lopsided splits (a few far primitives peeled off the many) leave a chain of large nodes,
    // each scanned only once the one above it is split -- the build's critical path -- where the median's
    // halving shrank the range at once. The helper threads come out of the build's budget (BuildCtx::budget,
    // given back when the pass ends), so the build keeps to its thread cap however deep the node; where the
    // budget spares none -- a capped build, the serial shadow build -- the plain loop runs, which is what
    // -checkbvhparallel and FTRACE_BVH_VERIFY compare the threaded build against. (The partition after them stays
    // serial: done in parallel it would have to be made stable, and the trees with it.)
    static constexpr int PAR_BIN_MIN = 1 << 18;
    static constexpr int PAR_BIN_RUN = 1 << 16;
    struct Bin { Aabb box; int count = 0; };

    // A primitive's bin: its centroid along `axis`, (c - cLo) * scale, clamped. The sweep and the partition both.
    static int binOf(const Vec3& centroid, int axis, double cLo, double scale) {
        const int b = (int)((vget(centroid, axis) - cLo) * scale);
        return b < 0 ? 0 : (b >= NUM_BINS ? NUM_BINS - 1 : b);
    }
    // As many helper threads for `runs` runs as the budget spares (at most runs - 1), each a share of it, taken.
    static int claimHelpers(size_t runs, BuildCtx& ctx) {
        int helpers = 0;
        while ((size_t)helpers + 1 < runs) {
            if (ctx.budget.fetch_sub(1, std::memory_order_relaxed) > 0) {
                ++helpers;
            } else {
                ctx.budget.fetch_add(1, std::memory_order_relaxed);
                break;
            }
        }
        return helpers;
    }
    // f(r) for every run r, on this thread and `helpers` more (their shares given back after).
    template <class F>
    static void forRuns(size_t runs, int helpers, BuildCtx& ctx, F&& f) {
        std::atomic<size_t> next{0};
        const auto work = [&] {
            for (size_t r = next.fetch_add(1, std::memory_order_relaxed); r < runs;
                 r = next.fetch_add(1, std::memory_order_relaxed))
                f(r);
        };
        std::vector<std::thread> team;
        try {
            team.reserve((size_t)helpers);
            for (int i = 0; i < helpers; ++i) team.emplace_back(work);
        } catch (...) {
            // A thread that would not start: the pass goes on with those that did, this one among them.
        }
        work();
        for (std::thread& th : team) th.join();
        ctx.budget.fetch_add(helpers, std::memory_order_relaxed);   // every share claimed, started or not
    }

    // `bp[start, end)`'s primitive bounds and centroid bounds.
    static void rangeBounds(const std::vector<BuildPrim>& bp, int start, int end, Aabb& bounds, Aabb& cbounds,
                            BuildCtx& ctx) {
        const int count = end - start;
        const size_t runs = (size_t)(count + PAR_BIN_RUN - 1) / PAR_BIN_RUN;
        const int helpers = count < PAR_BIN_MIN ? 0 : claimHelpers(runs, ctx);
        if (helpers == 0) {
            for (int i = start; i < end; ++i) { bounds.expand(bp[i].box); cbounds.expand(bp[i].centroid); }
            return;
        }
        std::vector<Aabb> rb(runs), rc(runs);
        forRuns(runs, helpers, ctx, [&](size_t r) {
            const int i0 = start + (int)r * PAR_BIN_RUN, i1 = std::min(end, i0 + PAR_BIN_RUN);
            Aabb b, c;   // a run's own, stored once: neighbouring runs' results share cache lines
            for (int i = i0; i < i1; ++i) { b.expand(bp[i].box); c.expand(bp[i].centroid); }
            rb[r] = b;
            rc[r] = c;
        });
        for (size_t r = 0; r < runs; ++r) { bounds.mergeAxes(rb[r]); cbounds.mergeAxes(rc[r]); }
    }
    // `bp[start, end)` binned by centroid along `axis` (binOf).
    static void rangeBins(const std::vector<BuildPrim>& bp, int start, int end, int axis, double cLo, double scale,
                          Bin (&bins)[NUM_BINS], BuildCtx& ctx) {
        const int count = end - start;
        const size_t runs = (size_t)(count + PAR_BIN_RUN - 1) / PAR_BIN_RUN;
        const int helpers = count < PAR_BIN_MIN ? 0 : claimHelpers(runs, ctx);
        if (helpers == 0) {
            for (int i = start; i < end; ++i) {
                Bin& bin = bins[binOf(bp[i].centroid, axis, cLo, scale)];
                bin.count++; bin.box.expand(bp[i].box);
            }
            return;
        }
        std::vector<std::array<Bin, NUM_BINS>> rbins(runs);
        forRuns(runs, helpers, ctx, [&](size_t r) {
            const int i0 = start + (int)r * PAR_BIN_RUN, i1 = std::min(end, i0 + PAR_BIN_RUN);
            std::array<Bin, NUM_BINS> local;   // a run's own, stored once (as rangeBounds')
            for (int i = i0; i < i1; ++i) {
                Bin& bin = local[(size_t)binOf(bp[i].centroid, axis, cLo, scale)];
                bin.count++; bin.box.expand(bp[i].box);
            }
            rbins[r] = local;
        });
        for (size_t r = 0; r < runs; ++r)
            for (int b = 0; b < NUM_BINS; ++b) {
                bins[b].count += rbins[r][(size_t)b].count;
                bins[b].box.mergeAxes(rbins[r][(size_t)b].box);
            }
    }

    static void appendRemap(std::vector<BvhNode>& out, const std::vector<BvhNode>& buf) {
        const int base = (int)out.size();
        for (const BvhNode& src : buf) {
            BvhNode n = src;
            if (n.count == 0) { n.left += base; n.right += base; }   // internal: shift children
            out.push_back(n);
        }
    }

    // `tick` is per-call rather than a shared member so the stop poll costs no atomic in the
    // hot path. Each parallel task therefore polls on its own schedule, which changes only how
    // fast a `-stop` lands, never the tree: when nothing stops, the flag is never read true.
    // `nodeDepth`: the node's, the root's 0. Each node keeps nodeDepth + levelsNeeded(count) <= MAX_DEPTH, which
    // the root does for any count an int holds: the SAH sweep passes over a plane whose larger side could not then
    // finish within the budget, and with none left the median split, whose sides can, stands in. A tree SAH keeps
    // within the budget everywhere is built as it would be without one.
    int buildRange(std::vector<BuildPrim>& bp, int start, int end, int nodeDepth,
                   std::vector<BvhNode>& outNodes, unsigned& m_pollTick, BuildCtx& ctx) {
        int nodeIdx = (int)outNodes.size();
        outNodes.push_back(BvhNode{});
        Aabb bounds, cbounds;
        rangeBounds(bp, start, end, bounds, cbounds, ctx);
        int count = end - start;

        auto makeLeaf = [&]() {
            BvhNode& node = outNodes[nodeIdx];
            node.box = bounds; node.first = start; node.count = count; node.left = node.right = -1;
        };
        if (count <= LEAF_SIZE) { makeLeaf(); return nodeIdx; }

        // Cooperative `-stop` seam. A beam-map BVH over millions of sub-beams is tens of
        // seconds of one thread doing nothing observable, and it used to be the last block in
        // the pre-gather region that a stop could not touch.
        //
        // Bailing turns the CURRENT range into a leaf instead of abandoning the tree half
        // written, which matters: the result is a perfectly VALID BVH — every primitive is
        // still reachable, every node still has correct bounds — merely a coarse one that
        // would traverse slowly. So there is no window in which a partially built tree can be
        // traversed and give a wrong answer, and callers that discard on stop (the beam upload
        // in render_cuda.cu) and callers that do not are both safe. Unwinding costs O(depth)
        // further calls, each of which takes this same exit.
        //
        // Polled every 256 nodes rather than every node because `stopRequested` is an indirect
        // call through a relaxed atomic slot, and a 5M-node build would make five million of
        // them. Each poll is amortised over at least 256 * LEAF_SIZE primitives of binning
        // work, so the interval is free and the latency is still sub-millisecond.
        if (!ctx.stop.load(std::memory_order_relaxed) && (++m_pollTick & 255) == 0 &&
            ft::stopRequested())
            ctx.stop.store(true, std::memory_order_relaxed);
        if (ctx.stop.load(std::memory_order_relaxed)) { makeLeaf(); return nodeIdx; }

        const bool bigScan = bvhTimeEnabled() && count >= PAR_SCAN_MIN;
        const auto scanT0 = bigScan ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
        int axis = cbounds.largestAxis();
        double cLo = vget(cbounds.lo, axis), cHi = vget(cbounds.hi, axis);
        if (cHi - cLo < 1e-12) { makeLeaf(); return nodeIdx; } // degenerate centroids

        // Bin primitives by centroid along the chosen axis.
        Bin bins[NUM_BINS];
        double scale = NUM_BINS / (cHi - cLo);
        rangeBins(bp, start, end, axis, cLo, scale, bins, ctx);
        // Suffix (right side) area/count for each split plane.
        double rightArea[NUM_BINS]; int rightCount[NUM_BINS];
        Aabb rAcc; int rC = 0;
        for (int b = NUM_BINS - 1; b >= 1; --b) {
            rAcc.expand(bins[b].box); rC += bins[b].count;
            rightArea[b] = rAcc.area(); rightCount[b] = rC;
        }
        // Prefix (left side) sweep -> SAH cost, pick best split plane.
        Aabb lAcc; int lC = 0; double bestCost = DBL_MAX; int bestSplit = -1;
        for (int b = 0; b < NUM_BINS - 1; ++b) {
            lAcc.expand(bins[b].box); lC += bins[b].count;
            if (lC == 0 || rightCount[b + 1] == 0) continue;
            // A plane whose larger side could not finish within MAX_DEPTH even balanced is not one to take.
            if (nodeDepth + 1 + levelsNeeded(std::max(lC, rightCount[b + 1])) > MAX_DEPTH) continue;
            double cost = lC * lAcc.area() + rightCount[b + 1] * rightArea[b + 1];
            if (cost < bestCost) { bestCost = cost; bestSplit = b; }
        }
        // Split down to LEAF_SIZE regardless of whether the SAH split "improves"
        // on the leaf cost. Object-SAH on ring-like shapes (e.g. a torus) hits a
        // top-level pathology: splitting the ring through its center yields two
        // C-shaped halves whose AABBs each nearly equal the whole box, so every
        // split's cost ~ the leaf cost. A "split only if it lowers SAH" test would
        // then give up immediately and leave enormous leaves (measured: one 9334-
        // primitive leaf). Instead use SAH only to CHOOSE the plane and fall back
        // to a median split so recursion always makes progress.
        int midIdx = start;
        if (bestSplit >= 0) {
            auto mid = std::partition(bp.begin() + start, bp.begin() + end, [&](const BuildPrim& p) {
                return binOf(p.centroid, axis, cLo, scale) <= bestSplit;
            });
            midIdx = (int)(mid - bp.begin());
        }
        if (midIdx == start || midIdx == end) {
            // No usable SAH split (none, a degenerate partition, or none whose larger side fits MAX_DEPTH):
            // median-split by centroid along the chosen axis, whose halves always fit.
            midIdx = (start + end) / 2;
            std::nth_element(bp.begin() + start, bp.begin() + midIdx, bp.begin() + end,
                             [&](const BuildPrim& a, const BuildPrim& b) {
                                 return vget(a.centroid, axis) < vget(b.centroid, axis);
                             });
        }

        if (bigScan && count == ctx.totalN)
            ctx.rootScanNs.fetch_add((long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - scanT0).count(),
                                     std::memory_order_relaxed);
        if (bigScan)
            ctx.scanNs.fetch_add((long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - scanT0).count(),
                                 std::memory_order_relaxed);
        int l, r;
        // Only fork where the subtree is big enough to pay for a thread, and only while the
        // budget allows. fetch_sub returns the PREVIOUS value, so `> 0` is the test for having
        // actually claimed one; when it fails the decrement is undone immediately.
        constexpr int PAR_MIN = 50000;          // prims below which a thread costs more than it saves
        bool forked = false;
        if ((end - start) >= PAR_MIN) {
            if (ctx.budget.fetch_sub(1, std::memory_order_relaxed) > 0) forked = true;
            else ctx.budget.fetch_add(1, std::memory_order_relaxed);
        }
        if (forked) {
            std::vector<BvhNode> lbuf, rbuf;
            // Reserve, or each side's buffer reallocates its way up from nothing -- ~22
            // doublings for a multi-million-node subtree, every one of them copying what it
            // already holds. The node:prim ratio is 0.644 on both callers measured (scene
            // 1589917/2469624, beam 2389129/3709615), so one node per primitive is comfortably
            // above the true size without over-committing.
            lbuf.reserve((size_t)(midIdx - start));
            rbuf.reserve((size_t)(end - midIdx));
            unsigned lt = 0, rt = 0;
            // The spawned thread takes the LEFT half and this one continues with the right, so
            // the caller's stack keeps doing useful work instead of blocking on a join.
            std::thread th([&] {
                buildRange(bp, start, midIdx, nodeDepth + 1, lbuf, lt, ctx);
                ctx.budget.fetch_add(1, std::memory_order_relaxed);
            });
            buildRange(bp, midIdx, end, nodeDepth + 1, rbuf, rt, ctx);
            th.join();
            // `outNodes` still holds exactly this parent as its last element, so the two bases
            // below are the same positions the sequential build would have used.
            l = (int)outNodes.size(); appendRemap(outNodes, lbuf);
            r = (int)outNodes.size(); appendRemap(outNodes, rbuf);
        } else {
            l = buildRange(bp, start, midIdx, nodeDepth + 1, outNodes, m_pollTick, ctx);
            r = buildRange(bp, midIdx, end, nodeDepth + 1, outNodes, m_pollTick, ctx);
        }
        // outNodes may have reallocated during recursion; index by nodeIdx.
        BvhNode& node = outNodes[nodeIdx];
        node.box = bounds; node.left = l; node.right = r; node.count = 0;
        return nodeIdx;
    }

    // Nearest-hit traversal. leafTest(primIndex, tMax&) intersects the primitive
    // and, on a closer hit, updates tMax (used to prune farther nodes).
    template <class LeafFn>
    void traverseClosest(const Ray& r, double tmin, double& tMax, LeafFn&& leafTest,
                         TraversalStats* stats = nullptr) const {
        if (nodes.empty()) return;
        Vec3 invD{1.0 / r.d.x, 1.0 / r.d.y, 1.0 / r.d.z};
        // Children are slab-tested once at push time and their tEnter recorded with
        // the stack entry; the pop-time 6-plane retest is replaced by the exactly-
        // equivalent scalar prune tEnter > tMax. (hit() seeds te with tmin only, so
        // for a node that passed the push test, a retest against a since-shrunk
        // tMax passes iff tEnter <= tMax — one compare instead of a slab test.)
        int stack[WALK_STACK]; double tStack[WALK_STACK]; int sp = 0;
        double tRoot;
        if (!nodes[0].box.hit(r, invD, tmin, tMax, tRoot)) {
            if (stats) stats->nodeVisits++;   // the root "pop" the old loop counted
            return;
        }
        stack[0] = 0; tStack[0] = tRoot; sp = 1;
        while (sp) {
            --sp;
            if (stats) stats->nodeVisits++;
            if (tStack[sp] > tMax) continue;
            const BvhNode& n = nodes[stack[sp]];
            if (n.isLeaf()) {
                if (stats) stats->leafTests += n.count;
                for (int i = 0; i < n.count; ++i) leafTest(primIdx[n.first + i], tMax);
            } else {
                // Front-to-back: cull children against the current tMax at push
                // time and descend the nearer child first (push far, then near),
                // so a near hit tightens tMax before the far subtree is visited.
                double tL, tR;
                bool hL = nodes[n.left].box.hit(r, invD, tmin, tMax, tL);
                bool hR = nodes[n.right].box.hit(r, invD, tmin, tMax, tR);
                if (hL && hR) {
                    if (tL <= tR) { stack[sp] = n.right; tStack[sp] = tR; ++sp;
                                    stack[sp] = n.left;  tStack[sp] = tL; ++sp; }
                    else          { stack[sp] = n.left;  tStack[sp] = tL; ++sp;
                                    stack[sp] = n.right; tStack[sp] = tR; ++sp; }
                } else if (hL) {
                    stack[sp] = n.left;  tStack[sp] = tL; ++sp;
                } else if (hR) {
                    stack[sp] = n.right; tStack[sp] = tR; ++sp;
                }
            }
        }
    }

    // Any-hit (occlusion) traversal. leafHit(primIndex) returns true if the
    // primitive blocks the segment; traversal stops at the first blocker.
    template <class LeafFn>
    bool traverseAny(const Ray& r, double tmin, double tMax, LeafFn&& leafHit) const {
        if (nodes.empty()) return false;
        Vec3 invD{1.0 / r.d.x, 1.0 / r.d.y, 1.0 / r.d.z};
        // tMax never shrinks in any-hit traversal, so a child that passed its
        // push-time slab test cannot fail the identical pop-time retest — test the
        // root once and drop the per-pop retest entirely.
        double tRoot;
        if (!nodes[0].box.hit(r, invD, tmin, tMax, tRoot)) return false;
        int stack[WALK_STACK]; int sp = 0; stack[sp++] = 0;
        while (sp) {
            const BvhNode& n = nodes[stack[--sp]];
            if (n.isLeaf()) {
                for (int i = 0; i < n.count; ++i) if (leafHit(primIdx[n.first + i])) return true;
            } else {
                double tc;
                if (nodes[n.left].box.hit(r, invD, tmin, tMax, tc))  stack[sp++] = n.left;
                if (nodes[n.right].box.hit(r, invD, tmin, tMax, tc)) stack[sp++] = n.right;
            }
        }
        return false;
    }

    // Sphere-overlap traversal: visit every primitive whose leaf belongs to a node box
    // intersecting the ball |x - c| <= r. Unlike the two traversals above this has no
    // ordering and no early exit — every candidate is reported, because the caller is
    // measuring an AREA and an area needs all of its pieces.
    //
    // WHY IT EXISTS (M-GATHERAREA). The gather divides by pi r^2, the area of a full
    // disc, while collecting only from the same-facing surface actually present inside
    // the ball. Where those differ the estimate is wrong, and on a tangle it is wrong by
    // tens of percent in a direction the shipped gates can only choose between: measured
    // on `fur_creature`'s belly, -33.6 % with the fiber gate and +46.8 % without, with
    // the truth bracketed in between and no setting reaching it. Every attempt to infer
    // the footprint from a PHOTON statistic has failed for the reason that entry gives —
    // the probe sees the nearest layer while the query gathers from the whole ball — so
    // the footprint has to be measured from the GEOMETRY, and that starts here.
    //
    // `leafFn(primIndex)` is called once per candidate primitive. Candidates are a
    // superset of the true overlap set: a box can intersect the ball when its primitive
    // does not, so the caller must still test the primitive itself. Erring that way round
    // is deliberate — a false candidate costs a test, a missed one costs correctness.
    template <class LeafFn>
    void traverseSphere(const Vec3& c, double r, LeafFn&& leafFn) const {
        traverseSphereAny(c, r, [&](int p) { leafFn(p); return false; });
    }
    // traverseSphere, stopping at the first candidate `pred(primIndex)` accepts: whether one did.
    template <class Pred>
    bool traverseSphereAny(const Vec3& c, double r, Pred&& pred) const {
        // r == 0 is a legitimate degenerate query (is this point inside anything?) and
        // falls out of dist2To correctly, so only a negative radius is rejected.
        if (nodes.empty() || !(r >= 0.0)) return false;
        const double r2 = r * r;
        if (nodes[0].box.dist2To(c) > r2) return false;
        int stack[WALK_STACK]; int sp = 0; stack[sp++] = 0;
        while (sp) {
            const BvhNode& n = nodes[stack[--sp]];
            if (n.isLeaf()) {
                for (int i = 0; i < n.count; ++i)
                    if (pred(primIdx[n.first + i])) return true;
            } else {
                if (nodes[n.left].box.dist2To(c)  <= r2) stack[sp++] = n.left;
                if (nodes[n.right].box.dist2To(c) <= r2) stack[sp++] = n.right;
            }
        }
        return false;
    }
    // Every primitive in a leaf whose box meets the box `q` (faces touching count): a superset of the
    // primitives whose own boxes meet it, which the caller must still test, as traverseSphere's. For a
    // long thin query -- a hair segment's box -- far tighter than its bounding ball, whose volume is
    // hundreds of times the box's.
    template <class LeafFn>
    void traverseBox(const Aabb& q, LeafFn&& leafFn) const {
        const auto meets = [&q](const Aabb& b) { return b.overlaps(q); };
        if (nodes.empty() || !meets(nodes[0].box)) return;
        int stack[WALK_STACK]; int sp = 0; stack[sp++] = 0;
        while (sp) {
            const BvhNode& n = nodes[stack[--sp]];
            if (n.isLeaf()) {
                for (int i = 0; i < n.count; ++i) leafFn(primIdx[n.first + i]);
            } else {
                if (meets(nodes[n.left].box))  stack[sp++] = n.left;
                if (meets(nodes[n.right].box)) stack[sp++] = n.right;
            }
        }
    }
};

// `-checkspherequery`: brute-force self-test for traverseSphere. Deterministic, needs no
// scene, and checks the ONE invariant the footprint measurement depends on — every
// primitive whose own box meets the ball is reported. A traversal that quietly skipped
// some would under-count area and so OVER-brighten the gather, which is indistinguishable
// from the defect it is being built to fix; a bug there would be attributed to the
// estimator for a long time before anyone suspected the query. So the check is written
// now, before a single caller exists, rather than after a measurement goes wrong.
// PARALLEL BUILD == SERIAL BUILD, asserted on the data structure rather than on an image.
// An image comparison cannot do this job on the GPU (accumulation order leaves a ~1e-7 floor),
// and on the CPU it would only prove the tree is *equivalent*, not that it is the SAME tree --
// a differently-shaped but still-correct BVH would pass while quietly changing traversal order
// and every downstream `-bvhstats` number. So compare the arrays directly.
//
// The primitive set is deliberately awkward: sizes spanning three orders of magnitude and a
// clustered distribution, because the fork path only triggers on large lopsided subtrees and a
// tidy uniform cloud would exercise the serial path almost everywhere and pass vacuously.
inline bool bvhParallelSelfTest() {
    uint64_t st = 0xD1B54A32D192ED03ull;
    auto rnd = [&]() {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        return (double)(st >> 11) * (1.0 / 9007199254740992.0);
    };
    // Large enough to cross PAR_MIN (50000) several times over, or the test proves nothing.
    const int N = 400000;
    std::vector<Aabb> boxes(N);
    for (int i = 0; i < N; ++i) {
        const double cluster = (i % 7 == 0) ? 40.0 : 1.0;      // lopsided, so splits are uneven
        const Vec3 c{(rnd() - 0.5) * cluster, (rnd() - 0.5) * cluster, (rnd() - 0.5) * cluster};
        const double s0 = rnd(), s1 = rnd();
        const double r = 0.001 + s0 * s1 * 1.0;               // three decades of size
        boxes[i].expand(Vec3{c.x - r, c.y - r, c.z - r});
        boxes[i].expand(Vec3{c.x + r, c.y + r, c.z + r});
    }
    Bvh a, b;
    a.build(boxes, 1);                                          // forced serial
    b.build(boxes, (int)std::max(4u, std::thread::hardware_concurrency()));
    if (a.nodes.size() != b.nodes.size() || a.primIdx.size() != b.primIdx.size()) {
        std::printf("[checkbvhparallel] FAIL: size %zu/%zu nodes, %zu/%zu prims\n",
                    a.nodes.size(), b.nodes.size(), a.primIdx.size(), b.primIdx.size());
        return false;
    }
    for (size_t i = 0; i < a.nodes.size(); ++i) {
        const BvhNode& x = a.nodes[i];
        const BvhNode& y = b.nodes[i];
        if (x.left != y.left || x.right != y.right || x.first != y.first || x.count != y.count ||
            std::memcmp(&x.box, &y.box, sizeof(Aabb)) != 0) {
            std::printf("[checkbvhparallel] FAIL: node %zu differs "
                        "(l %d/%d r %d/%d first %d/%d count %d/%d)\n",
                        i, x.left, y.left, x.right, y.right, x.first, y.first, x.count, y.count);
            return false;
        }
    }
    for (size_t i = 0; i < a.primIdx.size(); ++i)
        if (a.primIdx[i] != b.primIdx[i]) {
            std::printf("[checkbvhparallel] FAIL: primIdx %zu differs (%d vs %d)\n",
                        i, a.primIdx[i], b.primIdx[i]);
            return false;
        }
    std::printf("[checkbvhparallel] PASS -- %zu nodes, %d prims bit-identical serial vs %u threads\n",
                a.nodes.size(), N, std::max(4u, std::thread::hardware_concurrency()));
    return true;
}

inline bool bvhSphereQuerySelfTest() {
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        return (double)(st >> 11) * (1.0 / 9007199254740992.0);
    };
    std::vector<Aabb> boxes;
    boxes.reserve(2000);
    for (int i = 0; i < 2000; ++i) {
        Vec3 c{rnd() * 10.0, rnd() * 10.0, rnd() * 10.0};
        Vec3 h{rnd() * 0.3 + 0.01, rnd() * 0.3 + 0.01, rnd() * 0.3 + 0.01};
        Aabb b; b.expand(c - h); b.expand(c + h);
        boxes.push_back(b);
    }
    Bvh bvh; bvh.build(boxes);
    long long missed = 0, reported = 0, truth = 0;
    std::vector<char> seen(boxes.size(), 0);
    const int kQueries = 500;
    for (int q = 0; q < kQueries; ++q) {
        Vec3 c{rnd() * 10.0, rnd() * 10.0, rnd() * 10.0};
        const double r = (q == 0) ? 0.0 : rnd() * 2.0 + 0.05;   // q==0 exercises r == 0
        std::fill(seen.begin(), seen.end(), (char)0);
        bvh.traverseSphere(c, r, [&](int p) { seen[p] = 1; ++reported; });
        const double r2 = r * r;
        for (size_t p = 0; p < boxes.size(); ++p)
            if (boxes[p].dist2To(c) <= r2) { ++truth; if (!seen[p]) ++missed; }
    }
    std::printf("[checkspherequery] %d queries over %d boxes: %lld true overlaps, "
                "%lld candidates reported (%.2fx), %lld MISSED\n",
                kQueries, (int)boxes.size(), truth, reported,
                truth > 0 ? (double)reported / (double)truth : 0.0, missed);
    if (missed) {
        std::printf("[checkspherequery] FAIL — the traversal skipped %lld primitive(s) whose "
                    "own box meets the query ball.\n", missed);
        return false;
    }
    if (truth == 0) {
        std::printf("[checkspherequery] FAIL — no overlaps generated, so the test proved "
                    "nothing. Check the box/radius ranges.\n");
        return false;
    }
    std::printf("[checkspherequery] PASS\n");
    return true;
}

// `-checkboxquery`: brute-force self-test for traverseBox, which the primitives' near data
// (Scene::buildPrimNear) rests on: every primitive whose own box meets the query box must be
// reported, or a thin feature's neighbour keeps the larger ray offset and a ray steps over it.
// The primitives are hair-like as well as blocky -- long thin boxes along every axis and
// diagonal, clustered, three decades of size -- and the queries include degenerate (zero-size)
// and face-touching boxes, the cases a reversed comparison would get wrong. The truth is written
// out axis by axis rather than taken from Aabb::overlaps, which traverseBox itself uses, and
// overlaps is held to known answers. Last, a tree SAH alone would build 135 deep (primitives at
// exponentially spaced positions: each split peels the few far ones off the many near zero, the
// bins between them empty): the build must split its root by SAH, keep it within Bvh::MAX_DEPTH,
// and a query over all of it must report every primitive.
inline bool bvhBoxQuerySelfTest() {
    bool ok = true;
    // Closed boxes: touching faces, edges and corners meet.
    const auto meets = [](const Aabb& a, const Aabb& b) {
        return a.lo.x <= b.hi.x && b.lo.x <= a.hi.x && a.lo.y <= b.hi.y && b.lo.y <= a.hi.y &&
               a.lo.z <= b.hi.z && b.lo.z <= a.hi.z;
    };
    {
        const auto box = [](double x0, double y0, double z0, double x1, double y1, double z1) {
            Aabb b; b.expand(Vec3{x0, y0, z0}); b.expand(Vec3{x1, y1, z1}); return b;
        };
        const Aabb unit = box(0, 0, 0, 1, 1, 1);
        struct Case { Aabb other; bool want; const char* what; };
        const double gap = 1e-12;
        const Case cases[] = {
            {box(1, 0, 0, 2, 1, 1), true, "a box touching a face"},
            {box(-1, 0, 0, 0, 1, 1), true, "a box touching the opposite face"},
            {box(1, 1, 0, 2, 2, 1), true, "a box touching an edge"},
            {box(1, 1, 1, 2, 2, 2), true, "a box touching a corner"},
            {box(0.5, 0.5, 0.5, 0.5, 0.5, 0.5), true, "a point inside"},
            {box(1, 0.5, 0.5, 1, 0.5, 0.5), true, "a point on a face"},
            {box(0.2, 0.2, 0.2, 0.3, 0.3, 0.3), true, "a box inside"},
            {box(-1, -1, -1, 2, 2, 2), true, "a box around"},
            {box(1 + gap, 0, 0, 2, 1, 1), false, "a box just past a face (x)"},
            {box(0, -1, 0, 1, -gap, 1), false, "a box just short of a face (y)"},
            {box(0, 0, 1 + gap, 1, 1, 2), false, "a box just past a face (z)"},
            {box(1.5, 1.5, 1.5, 1.5, 1.5, 1.5), false, "a point outside"},
        };
        for (const Case& c : cases)
            if (unit.overlaps(c.other) != c.want || c.other.overlaps(unit) != c.want) {
                std::printf("[checkboxquery] FAIL -- Aabb::overlaps says %s %s the unit box\n", c.what,
                            c.want ? "misses" : "meets");
                ok = false;
            }
    }
    uint64_t st = 0xC2B2AE3D27D4EB4Full;
    auto rnd = [&]() {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        return (double)(st >> 11) * (1.0 / 9007199254740992.0);
    };
    std::vector<Aabb> boxes;
    const int N = 20000;
    boxes.reserve(N);
    for (int i = 0; i < N; ++i) {
        const double cluster = (i % 5 == 0) ? 0.5 : 10.0;
        const Vec3 c{rnd() * cluster, rnd() * cluster, rnd() * cluster};
        Aabb b;
        if (i % 2) {   // a hair segment: a short thin round cone's box, any direction
            const Vec3 d{rnd() - 0.5, rnd() - 0.5, rnd() - 0.5};
            const double len = 0.002 + rnd() * 0.05, r = 0.0001 + rnd() * 0.001;
            b.expand(c); b.expand(c + d * len);
            b.lo = b.lo - Vec3{r, r, r}; b.hi = b.hi + Vec3{r, r, r};
        } else {
            const double a = rnd();
            const double s = 0.001 + a * rnd();
            b.expand(c - Vec3{s, s, s}); b.expand(c + Vec3{s * rnd(), s, s * rnd()});
        }
        boxes.push_back(b);
    }
    Bvh bvh; bvh.build(boxes);
    long long missed = 0, reported = 0, truth = 0;
    std::vector<char> seen(boxes.size(), 0);
    const int kQueries = 2000;
    for (int q = 0; q < kQueries; ++q) {
        Aabb qb;
        if (q % 4 == 0) {          // a primitive's own box: it meets itself at least
            qb = boxes[(size_t)(rnd() * (N - 1))];
        } else if (q % 4 == 1) {   // a point: zero size
            const Vec3 p{rnd() * 10.0, rnd() * 10.0, rnd() * 10.0};
            qb.expand(p);
        } else if (q % 4 == 2) {   // touching a primitive's face exactly
            const Aabb& o = boxes[(size_t)(rnd() * (N - 1))];
            qb.expand(Vec3{o.hi.x, o.lo.y, o.lo.z}); qb.expand(Vec3{o.hi.x + 0.01, o.hi.y, o.hi.z});
        } else {
            const Vec3 c{rnd() * 10.0, rnd() * 10.0, rnd() * 10.0};
            const Vec3 h{rnd() * 0.3, rnd() * 0.02, rnd() * 0.3};
            qb.expand(c - h); qb.expand(c + h);
        }
        std::fill(seen.begin(), seen.end(), (char)0);
        bvh.traverseBox(qb, [&](int p) { seen[(size_t)p] = 1; ++reported; });
        for (size_t p = 0; p < boxes.size(); ++p)
            if (meets(boxes[p], qb)) { ++truth; if (!seen[p]) ++missed; }
    }
    std::printf("[checkboxquery] %d queries over %d boxes: %lld true overlaps, %lld candidates reported "
                "(%.2fx), %lld MISSED\n", kQueries, N, truth, reported,
                truth > 0 ? (double)reported / (double)truth : 0.0, missed);
    if (missed) {
        std::printf("[checkboxquery] FAIL -- the traversal skipped %lld primitive(s) whose own box meets "
                    "the query box.\n", missed);
        return false;
    }
    if (truth == 0) {
        std::printf("[checkboxquery] FAIL -- no overlaps generated, so the test proved nothing.\n");
        return false;
    }
    {
        // Scaled by 2^500 so that some 135 levels pass before the centroids left come within the
        // build's 1e-12 of one another (a leaf then); y and z stay small, so no area overflows.
        const int D = 1000;
        std::vector<Aabb> deep;
        for (int k = 0; k < D; ++k) {
            const double x = -std::ldexp(1.0, 500 - k), h = std::ldexp(1.0, 500 - k) * 0.01;
            Aabb b; b.expand(Vec3{x - h, -1e-3, -1e-3}); b.expand(Vec3{x + h, 1e-3, 1e-3});
            deep.push_back(b);
        }
        Bvh tree; tree.build(deep);
        Aabb all; all.expand(Vec3{-std::ldexp(1.0, 502), -1, -1}); all.expand(Vec3{1, 1, 1});
        std::vector<char> got(deep.size(), 0);
        tree.traverseBox(all, [&](int p) { got[(size_t)p] = 1; });
        long long lost = 0;
        for (char g : got) lost += g ? 0 : 1;
        // The root's split: SAH's peels the 4 far primitives off (its bins between them are empty, which must not
        // cost a split infinity); the median's would halve them.
        const BvhNode& root = tree.nodes[0];
        const int rootLeft = root.isLeaf() ? 0 : tree.nodes[(size_t)root.left].count;
        std::printf("[checkboxquery] %d primitives at x = -2^(500-k): a tree %d deep (the budget %d), the root's "
                    "first child a leaf of %d (0: not a leaf), %lld missed by a query over all\n", D, tree.depth(),
                    Bvh::MAX_DEPTH, rootLeft, lost);
        if (tree.depth() > Bvh::MAX_DEPTH || lost) {
            std::printf("[checkboxquery] FAIL -- the build let a tree past Bvh::MAX_DEPTH, or a walk lost part "
                        "of it.\n");
            ok = false;
        }
        if (rootLeft != 4) {
            std::printf("[checkboxquery] FAIL -- the root was not split by SAH (empty bins made every split's "
                        "cost infinite, so the median split stood in).\n");
            ok = false;
        }
    }
    if (!ok) return false;
    std::printf("[checkboxquery] PASS\n");
    return true;
}
