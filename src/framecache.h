// framecache.h -- ANIM-UNIFY stage b: what one frame's load made, kept for the next frame of a -serve shot, by the
// content of what it was made from (contentkey.h), never by an address.
//
// A -serve server (main.cpp runServe) loads each frame's scene afresh: a shot's frames are scenes of their own,
// and what changes between them is broad (loom's frames move transforms, but also patterns, fields, meshes). Most
// of a heavy scene's load is unchanged from frame to frame all the same. The cache holds the products of the last
// frame's load, each keyed by a hash of everything it is a function of, and a load takes a product from it where
// the key matches rather than make it again:
//   - an included file's parsed Blocks (expandIncludes), by the file's resolved path and bytes;
//   - the world BVH (Scene::buildBvh), by the primitive boxes it is built over;
//   - the primitives' near data (Scene::buildPrimNear), by every primitive's box and size and the scene's eps;
//   - a glTF image's decode (gltfimpl::decodeGltfImage), by the image's bytes: stb's 8-bit pixels, which the
//     loader reads under its encoding (Texture::expand8).
// A key is made once a product (the producer hands it back to take and keep), its inputs read in runs on as many
// threads as there are. A hit COPIES the product into the new scene, and a product is copied into the cache as it
// is offered: later passes write into what they hold (the loader marks every statement it reads, Stmt::used), so
// the cache shares nothing with a scene -- a Value's nested block and array are shared_ptrs, which deepCopy
// re-makes. So the cache costs one more copy of each product it holds, which FTRACE_LOADSTATS reports.
//
// Eviction, as a frame that asked the cache for anything ends: one that rendered drops every entry it did not
// use, and what is left is the last good frame's; one that failed or was stopped keeps those and its own (each
// complete: a stopped producer offers nothing, and a product is the same whatever became of the frame), and drops
// what an earlier failed frame left -- so a typo fixed, or the same frame retried in another mode, finds them,
// and the cache holds at most two frames' products. One that asked for nothing (a request that loads no scene)
// keeps everything. A frame that runs out of host memory empties the cache.
//
// FTRACE_CACHE_VERIFY=1 makes every product afresh even where the cache holds one, and compares the two: a
// difference is a key that misses something its product reads, reported as `[framecache] VERIFY FAILED` and
// counted in the summary. The frame renders from what it made.
//
// The loader is handed the cache (ftsl::load's `cache`): only the render's own load, in a -serve server, consults
// it. Included by ftsl.h, after ftsl::Block is complete. One thread calls it: loads run one at a time.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <utility>
#include <optional>
#include <string>
#include <vector>

#include "contentkey.h"
#include "parallel.h"

namespace ftsl {

class FrameCache : public AccelStore, public TextureStore {
public:
    // `verify`: FTRACE_CACHE_VERIFY's comparisons, above.
    explicit FrameCache(bool verify) : verify_(verify) {}

    // The frame whose load comes next, and its end (the eviction above): `rendered` false for a frame that failed
    // or was stopped.
    void beginFrame() {
        ++frame_;
        hits_ = misses_ = verified_ = failed_ = 0;
    }
    void endFrame(bool rendered) {
        if (hits_ + misses_ == 0) return;
        drop(includes_, rendered);
        drop(bvhs_, rendered);
        drop(nears_, rendered);
        drop(images_, rendered);
    }
    // Everything, at once: what a frame that ran out of host memory gives back.
    void clear() {
        includes_.clear();
        bvhs_.clear();
        nears_.clear();
        images_.clear();
    }

    // An included file's parsed Blocks (before its own includes are expanded), by the key of its resolved path and
    // its bytes: copied into `out` where the cache holds them, else false.
    static ContentKey includeKey(const std::string& path, const std::string& bytes) {
        return ContentHasher("include/1").str(path).str(bytes).key();
    }
    bool takeInclude(const ContentKey& key, std::vector<Block>& out) {
        const std::vector<Block>* b = find(includes_, key);
        if (b) out = deepCopy(*b);
        return b != nullptr;
    }
    void keepInclude(const ContentKey& key, const std::vector<Block>& blocks) {
        put(includes_, key, deepCopy(blocks), "an included file's parse");
    }

    std::optional<ContentKey> bvhKey(const std::vector<Aabb>& boxes) override {
        static_assert(sizeof(Aabb) == 6 * sizeof(double), "an Aabb is its six doubles, no padding");
        constexpr size_t kRun = size_t(1) << 16;
        const std::uint64_t count = boxes.size();
        return runsKey("bvh/2", &count, sizeof count, (boxes.size() + kRun - 1) / kRun,
                       [&](size_t i, const NearSink& sink) {
                           const size_t b0 = i * kRun, b1 = std::min(boxes.size(), b0 + kRun);
                           sink(boxes.data() + b0, (b1 - b0) * sizeof(Aabb));
                       });
    }
    bool takeBvh(const ContentKey& key, Bvh& out) override {
        const Bvh* b = find(bvhs_, key);
        if (b) out = *b;
        return b != nullptr;
    }
    void keepBvh(const ContentKey& key, const Bvh& bvh) override { put(bvhs_, key, bvh, "the world BVH"); }

    std::optional<ContentKey> nearKey(const NearInputs& in) override {
        return runsKey("primnear/2", in.head, in.headBytes, in.chunks, in.chunk);
    }
    bool takePrimNear(const ContentKey& key, std::vector<float>& out) override {
        const std::vector<float>* v = find(nears_, key);
        if (v) out = *v;
        return v != nullptr;
    }
    void keepPrimNear(const ContentKey& key, const std::vector<float>& nearData) override {
        put(nears_, key, nearData, "the near data");
    }

    ContentKey imageKey(const unsigned char* bytes, size_t n) override {
        return ContentHasher("image/1").span(bytes, n).key();
    }
    const std::vector<unsigned char>* findImage(const ContentKey& key, int& pw, int& ph) override {
        const Image8* im = find(images_, key);
        if (!im) return nullptr;
        pw = im->w;
        ph = im->h;
        return &im->px;
    }
    void keepImage(const ContentKey& key, int pw, int ph, std::vector<unsigned char>&& px) override {
        put(images_, key, Image8{pw, ph, std::move(px)}, "an image's decode");
    }

    // For FTRACE_LOADSTATS: this frame's hits and misses, and what the cache holds.
    std::string summary() const {
        char buf[320];
        int n = std::snprintf(buf, sizeof buf, "%d hit(s), %d miss(es) this frame; holding %zu include(s), "
                              "%zu BVH(s), %zu near data, %zu image(s), %.0f MB", hits_, misses_, includes_.size(),
                              bvhs_.size(), nears_.size(), images_.size(), (double)bytes() / (1024.0 * 1024.0));
        if (verify_ && n > 0 && (size_t)n < sizeof buf)
            std::snprintf(buf + n, sizeof buf - (size_t)n, "; verified %d hit(s), %d FAILED", verified_, failed_);
        return buf;
    }

    // `-checkframecache`: the cache's contract, without a scene -- a parse taken from it shares nothing with the
    // frame that kept it or with an earlier taker (the loader marks its reads in the blocks: a shared nested block
    // would carry one frame's reads into the next and hide its unknown-key warnings), hits and misses follow the
    // content, the eviction above holds, and FTRACE_CACHE_VERIFY reports a product that differs from the one held
    // under its key. True when every expectation holds.
    static bool selfTest();

private:
    template <class T>
    struct Entry {
        T value;
        unsigned frame = 0;   // the last frame that made or took it
        bool good = false;    // used by the last frame that rendered
    };
    template <class T>
    using Store = std::map<ContentKey, Entry<T>>;
    struct Image8 {   // Texture::decode8's
        int w = 0, h = 0;
        std::vector<unsigned char> px;
    };

    // The key of a product read as `head` and then `chunks` runs, run `i` written to a sink by `chunk(i, sink)`: each
    // run hashed on its own thread, then the head and the runs' hashes in order. None where a stop cut it short.
    static std::optional<ContentKey> runsKey(const char* what, const void* head, size_t headBytes, size_t chunks,
                                             const std::function<void(size_t, const NearSink&)>& chunk) {
        std::vector<ContentKey> runs(chunks);
        const bool done = ft::parallelFor(chunks, 1, [&](size_t i) {
            ContentHasher h("run");
            chunk(i, [&h](const void* p, size_t n) { h.bytes(p, n); });
            runs[i] = h.key();
        });
        if (!done) return std::nullopt;
        return ContentHasher(what).bytes(head, headBytes).span(runs).key();
    }

    // What the cache holds under `k`, or null; a hit under FTRACE_CACHE_VERIFY is null too, as its producer is to
    // make it again for put() to compare.
    template <class T>
    const T* find(Store<T>& s, const ContentKey& k) {
        auto it = s.find(k);
        if (it == s.end()) { ++misses_; return nullptr; }
        ++hits_;
        it->second.frame = frame_;
        return verify_ ? nullptr : &it->second.value;
    }
    // Keeps `v` under `k`. An entry already there is one find() withheld for verification: the two must agree.
    template <class T>
    void put(Store<T>& s, const ContentKey& k, T v, const char* what) {
        auto it = s.find(k);
        if (it != s.end() && verify_) {
            ++verified_;
            if (!same(it->second.value, v)) {
                ++failed_;
                std::fprintf(stderr, "[framecache] VERIFY FAILED: %s made afresh differs from the one held under "
                             "its key -- the key misses one of its inputs\n", what);
            }
        }
        Entry<T>& e = s[k];
        e.value = std::move(v);
        e.frame = frame_;
    }
    // A frame's eviction (above): one that rendered keeps what it used, now the last good frame's; one that did not
    // keeps those and its own.
    template <class T>
    void drop(Store<T>& s, bool rendered) {
        for (auto it = s.begin(); it != s.end();) {
            Entry<T>& e = it->second;
            const bool keep = e.frame == frame_ || (!rendered && e.good);
            if (!keep) { it = s.erase(it); continue; }
            if (rendered) e.good = true;
            ++it;
        }
    }

    // deepCopy, same and footprint below each name every field of these structs: a field added to one must be
    // added to them, or a shared_ptr field would be shared between the cache and every frame, unverified. Each
    // struct's field count (as aggregate initialization takes them) and its size, in its fields' sizes.
    struct AnyField {
        template <class U>
        operator U() const;   // never called: only aggregate initialization counts it
    };
    template <class T, size_t... I>
    static constexpr bool takesFields(std::index_sequence<I...>) {
        return requires { T{((void)I, AnyField{})...}; };
    }
    template <class T, size_t N = 0>
    static constexpr size_t fieldCount() {
        if constexpr (takesFields<T>(std::make_index_sequence<N + 1>{})) return fieldCount<T, N + 1>();
        else return N;
    }
    static_assert(fieldCount<BrItem>() == 3 && fieldCount<ArrayLit>() == 3 && fieldCount<Value>() == 3 &&
                  fieldCount<Stmt>() == 4 && fieldCount<Block>() == 8, "a field added to Block or what it holds");
    static_assert(sizeof(BrItem) == 8 + sizeof(std::string) + sizeof(std::vector<BrItem>), "BrItem's fields");
    static_assert(sizeof(ArrayLit) == sizeof(std::vector<BrItem>) + sizeof(std::string) + 8, "ArrayLit's fields");
    static_assert(sizeof(Value) == sizeof(std::vector<std::string>) + sizeof(std::shared_ptr<Block>) +
                                       sizeof(std::shared_ptr<ArrayLit>), "Value's fields");
    static_assert(sizeof(Stmt) == sizeof(std::string) + sizeof(Value) + 8, "Stmt's fields");
    static_assert(sizeof(Block) == 5 * sizeof(std::string) + sizeof(std::vector<Stmt>) +
                                       sizeof(std::vector<std::string>) + sizeof(std::vector<std::vector<Block>>),
                  "Block's fields");

    // Blocks that share nothing with `blocks` (Value::block and Value::array are shared_ptrs).
    static std::vector<Block> deepCopy(const std::vector<Block>& blocks) {
        std::vector<Block> out = blocks;
        for (Block& b : out) unshare(b);
        return out;
    }
    static void unshare(Block& b) {
        for (Stmt& s : b.stmts) {
            if (s.val.block) {
                s.val.block = std::make_shared<Block>(*s.val.block);
                unshare(*s.val.block);
            }
            if (s.val.array) s.val.array = std::make_shared<ArrayLit>(*s.val.array);
        }
        for (std::vector<Block>& branch : b.branches)
            for (Block& c : branch) unshare(c);
    }

    // Equality of the products, for FTRACE_CACHE_VERIFY: blocks by their content (Stmt::used, a record of the
    // load's reads, is not), a BVH and near data bit for bit.
    template <class T>
    static bool sameAll(const std::vector<T>& a, const std::vector<T>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (!same(a[i], b[i])) return false;
        return true;
    }
    template <class T>
    static bool samePtr(const std::shared_ptr<T>& a, const std::shared_ptr<T>& b) {
        return (!a && !b) || (a && b && same(*a, *b));
    }
    static bool same(const BrItem& a, const BrItem& b) {
        return a.isGroup == b.isGroup && a.word == b.word && sameAll(a.items, b.items);
    }
    static bool same(const ArrayLit& a, const ArrayLit& b) {
        return sameAll(a.items, b.items) && a.call == b.call && a.line == b.line;
    }
    static bool same(const Value& a, const Value& b) {
        return a.words == b.words && samePtr(a.block, b.block) && samePtr(a.array, b.array);
    }
    static bool same(const Stmt& a, const Stmt& b) { return a.key == b.key && a.line == b.line && same(a.val, b.val); }
    static bool same(const Block& a, const Block& b) {
        return a.type == b.type && a.subtype == b.subtype && a.name == b.name && sameAll(a.stmts, b.stmts) &&
               a.words == b.words && sameAll(a.branches, b.branches) && a.file == b.file && a.dir == b.dir;
    }
    static bool same(const std::vector<Block>& a, const std::vector<Block>& b) { return sameAll(a, b); }
    static bool same(const Bvh& a, const Bvh& b) {
        static_assert(sizeof(BvhNode) == sizeof(Aabb) + 4 * sizeof(int), "a BvhNode is its fields, no padding");
        return a.primIdx == b.primIdx && a.nodes.size() == b.nodes.size() &&
               (a.nodes.empty() || std::memcmp(a.nodes.data(), b.nodes.data(), a.nodes.size() * sizeof(BvhNode)) == 0);
    }
    static bool same(const Image8& a, const Image8& b) { return a.w == b.w && a.h == b.h && a.px == b.px; }
    static bool same(const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    }

    // What the cache holds, in bytes: the structures and their text, short of the allocators' overheads.
    static size_t footprint(const std::string& s) { return sizeof s + s.size(); }
    static size_t footprint(const BrItem& b) {
        size_t n = sizeof b + b.word.size();
        for (const BrItem& c : b.items) n += footprint(c);
        return n;
    }
    static size_t footprint(const Block& b) {
        size_t n = sizeof b + b.type.size() + b.subtype.size() + b.name.size() + b.file.size() + b.dir.size();
        for (const std::string& w : b.words) n += footprint(w);
        for (const Stmt& s : b.stmts) {
            n += sizeof s + s.key.size();
            for (const std::string& w : s.val.words) n += footprint(w);
            if (s.val.block) n += footprint(*s.val.block);
            if (s.val.array) {
                n += sizeof(ArrayLit) + s.val.array->call.size();
                for (const BrItem& c : s.val.array->items) n += footprint(c);
            }
        }
        for (const std::vector<Block>& branch : b.branches)
            for (const Block& c : branch) n += footprint(c);
        return n;
    }
    size_t bytes() const {
        size_t n = 0;
        for (const auto& kv : bvhs_)
            n += kv.second.value.nodes.size() * sizeof(BvhNode) + kv.second.value.primIdx.size() * sizeof(int);
        for (const auto& kv : nears_) n += kv.second.value.size() * sizeof(float);
        for (const auto& kv : images_) n += kv.second.value.px.size();
        for (const auto& kv : includes_)
            for (const Block& b : kv.second.value) n += footprint(b);
        return n;
    }

    Store<std::vector<Block>> includes_;
    Store<Bvh> bvhs_;
    Store<std::vector<float>> nears_;
    Store<Image8> images_;
    unsigned frame_ = 0;
    int hits_ = 0, misses_ = 0;
    int verified_ = 0, failed_ = 0;   // FTRACE_CACHE_VERIFY's comparisons this frame, and those that differed
    bool verify_ = false;
};

inline bool FrameCache::selfTest() {
    int fails = 0;
    const auto expect = [&fails](bool ok, const char* what) {
        if (!ok) {
            ++fails;
            std::printf("[checkframecache] FAIL -- %s\n", what);
        }
    };
    const std::string text =
        "material \"m\" {\n    type layered\n    coat { roughness 0.05  sheen 1 }\n    layer \"w\" 1.0\n}\n"
        "sphere { center 0 0 0  radius 1  material m }\n";
    std::vector<Block> parsed;
    std::string perr;
    if (!ftsl_gpda::parse(text, parsed, perr)) {
        std::printf("[checkframecache] FAIL -- the test's scene does not parse: %s\n", perr.c_str());
        return false;
    }
    // Every statement, nested blocks' and prefer branches' included.
    const auto eachStmt = [](const std::vector<Block>& bs, const std::function<void(const Stmt&)>& f) {
        std::function<void(const Block&)> walk = [&](const Block& b) {
            for (const Stmt& s : b.stmts) {
                f(s);
                if (s.val.block) walk(*s.val.block);
            }
            for (const std::vector<Block>& branch : b.branches)
                for (const Block& c : branch) walk(c);
        };
        for (const Block& b : bs) walk(b);
    };
    const auto readAll = [&](const std::vector<Block>& bs) { eachStmt(bs, [](const Stmt& s) { s.used = true; }); };
    const auto readCount = [&](const std::vector<Block>& bs) {
        int n = 0;
        eachStmt(bs, [&n](const Stmt& s) { n += s.used ? 1 : 0; });
        return n;
    };
    int nestedBlocks = 0;
    eachStmt(parsed, [&nestedBlocks](const Stmt& s) { nestedBlocks += s.val.block ? 1 : 0; });
    expect(nestedBlocks > 0, "the test's scene has no nested block, so it proves nothing about sharing");

    // A parse kept, then read by the frame that kept it; taken twice, the first taker reading its copy between.
    FrameCache fc(false);
    fc.beginFrame();
    const ContentKey inc = includeKey("a.ftsl", text);
    std::vector<Block> frame = deepCopy(parsed);   // the frame's own blocks, as expandIncludes holds them
    fc.keepInclude(inc, frame);
    readAll(frame);
    std::vector<Block> took, tookAgain;
    expect(fc.takeInclude(inc, took), "a parse kept is not taken by the same path and bytes");
    expect(same(took, parsed), "a parse taken differs from the parse kept");
    expect(readCount(took) == 0, "a parse taken carries the reads of the frame that kept it");
    readAll(took);
    expect(fc.takeInclude(inc, tookAgain), "a parse is not taken a second time");
    expect(readCount(tookAgain) == 0, "a parse taken carries the reads of an earlier taker");
    std::vector<Block> other;
    expect(!fc.takeInclude(includeKey("a.ftsl", text + "\n"), other), "a parse is taken for other bytes");
    expect(!fc.takeInclude(includeKey("b.ftsl", text), other), "a parse is taken for another path");

    // The world BVH and the near data, by their inputs, read in runs.
    std::vector<Aabb> boxes;
    for (int i = 0; i < 40; ++i) {
        Aabb b;
        b.expand(Vec3{0.1 * i, 0.05 * (i % 7), 0.0});
        b.expand(Vec3{0.1 * i + 0.3, 0.05 * (i % 7) + 0.2, 0.25});
        boxes.push_back(b);
    }
    Bvh built;
    built.build(boxes);
    const std::optional<ContentKey> bko = fc.bvhKey(boxes);
    expect(bko.has_value(), "a BVH's key is not made");
    if (!bko) return false;
    const ContentKey bk = *bko;
    fc.keepBvh(bk, built);
    Bvh bvhTook;
    expect(fc.takeBvh(*fc.bvhKey(boxes), bvhTook) && same(bvhTook, built), "a BVH kept is not taken, or taken changed");
    std::vector<Aabb> moved = boxes;
    moved[17].hi.x += 1e-9;
    expect(!fc.takeBvh(*fc.bvhKey(moved), bvhTook), "a BVH is taken over other boxes");
    const std::vector<double> nearIn = {1, 2, 3, 4, 5, 6, 7}, nearMoved = {1, 2, 3, 4, 5, 6.5, 7};
    const std::uint64_t nearHead = 7;
    const auto inputsOf = [&nearHead](const std::vector<double>& v) {   // three runs: 3, 3 and 1 values
        NearInputs in;
        in.head = &nearHead;
        in.headBytes = sizeof nearHead;
        in.chunks = 3;
        in.chunk = [&v](size_t i, const NearSink& sink) {
            const size_t a = i * 3, b = std::min(v.size(), a + 3);
            sink(v.data() + a, (b - a) * sizeof(double));
        };
        return in;
    };
    const std::vector<float> nearOut = {0.5f, 0.25f, 0.125f};
    fc.keepPrimNear(*fc.nearKey(inputsOf(nearIn)), nearOut);
    std::vector<float> nearTook;
    expect(fc.takePrimNear(*fc.nearKey(inputsOf(nearIn)), nearTook) && nearTook == nearOut,
           "near data kept is not taken as kept");
    expect(!fc.takePrimNear(*fc.nearKey(inputsOf(nearMoved)), nearTook), "near data is taken for other inputs");
    const ContentKey nearK = *fc.nearKey(inputsOf(nearIn));
    const std::vector<unsigned char> imgBytes = {1, 2, 3, 4, 5}, imgPx = {9, 8, 7, 6, 5, 4};
    const ContentKey imgK = fc.imageKey(imgBytes.data(), imgBytes.size());
    fc.keepImage(imgK, 2, 1, std::vector<unsigned char>(imgPx));
    int imW = 0, imH = 0;
    const std::vector<unsigned char>* imPx = fc.findImage(imgK, imW, imH);
    expect(imPx && imW == 2 && imH == 1 && *imPx == imgPx, "an image's decode kept is not found as kept");
    expect(!fc.findImage(fc.imageKey(imgBytes.data(), imgBytes.size() - 1), imW, imH),
           "an image's decode is found for other bytes");

    // Eviction. A rendered frame keeps what it used; a failed one keeps that and its own, and drops what an earlier
    // failed frame left; one that asked nothing keeps everything.
    fc.endFrame(true);   // frame 1 made and used all four
    fc.beginFrame();
    expect(fc.takeInclude(inc, other), "a rendered frame dropped a parse it used");
    expect(fc.takeBvh(bk, bvhTook), "a rendered frame dropped a BVH it used");
    const ContentKey inc2 = includeKey("c.ftsl", text), inc3 = includeKey("d.ftsl", text);
    fc.keepInclude(inc2, parsed);   // frame 2 makes a parse of its own, then fails
    fc.endFrame(false);
    fc.beginFrame();
    expect(fc.takeInclude(inc2, other), "a failed frame dropped a parse it made");
    fc.endFrame(false);   // frame 3 used frame 2's parse, and fails too
    fc.beginFrame();
    expect(!fc.takeInclude(inc3, other), "a parse never kept is taken");
    fc.keepInclude(inc3, parsed);   // frame 4 misses, makes another, fails, and uses nothing else
    fc.endFrame(false);
    fc.beginFrame();
    expect(!fc.takeInclude(inc2, other), "a failed frame kept what an earlier failed frame left");
    expect(fc.takeInclude(inc, other) && fc.takePrimNear(nearK, nearTook),
           "a failed frame dropped the last good frame's");
    fc.endFrame(true);   // frame 5 rendered, using the parse and the near data, not the BVH
    fc.beginFrame();
    expect(!fc.takeBvh(bk, bvhTook), "a rendered frame kept a BVH it did not use");
    expect(!fc.findImage(imgK, imW, imH), "a rendered frame kept an image's decode it did not use");
    fc.endFrame(true);   // asked for the BVH alone, and missed
    fc.beginFrame();
    expect(!fc.takeInclude(inc, other), "a rendered frame kept a parse it did not use");
    fc.keepInclude(inc, parsed);
    fc.endFrame(true);
    fc.beginFrame();
    fc.endFrame(false);   // asked for nothing (failed before its load)
    fc.beginFrame();
    expect(fc.takeInclude(inc, other), "a frame that asked for nothing dropped what the cache held");
    fc.keepImage(imgK, 2, 1, std::vector<unsigned char>(imgPx));
    fc.clear();
    expect(!fc.takeInclude(inc, other) && !fc.findImage(imgK, imW, imH), "clear() left something held");

    // FTRACE_CACHE_VERIFY: a hit is made afresh, and a product that differs from the one held is reported.
    FrameCache vc(true);
    vc.beginFrame();
    vc.keepInclude(inc, parsed);
    expect(!vc.takeInclude(inc, other), "a hit under verification is not made afresh");
    vc.keepInclude(inc, parsed);
    expect(vc.verified_ == 1 && vc.failed_ == 0, "verification of an identical parse does not pass");
    std::vector<Block> altered = deepCopy(parsed);
    bool alteredNested = false;   // a nested value: the comparison is deep
    for (const Stmt& s : altered[0].stmts)
        if (s.val.block && !s.val.block->stmts.empty() && !s.val.block->stmts[0].val.words.empty()) {
            s.val.block->stmts[0].val.words[0] += "1";
            alteredNested = true;
        }
    expect(alteredNested, "the test's material has no nested value to alter");
    expect(!vc.takeInclude(inc, other), "a hit under verification is not made afresh");
    std::printf("[checkframecache] a VERIFY FAILED line is expected next:\n");
    std::fflush(stdout);   // before that stderr line
    vc.keepInclude(inc, altered);
    expect(vc.verified_ == 2 && vc.failed_ == 1, "verification does not report a parse that differs");

    if (fails) return false;
    std::printf("[checkframecache] PASS\n");
    return true;
}

// The cache of the -serve server this process is, while it serves (FrameCacheScope), for run() to hand the render's
// own load; null otherwise.
inline FrameCache*& activeFrameCache() {
    static FrameCache* c = nullptr;
    return c;
}
struct FrameCacheScope {
    explicit FrameCacheScope(FrameCache* c) { activeFrameCache() = c; }
    ~FrameCacheScope() { activeFrameCache() = nullptr; }
    FrameCacheScope(const FrameCacheScope&) = delete;
    FrameCacheScope& operator=(const FrameCacheScope&) = delete;
};

}  // namespace ftsl
