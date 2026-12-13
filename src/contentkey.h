// contentkey.h -- a product's key by the content of everything it is made from: a 128-bit XXH3 hash
// (third_party/xxhash.h) fed piece by piece. ANIM-UNIFY stage b's frame cache keys every product so, never by an
// address: a -serve server builds each frame's scene afresh, often at the same address as the last.
//
// Feed it only data without padding bytes (doubles, floats, integers, structs of nothing else, arrays of them,
// strings by size and bytes): padding is indeterminate, and two equal products would hash apart. A key that
// differs where the content is equal (a -0.0 for a 0.0, say) costs a cache miss, never a wrong product.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#ifndef XXH_INLINE_ALL
#define XXH_INLINE_ALL
#endif
#include "third_party/xxhash.h"

#include "contentid.h"

class ContentHasher {
public:
    // `what` names the kind of product, so two kinds fed the same bytes still key apart.
    explicit ContentHasher(const char* what) {
        XXH3_128bits_reset(&st_);
        str(what);
    }
    ContentHasher& bytes(const void* p, std::size_t n) {
        XXH3_128bits_update(&st_, p, n);
        return *this;
    }
    template <class T>
    ContentHasher& pod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>, "a content key hashes plain data");
        return bytes(&v, sizeof v);
    }
    // A run of plain values, by its length and its bytes.
    template <class T>
    ContentHasher& span(const T* p, std::size_t n) {
        static_assert(std::is_trivially_copyable_v<T>, "a content key hashes plain data, not what points at it");
        pod((std::uint64_t)n);
        return bytes(p, n * sizeof(T));
    }
    template <class T>
    ContentHasher& span(const std::vector<T>& v) { return span(v.data(), v.size()); }
    ContentHasher& str(const std::string& s) {
        pod((std::uint64_t)s.size());
        return bytes(s.data(), s.size());
    }
    ContentHasher& str(const char* s) { return str(std::string(s)); }
    ContentKey key() const {
        const XXH128_hash_t h = XXH3_128bits_digest(&st_);
        return {h.low64, h.high64};
    }

private:
    XXH3_state_t st_;
};

// An image's key by its encoded bytes (a PNG's, a JPEG's): the one every TextureStore keeps the image's decode under.
inline ContentKey imageContentKey(const unsigned char* bytes, std::size_t n) {
    return ContentHasher("image/1").span(bytes, n).key();
}
