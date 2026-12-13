// contentid.h -- the 128-bit key a product is stored under by its content (contentkey.h's ContentHasher makes
// one). Apart from the hasher, so that a header the device code includes (scene.h, its AccelStore) can name it.
#pragma once
#include <cstdint>

struct ContentKey {
    std::uint64_t lo = 0, hi = 0;
    bool operator<(const ContentKey& o) const { return hi != o.hi ? hi < o.hi : lo < o.lo; }   // a map's order
    bool operator==(const ContentKey& o) const { return lo == o.lo && hi == o.hi; }
};
