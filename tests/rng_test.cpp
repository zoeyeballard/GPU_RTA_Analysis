#include "rng.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

int main() {
    constexpr std::uint64_t seed = 0x123456789abcdef0ULL;
    double sum = 0.0;
    for (std::uint32_t i = 0; i < 100000; ++i) {
        const double u = gpu_rta::rng_uniform(seed, i, 0, i % 32, 0, 7, 0);
        if (u < 0.0 || u >= 1.0) {
            std::fprintf(stderr, "RNG produced out-of-range value\n");
            return 1;
        }
        sum += u;
        const double again = gpu_rta::rng_uniform(seed, i, 0, i % 32, 0, 7, 0);
        if (u != again) {
            std::fprintf(stderr, "RNG stream is not deterministic\n");
            return 1;
        }
    }
    const double mean = sum / 100000.0;
    if (mean < 0.49 || mean > 0.51) {
        std::fprintf(stderr, "RNG mean is not roughly uniform: %f\n", mean);
        return 1;
    }
    std::printf("RNG test: PASS (mean=%.6f)\n", mean);
    return 0;
}
