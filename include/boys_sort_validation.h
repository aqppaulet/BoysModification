#pragma once
#include "boys_cuda_check.h"
// Load CUB/Thrust and standard headers before upstream's short A/B/C/D macros.
#include <cub/cub.cuh>
#include <array>
#include <vector>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include "constants.h"

inline Sortkey boys_reference_key(Degree n, double x, bool single) {
    unsigned method = single ? unsigned(x < A_RS * n + B_RS)
        : (x < A_TR * n + B_TR ? 2u : unsigned(x < A_RS * n + B_RS));
    return Sortkey((method << 6) | n);
}

// Exact full-record check, including stability and every double's bit pattern.
// Performed AFTER all timed samples and BEFORE replacing the host input order.
inline void verify_and_return_sort(Degree* n, double* x, int count,
            bool single, const Sortkey* device_key, const double* device_x) {
    std::vector<Sortkey> actual_key(count);
    std::vector<double> actual_x(count);
    CUDA_CHECK(cudaMemcpy(actual_key.data(), device_key,
                         std::size_t(count), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(actual_x.data(), device_x,
                         std::size_t(count) * sizeof(double), cudaMemcpyDeviceToHost));
    std::array<std::size_t, 256> counts{}, next{};
    for (int i = 0; i < count; ++i) ++counts[boys_reference_key(n[i], x[i], single)];
    std::size_t pos = 0;
    for (int k = 255; k >= 0; --k) { next[k] = pos; pos += counts[k]; }
    for (int i = 0; i < count; ++i) {
        Sortkey key = boys_reference_key(n[i], x[i], single);
        std::size_t dst = next[key]++;
        if (actual_key[dst] != key || std::memcmp(&actual_x[dst], &x[i], sizeof(double)))
            throw std::runtime_error("sort lost/reordered a record or changed a double");
    }
    std::copy(actual_x.begin(), actual_x.end(), x);
    for (int i = 0; i < count; ++i) n[i] = actual_key[i] & 63;
    printf("sort_validation: passed (all records, stable, bitwise)\n");
}
