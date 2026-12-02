#pragma once
// Stable histogram / scan / scatter adaptation for Boys' 50/75 categories.
// This is NOT the optimized 2017 implementation. The optional scan uses
// the authors' CUDA Decoupled Fallback artifact, with an exclusive adapter.
#include "boys_cuda_check.h"
#include <cub/cub.cuh>
#include <cstddef>
#include <stdexcept>
#include "fallback/CSDLDF.cuh"
#include "constants.h"

namespace boys_opt {
constexpr int tile_size = 256;
constexpr int max_categories = 75;

__device__ __forceinline__ unsigned matching_lanes(Sortkey key, bool valid) {
    constexpr unsigned full = 0xffffffffu;
    unsigned group = __ballot_sync(full, valid);
    for (int b = 0; b < 8; ++b) {
        unsigned ones = __ballot_sync(full, ((key >> b) & 1) != 0);
        group &= ((key >> b) & 1) ? ones : ~ones;
    }
    return group;
}

__device__ __forceinline__ int category(Sortkey key, int categories) {
    // Ascending category order equals DESCENDING original key order.
    return categories - 1 - (int(key >> 6) * 25 + int(key & 63));
}

__global__ void histogram(const Sortkey* keys, unsigned* hist,
                          int count, int tiles, int categories) {
    __shared__ unsigned counts[max_categories];
    int tid = threadIdx.x;
    for (int c = tid; c < categories; c += blockDim.x) counts[c] = 0;
    __syncthreads();
    int i = blockIdx.x * tile_size + tid;
    bool valid = i < count;
    Sortkey key = valid ? keys[i] : 0;
    unsigned group = matching_lanes(key, valid);
    if (valid && (tid & 31) == __ffs(group) - 1)
        atomicAdd(&counts[category(key, categories)], __popc(group));
    __syncthreads();
    for (int c = tid; c < categories; c += blockDim.x)
        hist[std::size_t(c) * tiles + blockIdx.x] = counts[c];
}

__global__ void scatter(const Sortkey* keys, const double* values,
                        Sortkey* out_keys, double* out_values,
                        const unsigned* offsets, int count,
                        int tiles, int categories) {
    __shared__ unsigned warp_counts[8][max_categories];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int j = tid; j < 8 * max_categories; j += blockDim.x)
        warp_counts[j / max_categories][j % max_categories] = 0;
    __syncthreads();
    int i = blockIdx.x * tile_size + tid;
    bool valid = i < count;
    Sortkey key = valid ? keys[i] : 0;
    unsigned group = matching_lanes(key, valid);
    int c = valid ? category(key, categories) : 0;
    if (valid && lane == __ffs(group) - 1)
        warp_counts[warp][c] = __popc(group);
    __syncthreads();
    if (valid) {
        unsigned rank = __popc(group & ((1u << lane) - 1u));
        for (int w = 0; w < warp; ++w) rank += warp_counts[w][c];
        unsigned dst = offsets[std::size_t(c) * tiles + blockIdx.x] + rank;
        out_keys[dst] = key;
        out_values[dst] = values[i];
    }
}

__global__ void inclusive_to_exclusive(unsigned* values, const unsigned* input, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) values[i] -= input[i];
}

class Multisplit {
    int count_, tiles_, categories_;
    unsigned *hist_ = nullptr, *offsets_ = nullptr;
    void* scratch_ = nullptr;
    std::size_t scratch_bytes_ = 0, entries_ = 0;
    bool fallback_ = false;
    unsigned *states_ = nullptr, *bump_ = nullptr;
    int scan_partitions_ = 0;
    cudaEvent_t marks_[4];
    double hist_ms_ = 0, scan_ms_ = 0, scatter_ms_ = 0;
public:
    Multisplit(int count, int categories, bool fallback = false)
        : count_(count), tiles_((count + tile_size - 1) / tile_size),
          categories_(categories), entries_(std::size_t(tiles_) * categories), fallback_(fallback) {
        CUDA_CHECK(cudaMalloc(&hist_, entries_ * sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&offsets_, entries_ * sizeof(unsigned)));
        if (fallback_) {
            if (entries_ % 4) throw std::runtime_error("Fallback input must be a multiple of four");
            scan_partitions_ = int((entries_ + 4095) / 4096);
            CUDA_CHECK(cudaMalloc(&states_, scan_partitions_ * 2 * sizeof(unsigned)));
            CUDA_CHECK(cudaMalloc(&bump_, sizeof(unsigned)));
        } else {
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scratch_bytes_,
                        hist_, offsets_, int(entries_)));
            CUDA_CHECK(cudaMalloc(&scratch_, scratch_bytes_));
        }
        for (auto& e : marks_) CUDA_CHECK(cudaEventCreate(&e));
    }
    void run(const Sortkey* key, Sortkey* out_key,
             const double* x, double* out_x) {
        CUDA_CHECK(cudaEventRecord(marks_[0]));
        histogram<<<tiles_, tile_size>>>(key, hist_, count_, tiles_, categories_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(marks_[1]));
        if (fallback_) {
            CUDA_CHECK(cudaMemset(states_, 0, scan_partitions_ * 2 * sizeof(unsigned)));
            CUDA_CHECK(cudaMemset(bump_, 0, sizeof(unsigned)));
            ChainedScanDecoupledFallback::CSDLDFInclusive<8,4><<<scan_partitions_,256>>>(
                hist_, offsets_, states_, bump_, unsigned(entries_ / 4));
            CUDA_CHECK(cudaGetLastError());
            inclusive_to_exclusive<<<(entries_+255)/256,256>>>(offsets_,hist_,int(entries_));
            CUDA_CHECK(cudaGetLastError());
        } else {
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scratch_, scratch_bytes_,
                        hist_, offsets_, int(entries_)));
        }
        CUDA_CHECK(cudaEventRecord(marks_[2]));
        scatter<<<tiles_, tile_size>>>(key, x, out_key, out_x, offsets_,
                                       count_, tiles_, categories_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(marks_[3]));
    }
    // Called only after the enclosing sorting end event has synchronized.
    void accumulate() {
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, marks_[0], marks_[1])); hist_ms_ += ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, marks_[1], marks_[2])); scan_ms_ += ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, marks_[2], marks_[3])); scatter_ms_ += ms;
    }
    std::size_t auxiliary_bytes() const {
        return 2 * entries_ * sizeof(unsigned) + scratch_bytes_
            + (fallback_ ? (scan_partitions_ * 2 + 1) * sizeof(unsigned) : 0);
    }
    void print(int samples) const {
        printf("histogram: %.6f [ms]\nscan: %.6f [ms]\nscatter: %.6f [ms]\n",
               hist_ms_ / samples, scan_ms_ / samples, scatter_ms_ / samples);
    }
    ~Multisplit() {
        for (auto& e : marks_) CUDA_CHECK(cudaEventDestroy(e));
        CUDA_CHECK(cudaFree(hist_)); CUDA_CHECK(cudaFree(offsets_));
        CUDA_CHECK(cudaFree(scratch_));
        CUDA_CHECK(cudaFree(states_)); CUDA_CHECK(cudaFree(bump_));
    }
};
} // namespace boys_opt
