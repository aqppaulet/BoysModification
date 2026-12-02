#pragma once
// Direct CUDA host adapter for GPUOpen/Orochi's MIT-licensed kernel.
// The vendor kernel is identical for the full-state and circular experiments.
// Only LOOKBACK_TABLE_SIZE differs. Packing/gathering are timed in both.
#include "boys_cuda_check.h"
#include <cub/cub.cuh>
#include <cstring>
#include <stdexcept>
#include <ParallelPrimitives/RadixSortKernels.h>
#include "constants.h"

namespace boys_opt {
__global__ void pack_onesweep(const Sortkey* keys, unsigned* keys32,
                             unsigned* index, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { keys32[i] = 255u - unsigned(keys[i]); index[i] = i; }
}
__global__ void gather_onesweep(const unsigned* keys32, const unsigned* index,
                const double* original_x, Sortkey* keys, double* x, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { keys[i] = Sortkey(255u - keys32[i]); x[i] = original_x[index[i]]; }
}

class OneSweep {
    unsigned count_, tiles_;
    unsigned *keys_[2]{}, *indices_[2]{}, *global_prefix_ = nullptr;
    unsigned *histogram_counter_ = nullptr, *tail_ = nullptr;
    unsigned long long* lookback_ = nullptr;
    int histogram_blocks_ = 0;
    cudaEvent_t marks_[5];
    double pack_ms_ = 0, hist_ms_ = 0, reorder_ms_ = 0, gather_ms_ = 0;
    static constexpr std::size_t lookback_size_ = std::size_t(Oro::LOOKBACK_TABLE_SIZE) * Oro::BIN_SIZE * 8;
public:
    OneSweep(int count, int /*categories*/)
        : count_(count), tiles_((unsigned(count) + Oro::RADIX_SORT_BLOCK_SIZE-1)/Oro::RADIX_SORT_BLOCK_SIZE) {
#if !BOYS_ORO_CIRCULAR
        if (tiles_ > Oro::LOOKBACK_TABLE_SIZE)
            throw std::runtime_error("full-state control capacity exceeded");
#endif
        for (int i=0;i<2;++i) {
            CUDA_CHECK(cudaMalloc(&keys_[i], std::size_t(count_)*sizeof(unsigned)));
            CUDA_CHECK(cudaMalloc(&indices_[i], std::size_t(count_)*sizeof(unsigned)));
        }
        CUDA_CHECK(cudaMalloc(&global_prefix_, 4*Oro::BIN_SIZE*sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&histogram_counter_, sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&tail_, sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&lookback_, lookback_size_));
        int device, active; cudaDeviceProp properties;
        CUDA_CHECK(cudaGetDevice(&device)); CUDA_CHECK(cudaGetDeviceProperties(&properties,device));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,GHistogram,
                    Oro::GHISTOGRAM_THREADS_PER_BLOCK,0));
        histogram_blocks_ = active * properties.multiProcessorCount;
        for (auto& e:marks_) CUDA_CHECK(cudaEventCreate(&e));
    }
    void run(const Sortkey* key, Sortkey* out_key, const double* x, double* out_x) {
        CUDA_CHECK(cudaEventRecord(marks_[0]));
        pack_onesweep<<<(count_+255)/256,256>>>(key,keys_[0],indices_[0],count_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(global_prefix_,0,4*Oro::BIN_SIZE*sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(histogram_counter_,0,sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(tail_,0,sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(lookback_,0,lookback_size_));
        CUDA_CHECK(cudaEventRecord(marks_[1]));
        GHistogram<<<histogram_blocks_,Oro::GHISTOGRAM_THREADS_PER_BLOCK>>>(
            keys_[0],count_,global_prefix_,0u,histogram_counter_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(marks_[2]));
        OnesweepReorderKeyPair64<<<tiles_,Oro::REORDER_NUMBER_OF_THREADS_PER_BLOCK>>>(
            keys_[0],keys_[1],indices_[0],indices_[1],count_,global_prefix_,lookback_,tail_,0u,0u);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(marks_[3]));
        gather_onesweep<<<(count_+255)/256,256>>>(keys_[1],indices_[1],x,out_key,out_x,count_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(marks_[4]));
    }
    void accumulate() {
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms,marks_[0],marks_[1])); pack_ms_+=ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms,marks_[1],marks_[2])); hist_ms_+=ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms,marks_[2],marks_[3])); reorder_ms_+=ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms,marks_[3],marks_[4])); gather_ms_+=ms;
    }
    std::size_t auxiliary_bytes() const {
        return std::size_t(count_)*16 + lookback_size_ + (4*Oro::BIN_SIZE+2)*sizeof(unsigned);
    }
    void print(int samples) const {
        printf("packing: %.6f [ms]\nhistogram: %.6f [ms]\nreorder: %.6f [ms]\ngather: %.6f [ms]\n",
               pack_ms_/samples,hist_ms_/samples,reorder_ms_/samples,gather_ms_/samples);
        printf("lookback_bytes: %llu\nlookback_capacity: %u\nlookback_blocks: %u\n",
               static_cast<unsigned long long>(lookback_size_),Oro::LOOKBACK_TABLE_SIZE,tiles_);
    }
    ~OneSweep() {
        for(auto& e:marks_) CUDA_CHECK(cudaEventDestroy(e));
        for(int i=0;i<2;++i) { CUDA_CHECK(cudaFree(keys_[i]));CUDA_CHECK(cudaFree(indices_[i])); }
        CUDA_CHECK(cudaFree(global_prefix_)); CUDA_CHECK(cudaFree(histogram_counter_));
        CUDA_CHECK(cudaFree(tail_)); CUDA_CHECK(cudaFree(lookback_));
    }
};
} // namespace boys_opt
