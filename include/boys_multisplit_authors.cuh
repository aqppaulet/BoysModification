#pragma once
// Educational adaptation of the actual 2017 BMS kernels. Preserve their license.
// Values in the published shared-memory layout are uint32. Move uint32 indices,
// then gather original FP64 values. All adapter work is included in sort timing.
#include "boys_cuda_check.h"
#include <cub/cub.cuh>
#include <cstddef>
#include <stdexcept>
#include <gpumultisplit/api/multisplit.cuh>
#include "constants.h"

namespace boys_opt {
struct AuthorsBucket {
    unsigned categories;
    __host__ __device__ unsigned operator()(unsigned key) const {
        return categories - 1 - ((key >> 6) * 25 + (key & 63));
    }
};
__global__ void pack_authors(const Sortkey* key, unsigned* out_key,
                             unsigned* index, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { out_key[i] = key[i]; index[i] = i; }
}
__global__ void gather_authors(const unsigned* key, const unsigned* index,
        const double* original_x, Sortkey* out_key, double* out_x, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { out_key[i] = Sortkey(key[i]); out_x[i] = original_x[index[i]]; }
}

class AuthorsMultisplit {
    unsigned count_, categories_, buckets_, tiles_;
    unsigned *keys_[2]{}, *indices_[2]{}, *hist_ = nullptr;
    void* scratch_ = nullptr;
    std::size_t scratch_bytes_ = 0;
    cudaEvent_t marks_[6];
    double ms_[5]{};
public:
    AuthorsMultisplit(int count, int categories)
        : count_(count), categories_(categories), buckets_(categories <= 64 ? 64 : 128),
          tiles_((unsigned(count) + 1023) / 1024) {
        static_assert(NUM_WARPS_KV_6 == 8 && NUM_ROLLS_KV_6 == 4, "paper BMS config");
        static_assert(NUM_WARPS_KV_7 == 8 && NUM_ROLLS_KV_7 == 4, "paper BMS config");
        if (categories != 50 && categories != 75) throw std::runtime_error("Unexpected Boys category count");
        for (int i=0;i<2;++i) {
            CUDA_CHECK(cudaMalloc(&keys_[i], std::size_t(count_)*4));
            CUDA_CHECK(cudaMalloc(&indices_[i], std::size_t(count_)*4));
        }
        CUDA_CHECK(cudaMalloc(&hist_, std::size_t(buckets_)*tiles_*4));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr,scratch_bytes_,hist_,hist_,buckets_*tiles_));
        CUDA_CHECK(cudaMalloc(&scratch_,scratch_bytes_));
        for (auto& event:marks_) CUDA_CHECK(cudaEventCreate(&event));
    }
    void run(const Sortkey* key, Sortkey* out_key, const double* x, double* out_x) {
        AuthorsBucket bucket{categories_};
        CUDA_CHECK(cudaEventRecord(marks_[0]));
        pack_authors<<<(count_+255)/256,256>>>(key,keys_[0],indices_[0],count_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(marks_[1]));
        if (buckets_ == 64)
            BMS_prescan_64bucket_256<NUM_ROLLS_KV_6><<<tiles_,256>>>(keys_[0],count_,hist_,bucket);
        else
            BMS_prescan_128bucket_256<NUM_ROLLS_KV_7><<<tiles_,256>>>(keys_[0],count_,hist_,bucket);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(marks_[2]));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scratch_,scratch_bytes_,hist_,hist_,buckets_*tiles_));
        CUDA_CHECK(cudaEventRecord(marks_[3]));
        if (buckets_ == 64)
            BMS_postscan_64bucket_256_pairs<NUM_ROLLS_KV_6><<<tiles_,256>>>(
                keys_[0],indices_[0],keys_[1],indices_[1],count_,hist_,bucket);
        else
            BMS_postscan_128bucket_256_pairs<NUM_ROLLS_KV_7><<<tiles_,256>>>(
                keys_[0],indices_[0],keys_[1],indices_[1],count_,hist_,bucket);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(marks_[4]));
        gather_authors<<<(count_+255)/256,256>>>(keys_[1],indices_[1],x,out_key,out_x,count_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(marks_[5]));
    }
    void accumulate() {
        float elapsed;
        for (int i=0;i<5;++i) {
            CUDA_CHECK(cudaEventElapsedTime(&elapsed,marks_[i],marks_[i+1]));ms_[i]+=elapsed;
        }
    }
    std::size_t auxiliary_bytes() const {
        return std::size_t(count_)*16 + std::size_t(buckets_)*tiles_*4 + scratch_bytes_;
    }
    void print(int samples) const {
        const char* names[]={"packing","histogram","scan","scatter","gather"};
        for(int i=0;i<5;++i) printf("%s: %.6f [ms]\n",names[i],ms_[i]/samples);
        printf("authors_buckets: %u\nauthors_active_categories: %u\nauthors_tiles: %u\n",
               buckets_,categories_,tiles_);
    }
    ~AuthorsMultisplit() {
        for(auto& event:marks_) CUDA_CHECK(cudaEventDestroy(event));
        for(int i=0;i<2;++i) { CUDA_CHECK(cudaFree(keys_[i]));CUDA_CHECK(cudaFree(indices_[i])); }
        CUDA_CHECK(cudaFree(hist_));CUDA_CHECK(cudaFree(scratch_));
    }
};
}
