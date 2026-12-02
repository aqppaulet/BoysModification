// Native uint32 BMS benchmark for the supplied GPU Multisplit paper.
// Uses the authors' licensed kernels, not the custom Boys histogram/scatter.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <gpumultisplit/api/multisplit.cuh>

#define CHECK(call) do { auto code=(call); if(code!=cudaSuccess) { \
    std::cerr<<#call<<": "<<cudaGetErrorString(code)<<"\n";std::exit(2); } } while(0)
struct DeltaBucket {
    unsigned shift;
    __host__ __device__ unsigned operator()(unsigned key) const { return key >> shift; }
};
__global__ void init_index(unsigned* index, unsigned count) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) index[i]=i;
}
struct Stats {
    double mean,median,sd;
    explicit Stats(std::vector<double> values) {
        mean=std::accumulate(values.begin(),values.end(),0.0)/values.size();
        double sum=0;for(auto x:values)sum+=(x-mean)*(x-mean);
        sd=values.size()>1?std::sqrt(sum/(values.size()-1)):0;
        std::sort(values.begin(),values.end());
        median=(values[(values.size()-1)/2]+values[values.size()/2])/2;
    }
};
int main(int argc,char** argv) {
  try {
    if(argc!=7) throw std::runtime_error("Usage: native_multisplit count buckets pairs samples distribution seed");
    unsigned count=std::stoul(argv[1]), buckets=std::stoul(argv[2]);
    bool pairs=std::stoi(argv[3]);int samples=std::stoi(argv[4]);
    std::string distribution=argv[5];unsigned seed=std::stoul(argv[6]);
    if(!count || count>(1u<<25) || buckets<2 || buckets>256 || (buckets&(buckets-1)) || samples<2)
        throw std::runtime_error("Input outside validated native benchmark range");
    if(distribution!="uniform" && distribution!="single_bucket") throw std::runtime_error("Unknown distribution");
    unsigned bits=0;for(unsigned x=buckets;x>1;x>>=1)++bits;
    DeltaBucket bucket{32-bits};
    std::mt19937 generator(seed);std::vector<unsigned> input(count);
    std::vector<std::size_t> counts(buckets,0),start(buckets,0);
    std::uint64_t hash=14695981039346656037ULL;
    for(unsigned i=0;i<count;++i) {
        unsigned key=generator();if(distribution=="single_bucket") key>>=bits;
        input[i]=key;++counts[bucket(key)];hash=(hash^key)*1099511628211ULL;
    }
    std::exclusive_scan(counts.begin(),counts.end(),start.begin(),std::size_t(0));
    unsigned *in=nullptr,*bms_out=nullptr,*cub_out=nullptr,*index=nullptr,*bms_val=nullptr,*cub_val=nullptr;
    std::size_t bytes=std::size_t(count)*4;
    CHECK(cudaMalloc(&in,bytes));CHECK(cudaMalloc(&bms_out,bytes));CHECK(cudaMalloc(&cub_out,bytes));
    CHECK(cudaMemcpy(in,input.data(),bytes,cudaMemcpyHostToDevice));
    if(pairs) {
        CHECK(cudaMalloc(&index,bytes));CHECK(cudaMalloc(&bms_val,bytes));CHECK(cudaMalloc(&cub_val,bytes));
        init_index<<<(count+255)/256,256>>>(index,count);CHECK(cudaGetLastError());
    }
    multisplit_context context(buckets);
    if(pairs)multisplit_allocate_key_value(count,context);
    else multisplit_allocate_key_only(count,context);
    CHECK(cudaGetLastError());
    void* cub_scratch=nullptr;std::size_t cub_bytes=0;
    if(pairs)CHECK(cub::DeviceRadixSort::SortPairs(nullptr,cub_bytes,in,cub_out,index,cub_val,count,32-bits,32));
    else CHECK(cub::DeviceRadixSort::SortKeys(nullptr,cub_bytes,in,cub_out,count,32-bits,32));
    CHECK(cudaMalloc(&cub_scratch,cub_bytes));
    auto run_bms=[&](){
        if(pairs)multisplit_key_value(in,index,bms_out,bms_val,count,context,bucket);
        else multisplit_key_only(in,bms_out,count,context,bucket);
        CHECK(cudaGetLastError());
    };
    auto run_cub=[&](){
        if(pairs)CHECK(cub::DeviceRadixSort::SortPairs(cub_scratch,cub_bytes,in,cub_out,index,cub_val,count,32-bits,32));
        else CHECK(cub::DeviceRadixSort::SortKeys(cub_scratch,cub_bytes,in,cub_out,count,32-bits,32));
    };
    auto verify=[&](unsigned* keys,unsigned* values){
        std::vector<unsigned> result(count),result_index(pairs?count:0);
        CHECK(cudaMemcpy(result.data(),keys,bytes,cudaMemcpyDeviceToHost));
        if(pairs)CHECK(cudaMemcpy(result_index.data(),values,bytes,cudaMemcpyDeviceToHost));
        auto next=start;
        for(unsigned i=0;i<count;++i) {
            std::size_t dst=next[bucket(input[i])]++;
            if(result[dst]!=input[i] || (pairs && result_index[dst]!=i))
                throw std::runtime_error("Exact stable permutation verification failed at input "+std::to_string(i));
        }
    };
    run_bms();run_cub();CHECK(cudaDeviceSynchronize());
    verify(bms_out,bms_val);verify(cub_out,cub_val);
    cudaEvent_t begin,end;CHECK(cudaEventCreate(&begin));CHECK(cudaEventCreate(&end));
    auto timed=[&](const std::function<void()>& work){
        CHECK(cudaEventRecord(begin));work();CHECK(cudaEventRecord(end));CHECK(cudaEventSynchronize(end));
        float elapsed;CHECK(cudaEventElapsedTime(&elapsed,begin,end));return double(elapsed);
    };
    std::vector<double> bms_times,cub_times;
    for(int i=0;i<samples;++i) {
        if(i%2) {cub_times.push_back(timed(run_cub));bms_times.push_back(timed(run_bms));}
        else {bms_times.push_back(timed(run_bms));cub_times.push_back(timed(run_cub));}
    }
    verify(bms_out,bms_val);verify(cub_out,cub_val);
    Stats bms(bms_times),cub(cub_times);
    auto array=[](const std::vector<double>& values){
        std::cout<<'[';for(std::size_t i=0;i<values.size();++i){if(i)std::cout<<',';std::cout<<values[i];}std::cout<<']';
    };
    std::cout<<std::setprecision(12)<<"{\"count\":"<<count<<",\"buckets\":"<<buckets
       <<",\"pairs\":"<<(pairs?"true":"false")<<",\"samples\":"<<samples
       <<",\"distribution\":\""<<distribution<<"\",\"seed\":"<<seed
       <<",\"input_hash\":\""<<std::hex<<hash<<std::dec<<"\",\"validated\":true,\"cub_version\":"<<CUB_VERSION
       <<",\"bms_mean_ms\":"<<bms.mean<<",\"bms_median_ms\":"<<bms.median<<",\"bms_sd_ms\":"<<bms.sd
       <<",\"cub_mean_ms\":"<<cub.mean<<",\"cub_median_ms\":"<<cub.median<<",\"cub_sd_ms\":"<<cub.sd
       <<",\"speedup_vs_cub\":"<<cub.median/bms.median
       <<",\"bms_aux_bytes\":"<<(std::size_t(buckets)*context.num_sub_prob*4+context.temp_storage_bytes)
       <<",\"cub_aux_bytes\":"<<cub_bytes<<",\"bms_gitems_s\":"<<count/bms.median/1e6
       <<",\"cub_gitems_s\":"<<count/cub.median/1e6<<",\"bms_samples_ms\":";
    array(bms_times);std::cout<<",\"cub_samples_ms\":";array(cub_times);std::cout<<"}\n";
    CHECK(cudaEventDestroy(begin));CHECK(cudaEventDestroy(end));multisplit_release_memory(context);
    CHECK(cudaFree(cub_scratch));CHECK(cudaFree(in));CHECK(cudaFree(bms_out));CHECK(cudaFree(cub_out));
    CHECK(cudaFree(index));CHECK(cudaFree(bms_val));CHECK(cudaFree(cub_val));
  } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
