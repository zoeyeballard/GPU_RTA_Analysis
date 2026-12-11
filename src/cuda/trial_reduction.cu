#include "trial_reduction.hpp"
#include "kernel_info_impl.cuh"

#include <cub/device/device_segmented_reduce.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <cub/iterator/transform_input_iterator.cuh>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <iterator>

namespace gpu_rta {

namespace {

#define CUDA_REDUCE_CHECK(call)                                              \
    do {                                                                     \
        cudaError_t error = (call);                                          \
        if (error != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA reduction error %s:%d: %s\n",         \
                          __FILE__, __LINE__, cudaGetErrorString(error));   \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

// The original Phase 7 reduction, kept unchanged for comparison.
// Owns: one thread owns one set and loops over all of that set's trials.
// Reads/writes: reads trials jobs/misses/events words from
//   set*trials .. set*trials + trials-1; writes the four per-set totals.
// Divergence: none to speak of. Every thread loops exactly `trials` times
//   with no data-dependent branch except the last partial block's guard.
// Memory: not coalesced when trials is large. At loop step t, thread s reads
//   s*trials + t, so neighbouring threads are `trials` words apart. Example
//   with 64 trials: threads 0 and 1 read words 0 and 64, 256 bytes apart, so
//   the warp's 32 loads likely hit 32 separate memory segments (inferred,
//   not profiled). With 4 trials they are 16 bytes apart and the warp's
//   loads stay within a few segments.
// Measured in results/phase10_sim_reduction_bench.csv (1,000,000 sets,
//   median): at 64 trials this kernel took 34.14 ms against CUB's 12.94 ms;
//   at 4 trials it took 0.375 ms against CUB's 12.67 ms. So CUB wins on long
//   segments and this kernel wins on very short ones.
__global__ void reduce_trials_kernel(
    const std::uint32_t* trial_jobs,
    const std::uint32_t* trial_misses,
    const std::uint32_t* trial_events,
    std::uint32_t num_sets,
    std::uint32_t trials,
    std::uint32_t* set_jobs,
    std::uint32_t* set_misses,
    std::uint32_t* set_trials_with_miss,
    std::uint32_t* set_max_events) {
    // Custom reduction: one thread per set reads all trials for that set
    // and writes four set-wide aggregates.
    std::uint32_t set = blockIdx.x * blockDim.x + threadIdx.x;
    if (set >= num_sets) {
        return;
    }
    std::uint32_t jobs = 0;
    std::uint32_t misses = 0;
    std::uint32_t trials_with_miss = 0;
    std::uint32_t max_events = 0;
    for (std::uint32_t trial = 0; trial < trials; ++trial) {
        std::uint32_t id = set * trials + trial;
        jobs += trial_jobs[id];
        misses += trial_misses[id];
        trials_with_miss += trial_misses[id] != 0 ? 1u : 0u;
        max_events = max(max_events, trial_events[id]);
    }
    set_jobs[set] = jobs;
    set_misses[set] = misses;
    set_trials_with_miss[set] = trials_with_miss;
    set_max_events[set] = max_events;
}

// CUB path: each trial index is mapped to a 4-field aggregate and the
// segments are reduced in a single DeviceSegmentedReduce call, so the
// input is read once, as in the custom kernel.
// A segment here is one set's trials: set s covers [s*trials, (s+1)*trials).
// Example with 4 trials: set 2 is trials 8..11. CUB's time is nearly flat in
// segment length in the CSV above, consistent with it giving each segment a
// whole block of cooperating threads; that mechanism is inferred, not
// profiled.
struct TrialAggregate {
    std::uint32_t jobs;
    std::uint32_t misses;
    std::uint32_t trials_with_miss;
    std::uint32_t max_events;
};

struct CombineAggregate {
    // CUB calls this combine function to sum jobs/misses/counts and maximum
    // event counts across adjacent trial results.
    __host__ __device__ TrialAggregate operator()(
        const TrialAggregate& a, const TrialAggregate& b) const {
        return {a.jobs + b.jobs,
                a.misses + b.misses,
                a.trials_with_miss + b.trials_with_miss,
                a.max_events > b.max_events ? a.max_events : b.max_events};
    }
};

// Turns trial id k into its aggregate on the fly, so we never build an
// array of TrialAggregate structs in memory first.
struct LoadTrial {
    const std::uint32_t* jobs;
    const std::uint32_t* misses;
    const std::uint32_t* events;
    __host__ __device__ TrialAggregate operator()(std::uint32_t id) const {
        const std::uint32_t miss = misses[id];
        return {jobs[id], miss, miss != 0 ? 1u : 0u, events[id]};
    }
};

struct SegmentOffset {
    // A segment is [set*trials, (set+1)*trials), so CUB reduces one set
    // independently of every other set.
    std::uint32_t trials;
    __host__ __device__ std::uint32_t operator()(std::uint32_t set) const {
        return set * trials;
    }
};

// Output iterator that scatters each set's aggregate into the four
// struct-of-arrays outputs the custom kernel writes, so both paths share
// the same buffers and D2H copies.
struct ScatterReference {
    TrialReductionBuffers buffers;
    std::uint32_t index;
    __host__ __device__ ScatterReference& operator=(
        const TrialAggregate& value) {
        buffers.set_jobs[index] = value.jobs;
        buffers.set_misses[index] = value.misses;
        buffers.set_trials_with_miss[index] = value.trials_with_miss;
        buffers.set_max_events[index] = value.max_events;
        return *this;
    }
};

struct ScatterIterator {
    using iterator_category = std::random_access_iterator_tag;
    using value_type = TrialAggregate;
    using difference_type = std::ptrdiff_t;
    using pointer = void;
    using reference = ScatterReference;

    TrialReductionBuffers buffers;
    std::uint32_t index;

    __host__ __device__ ScatterReference operator*() const {
        return {buffers, index};
    }
    __host__ __device__ ScatterIterator operator+(
        difference_type offset) const {
        return {buffers, static_cast<std::uint32_t>(index + offset)};
    }
};

using TrialInput = cub::TransformInputIterator<
    TrialAggregate, LoadTrial, cub::CountingInputIterator<std::uint32_t>>;
using OffsetInput = cub::TransformInputIterator<
    std::uint32_t, SegmentOffset, cub::CountingInputIterator<std::uint32_t>>;

cudaError_t cub_reduce(void* d_temp,
                       std::size_t& temp_bytes,
                       const TrialReductionBuffers& buffers,
                       std::uint32_t num_sets,
                       std::uint32_t trials) {
    // Counting iterators turn integer trial/set ids into the values CUB sees;
    // the combine and scatter stages avoid separate per-field reductions.
    // begin[s] = s*trials and end[s] = (s+1)*trials, computed on demand, so
    // no offset array is stored either.
    const TrialInput input(
        cub::CountingInputIterator<std::uint32_t>(0),
        LoadTrial{buffers.trial_jobs, buffers.trial_misses,
                  buffers.trial_events});
    const OffsetInput begin(
        cub::CountingInputIterator<std::uint32_t>(0), SegmentOffset{trials});
    const OffsetInput end(
        cub::CountingInputIterator<std::uint32_t>(1), SegmentOffset{trials});
    return cub::DeviceSegmentedReduce::Reduce(
        d_temp, temp_bytes, input, ScatterIterator{buffers, 0},
        static_cast<int>(num_sets), begin, end, CombineAggregate{},
        TrialAggregate{0, 0, 0, 0});
}

}  // namespace

// CUB's two-call pattern: call Reduce once with d_temp == nullptr and it only
// writes the scratch size it needs into temp_bytes; allocate that much; then
// call again with the buffer to do the work. We make the first call here,
// before the timed region, so cudaMalloc never lands inside a measurement.
// The CSV records temp_bytes = 1 for this reduction, but the size can change
// with the CUB version, so we always ask.
std::size_t trial_reduction_temp_bytes(SimulatorCudaReduction reduction,
                                       std::uint32_t num_sets,
                                       std::uint32_t trials) {
    if (reduction == SimulatorCudaReduction::CustomKernel || num_sets == 0) {
        return 0;
    }
    std::size_t bytes = 0;
    CUDA_REDUCE_CHECK(cub_reduce(nullptr, bytes, TrialReductionBuffers{},
                                 num_sets, trials));
    return bytes;
}

void launch_trial_reduction(SimulatorCudaReduction reduction,
                            const TrialReductionBuffers& buffers,
                            std::uint32_t num_sets,
                            std::uint32_t trials,
                            void* d_temp,
                            std::size_t temp_bytes) {
    if (num_sets == 0) {
        return;
    }
    if (reduction == SimulatorCudaReduction::CustomKernel) {
        reduce_trials_kernel<<<(num_sets + 255) / 256, 256>>>(
            buffers.trial_jobs, buffers.trial_misses, buffers.trial_events,
            num_sets, trials,
            buffers.set_jobs, buffers.set_misses,
            buffers.set_trials_with_miss, buffers.set_max_events);
        CUDA_REDUCE_CHECK(cudaGetLastError());
        return;
    }
    std::size_t bytes = temp_bytes;
    CUDA_REDUCE_CHECK(cub_reduce(d_temp, bytes, buffers, num_sets, trials));
    CUDA_REDUCE_CHECK(cudaGetLastError());
}

const char* reduction_name(SimulatorCudaReduction reduction) {
    return reduction == SimulatorCudaReduction::Cub ? "cub-segmented"
                                                    : "custom-kernel";
}

KernelStaticInfo reduce_trials_kernel_info(int block_size) {
    return query_kernel_info("reduce_trials_kernel", reduce_trials_kernel,
                             block_size);
}

}  // namespace gpu_rta
