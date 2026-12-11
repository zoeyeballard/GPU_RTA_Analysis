#include "rta_phase5.hpp"
#include "kernel_info_impl.cuh"

#include "rta.hpp"

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace gpu_rta {

namespace {

#define CUDA_CHECK5(call)                                                    \
    do {                                                                     \
        cudaError_t error = (call);                                          \
        if (error != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,       \
                          __LINE__, cudaGetErrorString(error));              \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

__global__ void rta_warp_per_set_kernel(
    const std::uint32_t* C, const std::uint32_t* T,
    const std::uint32_t* D, const std::uint32_t* n,
    const std::uint32_t* permutation, std::uint32_t num_sets,
    std::uint32_t base_sorted_set,
    std::uint32_t* schedulable, std::uint32_t* first_failing,
    std::uint32_t* total_iterations,
    std::uint32_t* full_R, std::uint32_t* full_iterations) {
    // Divide all threads by 32: each warp owns exactly one task set.
    const std::uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= num_sets) {
        return;
    }
    const std::uint32_t lane = threadIdx.x & 31;
    const std::uint32_t sorted_set = base_sorted_set + warp;
    const std::uint32_t set =
        permutation != nullptr ? permutation[sorted_set] : sorted_set;
    const std::uint32_t count = n[set];

    std::uint32_t response = 0;
    std::uint32_t iterations = 0;
    std::uint32_t task_failed = 0;
    if (lane < count) {
        // lane i analyzes task i. This trades a serial task loop for 32
        // cooperating lanes and is why the block size must be a warp multiple.
        const std::size_t at =
            static_cast<std::size_t>(set) * MAX_TASKS + lane;
        response = C[at];
        const std::uint32_t deadline = D[at];

        for (;;) {
            std::uint64_t next = C[at];
            for (std::uint32_t j = 0; j < lane; ++j) {
                const std::size_t lower =
                    static_cast<std::size_t>(set) * MAX_TASKS + j;
                const std::uint64_t ceil_jobs =
                    (static_cast<std::uint64_t>(response) +
                     T[lower] - 1) / T[lower];
                next += ceil_jobs * C[lower];
            }
            ++iterations;
            if (next > deadline || next > UINT32_MAX) {
                response = next > UINT32_MAX
                    ? UINT32_MAX : static_cast<std::uint32_t>(next);
                task_failed = 1;
                break;
            }
            if (static_cast<std::uint32_t>(next) == response) {
                response = static_cast<std::uint32_t>(next);
                break;
            }
            response = static_cast<std::uint32_t>(next);
        }

        if (full_R != nullptr) {
            full_R[at] = response;
            full_iterations[at] = iterations;
        }
    }

    const std::uint32_t active_mask = __ballot_sync(0xffffffff, lane < count);
    // __ballot_sync builds a 32-bit mask; a set bit means that lane has a task.
    const std::uint32_t failed_mask =
        __ballot_sync(active_mask, task_failed != 0);

    if (lane == 0) {
        // Lane 0 is responsible for writing set-wide outputs.
        schedulable[set] = failed_mask == 0 ? 1 : 0;
        if (failed_mask == 0) {
            first_failing[set] = INVALID_TASK;
        } else {
            std::uint32_t failing = 0;
            while (((failed_mask >> failing) & 1u) == 0 &&
                   failing < MAX_TASKS) {
                ++failing;
            }
            first_failing[set] = failing;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        // Shuffle-based reduction: lanes exchange iteration counts pairwise,
        // halving the work until lane 0 has the sum.
        iterations += __shfl_down_sync(active_mask, iterations, offset);
    }
    if (lane == 0) {
        total_iterations[set] = iterations;
    }
}

void sort_permutation(const std::vector<std::uint32_t>& keys,
                      std::vector<std::uint32_t>& permutation) {
    const std::size_t count = permutation.size();
    thrust::device_vector<std::uint32_t> d_keys(count);
    thrust::device_vector<std::uint32_t> d_perm(count);
    d_keys.assign(keys.begin(), keys.end());
    thrust::sequence(d_perm.begin(), d_perm.end());
    thrust::sort_by_key(d_keys.begin(), d_keys.end(), d_perm.begin());
    thrust::copy(d_perm.begin(), d_perm.end(), permutation.begin());
}

}  // namespace

RtaPhase5Result rta_batch_phase5(const Batch& batch,
                                 RtaPhase5Variant variant,
                                 bool streams,
                                 int block_size,
                                 bool full) {
    RtaPhase5Result result;
    if (batch.num_sets == 0) {
        return result;
    }
    if (block_size < 32) {
        block_size = 32;
    }
    block_size = ((block_size + 31) / 32) * 32;

    std::vector<std::uint32_t> permutation(batch.num_sets);
    std::iota(permutation.begin(), permutation.end(), 0u);

    if (variant != RtaPhase5Variant::WarpNoBin) {
        std::vector<std::uint32_t> keys(batch.num_sets);
        if (variant == RtaPhase5Variant::WarpProxyBin) {
            for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
                const double utilization = batch.actual_utilization[s];
                const std::uint32_t bucket =
                    static_cast<std::uint32_t>(utilization * 20.0);
                keys[s] = batch.n[s] * 32u + bucket;
            }
        } else {
            std::vector<RtaSetResult> cpu = rta_batch(batch);
            for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
                keys[s] = cpu[s].total_iterations;
            }
        }
        sort_permutation(keys, permutation);
    }

    SetMajorSoA layout = to_set_major(batch);
    const std::size_t set_elements =
        static_cast<std::size_t>(batch.num_sets) * MAX_TASKS;
    std::uint32_t *d_C, *d_T, *d_D, *d_n, *d_perm,
                  *d_sched, *d_fail, *d_iters,
                  *d_full_R = nullptr, *d_full_iters = nullptr;
    CUDA_CHECK5(cudaMalloc(&d_C, set_elements * sizeof(std::uint32_t)));
    CUDA_CHECK5(cudaMalloc(&d_T, set_elements * sizeof(std::uint32_t)));
    CUDA_CHECK5(cudaMalloc(&d_D, set_elements * sizeof(std::uint32_t)));
    CUDA_CHECK5(cudaMalloc(&d_n, batch.num_sets * sizeof(std::uint32_t)));
    CUDA_CHECK5(cudaMalloc(&d_perm,
                           batch.num_sets * sizeof(std::uint32_t)));
    CUDA_CHECK5(cudaMalloc(&d_sched,
                           batch.num_sets * sizeof(std::uint32_t)));
    CUDA_CHECK5(cudaMalloc(&d_fail,
                           batch.num_sets * sizeof(std::uint32_t)));
    CUDA_CHECK5(cudaMalloc(&d_iters,
                           batch.num_sets * sizeof(std::uint32_t)));
    if (full) {
        CUDA_CHECK5(cudaMalloc(&d_full_R,
                               set_elements * sizeof(std::uint32_t)));
        CUDA_CHECK5(cudaMalloc(&d_full_iters,
                               set_elements * sizeof(std::uint32_t)));
    }

    std::vector<std::uint32_t> h_sched(batch.num_sets);
    std::vector<std::uint32_t> h_fail(batch.num_sets);
    std::vector<std::uint32_t> h_iters(batch.num_sets);
    std::vector<std::uint32_t> h_full_R(
        full ? set_elements : 0);
    std::vector<std::uint32_t> h_full_iters(
        full ? set_elements : 0);

    cudaEvent_t h2d_start, h2d_stop, kernel_start, kernel_stop,
                d2h_start, d2h_stop;
    CUDA_CHECK5(cudaEventCreate(&h2d_start));
    CUDA_CHECK5(cudaEventCreate(&h2d_stop));
    CUDA_CHECK5(cudaEventCreate(&kernel_start));
    CUDA_CHECK5(cudaEventCreate(&kernel_stop));
    CUDA_CHECK5(cudaEventCreate(&d2h_start));
    CUDA_CHECK5(cudaEventCreate(&d2h_stop));

    cudaStream_t streams_array[2] = {};
    if (streams) {
        // The two streams divide the set-major buffers into two ranges.
        // Async copies and kernels in each stream can overlap across ranges.
        CUDA_CHECK5(cudaStreamCreate(&streams_array[0]));
        CUDA_CHECK5(cudaStreamCreate(&streams_array[1]));
    }

    CUDA_CHECK5(cudaEventRecord(h2d_start));
    if (streams) {
        const std::uint32_t chunk =
            (batch.num_sets + 1) / 2;
        for (std::uint32_t stream = 0; stream < 2; ++stream) {
            const std::uint32_t begin = stream * chunk;
            const std::uint32_t end =
                std::min(batch.num_sets, begin + chunk);
            if (begin == end) continue;
            const std::size_t sets = end - begin;
            const std::size_t elements = sets * MAX_TASKS;
            std::uint32_t* C_ptr = d_C + begin * MAX_TASKS;
            std::uint32_t* T_ptr = d_T + begin * MAX_TASKS;
            std::uint32_t* D_ptr = d_D + begin * MAX_TASKS;
            CUDA_CHECK5(cudaMemcpyAsync(C_ptr,
                                        layout.C.data() + begin * MAX_TASKS,
                                        elements * sizeof(std::uint32_t),
                                        cudaMemcpyHostToDevice,
                                        streams_array[stream]));
            CUDA_CHECK5(cudaMemcpyAsync(T_ptr,
                                        layout.T.data() + begin * MAX_TASKS,
                                        elements * sizeof(std::uint32_t),
                                        cudaMemcpyHostToDevice,
                                        streams_array[stream]));
            CUDA_CHECK5(cudaMemcpyAsync(D_ptr,
                                        layout.D.data() + begin * MAX_TASKS,
                                        elements * sizeof(std::uint32_t),
                                        cudaMemcpyHostToDevice,
                                        streams_array[stream]));
            CUDA_CHECK5(cudaMemcpyAsync(d_n + begin,
                                        layout.n.data() + begin,
                                        sets * sizeof(std::uint32_t),
                                        cudaMemcpyHostToDevice,
                                        streams_array[stream]));
            CUDA_CHECK5(cudaMemcpyAsync(d_perm + begin,
                                        permutation.data() + begin,
                                        sets * sizeof(std::uint32_t),
                                        cudaMemcpyHostToDevice,
                                        streams_array[stream]));
        }
    } else {
        CUDA_CHECK5(cudaMemcpy(d_C, layout.C.data(),
                               set_elements * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice));
        CUDA_CHECK5(cudaMemcpy(d_T, layout.T.data(),
                               set_elements * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice));
        CUDA_CHECK5(cudaMemcpy(d_D, layout.D.data(),
                               set_elements * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice));
        CUDA_CHECK5(cudaMemcpy(d_n, layout.n.data(),
                               batch.num_sets * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice));
        CUDA_CHECK5(cudaMemcpy(d_perm, permutation.data(),
                               batch.num_sets * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice));
    }
    CUDA_CHECK5(cudaEventRecord(h2d_stop));
    CUDA_CHECK5(cudaEventSynchronize(h2d_stop));

    CUDA_CHECK5(cudaEventRecord(kernel_start));
    if (streams) {
        const std::uint32_t chunk =
            (batch.num_sets + 1) / 2;
        for (std::uint32_t stream = 0; stream < 2; ++stream) {
            const std::uint32_t begin = stream * chunk;
            const std::uint32_t end =
                std::min(batch.num_sets, begin + chunk);
            if (begin == end) continue;
            const std::uint32_t count = end - begin;
            const int warpsPerBlock = block_size / 32;
            const int blocks =
                (static_cast<int>(count) + warpsPerBlock - 1) /
                warpsPerBlock;
            rta_warp_per_set_kernel<<<blocks, block_size,
                                      0, streams_array[stream]>>>(
                d_C, d_T, d_D, d_n, d_perm, count, begin,
                d_sched, d_fail, d_iters,
                full ? d_full_R : nullptr,
                full ? d_full_iters : nullptr);
        }
    } else {
        const int warpsPerBlock = block_size / 32;
        const int blocks =
            (static_cast<int>(batch.num_sets) + warpsPerBlock - 1) /
            warpsPerBlock;
        rta_warp_per_set_kernel<<<blocks, block_size>>>(
            d_C, d_T, d_D, d_n, d_perm, batch.num_sets,
            0,
            d_sched, d_fail, d_iters,
            full ? d_full_R : nullptr, full ? d_full_iters : nullptr);
    }
    CUDA_CHECK5(cudaGetLastError());
    CUDA_CHECK5(cudaEventRecord(kernel_stop));
    CUDA_CHECK5(cudaEventSynchronize(kernel_stop));

    CUDA_CHECK5(cudaEventRecord(d2h_start));
    CUDA_CHECK5(cudaMemcpy(h_sched.data(), d_sched,
                           batch.num_sets * sizeof(std::uint32_t),
                           cudaMemcpyDeviceToHost));
    CUDA_CHECK5(cudaMemcpy(h_fail.data(), d_fail,
                           batch.num_sets * sizeof(std::uint32_t),
                           cudaMemcpyDeviceToHost));
    CUDA_CHECK5(cudaMemcpy(h_iters.data(), d_iters,
                           batch.num_sets * sizeof(std::uint32_t),
                           cudaMemcpyDeviceToHost));
    if (full) {
        CUDA_CHECK5(cudaMemcpy(h_full_R.data(), d_full_R,
                               set_elements * sizeof(std::uint32_t),
                               cudaMemcpyDeviceToHost));
        CUDA_CHECK5(cudaMemcpy(h_full_iters.data(), d_full_iters,
                               set_elements * sizeof(std::uint32_t),
                               cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK5(cudaEventRecord(d2h_stop));
    CUDA_CHECK5(cudaEventSynchronize(d2h_stop));

    float h2d = 0.0f, kernel = 0.0f, d2h = 0.0f;
    CUDA_CHECK5(cudaEventElapsedTime(&h2d, h2d_start, h2d_stop));
    CUDA_CHECK5(cudaEventElapsedTime(&kernel, kernel_start, kernel_stop));
    CUDA_CHECK5(cudaEventElapsedTime(&d2h, d2h_start, d2h_stop));

    CudaRtaOutput& out = result.output;
    out.timing.h2d_ms = h2d;
    out.timing.kernel_ms = kernel;
    out.timing.d2h_ms = d2h;
    out.sets.resize(batch.num_sets);
    for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
        RtaSetResult& set_result = out.sets[s];
        set_result.schedulable = h_sched[s] != 0;
        set_result.first_failing_task = h_fail[s];
        set_result.total_iterations = h_iters[s];
        set_result.tasks.reserve(batch.n[s]);
        for (std::uint32_t i = 0; i < batch.n[s]; ++i) {
            RtaTaskResult task;
            if (full) {
                const std::size_t at =
                    static_cast<std::size_t>(s) * MAX_TASKS + i;
                task.response_time = h_full_R[at];
                task.iterations = h_full_iters[at];
            }
            set_result.tasks.push_back(task);
        }
    }

    result.selected_block_size = block_size;
    cudaFree(d_C);
    cudaFree(d_T);
    cudaFree(d_D);
    cudaFree(d_n);
    cudaFree(d_perm);
    cudaFree(d_sched);
    cudaFree(d_fail);
    cudaFree(d_iters);
    cudaFree(d_full_R);
    cudaFree(d_full_iters);
    if (streams) {
        cudaStreamDestroy(streams_array[0]);
        cudaStreamDestroy(streams_array[1]);
    }
    cudaEventDestroy(h2d_start);
    cudaEventDestroy(h2d_stop);
    cudaEventDestroy(kernel_start);
    cudaEventDestroy(kernel_stop);
    cudaEventDestroy(d2h_start);
    cudaEventDestroy(d2h_stop);
    return result;
}

KernelStaticInfo rta_warp_per_set_kernel_info(int block_size) {
    return query_kernel_info("rta_warp_per_set_kernel",
                             rta_warp_per_set_kernel, block_size);
}

}  // namespace gpu_rta
