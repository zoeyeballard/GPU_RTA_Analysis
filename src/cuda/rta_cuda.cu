#include "rta_cuda.hpp"
#include "rta_cuda_launch.hpp"
#include "kernel_info_impl.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace gpu_rta {

namespace {

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t error = (call);                                          \
        if (error != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,       \
                          __LINE__, cudaGetErrorString(error));              \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

__global__ void rta_thread_per_set_kernel(
    const std::uint32_t* C, const std::uint32_t* T,
    const std::uint32_t* D, const std::uint32_t* n,
    std::uint32_t num_sets, std::uint32_t* schedulable,
    std::uint32_t* first_failing, std::uint32_t* total_iterations,
    std::uint32_t* full_R, std::uint32_t* full_iterations) {
    // 1D grid: each CUDA thread owns one set.
    const std::uint32_t set = blockIdx.x * blockDim.x + threadIdx.x;
    if (set >= num_sets) {
        return;
    }

    const std::uint32_t count = n[set];
    std::uint32_t set_schedulable = 1;
    std::uint32_t failing = INVALID_TASK;
    std::uint32_t iterations_total = 0;

    for (std::uint32_t i = 0; i < count && i < MAX_TASKS; ++i) {
        // Task-major layout means task i for set s is at i*num_sets+s.
        // This keeps the fixed-point loop identical to the CPU implementation.
        const std::size_t at = static_cast<std::size_t>(i) * num_sets + set;
        const std::uint32_t Ci = C[at];
        const std::uint32_t Di = D[at];
        std::uint32_t response = Ci;
        std::uint32_t iterations = 0;
        bool task_failed = false;

        for (;;) {
            std::uint64_t next = Ci;
            // Add interference from all earlier (higher-priority) tasks.
            for (std::uint32_t j = 0; j < i; ++j) {
                const std::size_t lower =
                    static_cast<std::size_t>(j) * num_sets + set;
                const std::uint64_t response64 = response;
                const std::uint64_t ceil_interference =
                    (response64 + T[lower] - 1) / T[lower];
                next += ceil_interference * C[lower];
            }
            ++iterations;

            if (next > Di || next > UINT32_MAX) {
                response = next > UINT32_MAX
                    ? UINT32_MAX : static_cast<std::uint32_t>(next);
                task_failed = true;
                break;
            }
            if (static_cast<std::uint32_t>(next) == response) {
                response = static_cast<std::uint32_t>(next);
                break;
            }
            response = static_cast<std::uint32_t>(next);
        }

        iterations_total += iterations;
        if (full_R != nullptr) {
            full_R[at] = response;
            full_iterations[at] = iterations;
        }
        if (task_failed && set_schedulable) {
            set_schedulable = 0;
            failing = i;
        }
    }

    schedulable[set] = set_schedulable;
    first_failing[set] = failing;
    total_iterations[set] = iterations_total;
}

}  // namespace

void launch_rta_thread_per_set(
    const std::uint32_t* C, const std::uint32_t* T, const std::uint32_t* D,
    const std::uint32_t* n, std::uint32_t num_sets,
    std::uint32_t* schedulable, std::uint32_t* first_failing,
    std::uint32_t* total_iterations, std::uint32_t* full_R,
    std::uint32_t* full_iterations, int block_size, cudaStream_t stream) {
    if (num_sets == 0) {
        return;
    }
    // Round up rather than truncate, then launch enough blocks to cover
    // every set. Threads with set >= num_sets leave through the guard above.
    const std::uint32_t blocks =
        (num_sets + static_cast<std::uint32_t>(block_size) - 1) /
        static_cast<std::uint32_t>(block_size);
    rta_thread_per_set_kernel<<<blocks, block_size, 0, stream>>>(
        C, T, D, n, num_sets, schedulable, first_failing, total_iterations,
        full_R, full_iterations);
    CUDA_CHECK(cudaGetLastError());
}

CudaRtaOutput rta_batch_cuda(const Batch& batch, int block_size, bool full) {
    if (batch.num_sets == 0) {
        CudaRtaOutput out;
        out.sets.clear();
        return out;
    }
    if (block_size <= 0) {
        throw std::invalid_argument("block_size must be positive");
    }

    TaskMajorSoA layout = to_task_major(batch);
    // The GPU's code is vectorized by set, so allocate one C/T/D value for
    // every (task, set) slot plus small arrays for set-level results.
    const std::size_t elements =
        static_cast<std::size_t>(MAX_TASKS) * batch.num_sets;

    std::uint32_t *d_C = nullptr, *d_T = nullptr, *d_D = nullptr,
                   *d_n = nullptr, *d_sched = nullptr,
                   *d_fail = nullptr, *d_iters = nullptr,
                   *d_full_R = nullptr, *d_full_iters = nullptr;

    CUDA_CHECK(cudaMalloc(&d_C, elements * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_T, elements * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_D, elements * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_n, batch.num_sets * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sched,
                          batch.num_sets * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_fail,
                          batch.num_sets * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_iters,
                          batch.num_sets * sizeof(std::uint32_t)));
    if (full) {
        CUDA_CHECK(cudaMalloc(&d_full_R,
                              elements * sizeof(std::uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_full_iters,
                              elements * sizeof(std::uint32_t)));
    }

    std::vector<std::uint32_t> h_sched(batch.num_sets);
    std::vector<std::uint32_t> h_fail(batch.num_sets);
    std::vector<std::uint32_t> h_iters(batch.num_sets);
    std::vector<std::uint32_t> h_full_R(full ? elements : 0);
    std::vector<std::uint32_t> h_full_iters(full ? elements : 0);

    CUDA_CHECK(cudaHostRegister(layout.C.data(),
                                layout.C.size() * sizeof(std::uint32_t),
                                cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister(layout.T.data(),
                                layout.T.size() * sizeof(std::uint32_t),
                                cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister(layout.D.data(),
                                layout.D.size() * sizeof(std::uint32_t),
                                cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister(layout.n.data(),
                                layout.n.size() * sizeof(std::uint32_t),
                                cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister(h_sched.data(),
                                h_sched.size() * sizeof(std::uint32_t),
                                cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister(h_fail.data(),
                                h_fail.size() * sizeof(std::uint32_t),
                                cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister(h_iters.data(),
                                h_iters.size() * sizeof(std::uint32_t),
                                cudaHostRegisterDefault));
    if (full) {
        CUDA_CHECK(cudaHostRegister(h_full_R.data(),
                                    h_full_R.size() * sizeof(std::uint32_t),
                                    cudaHostRegisterDefault));
        CUDA_CHECK(cudaHostRegister(h_full_iters.data(),
                                    h_full_iters.size() * sizeof(std::uint32_t),
                                    cudaHostRegisterDefault));
    }

    cudaEvent_t h2d_start, h2d_stop, kernel_start, kernel_stop,
                d2h_start, d2h_stop;
    CUDA_CHECK(cudaEventCreate(&h2d_start));
    CUDA_CHECK(cudaEventCreate(&h2d_stop));
    CUDA_CHECK(cudaEventCreate(&kernel_start));
    CUDA_CHECK(cudaEventCreate(&kernel_stop));
    CUDA_CHECK(cudaEventCreate(&d2h_start));
    CUDA_CHECK(cudaEventCreate(&d2h_stop));

    CUDA_CHECK(cudaEventRecord(h2d_start));
    // Copy the packed inputs from pinned/normal host memory to GPU memory.
    CUDA_CHECK(cudaMemcpy(d_C, layout.C.data(),
                          elements * sizeof(std::uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_T, layout.T.data(),
                          elements * sizeof(std::uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_D, layout.D.data(),
                          elements * sizeof(std::uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_n, layout.n.data(),
                          batch.num_sets * sizeof(std::uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(h2d_stop));
    CUDA_CHECK(cudaEventSynchronize(h2d_stop));

    const int blocks =
        (static_cast<int>(batch.num_sets) + block_size - 1) / block_size;
    CUDA_CHECK(cudaEventRecord(kernel_start));
    // <<<blocks, block_size>>> asks the GPU runtime to create blocks of
    // threads; the kernel internally maps each thread to a set.
    rta_thread_per_set_kernel<<<blocks, block_size>>>(
        d_C, d_T, d_D, d_n, batch.num_sets, d_sched, d_fail, d_iters,
        full ? d_full_R : nullptr, full ? d_full_iters : nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(kernel_stop));
    CUDA_CHECK(cudaEventSynchronize(kernel_stop));

    CUDA_CHECK(cudaEventRecord(d2h_start));
    // Copy compact set-level answers back before unpacking them into C++ types.
    CUDA_CHECK(cudaMemcpy(h_sched.data(), d_sched,
                          batch.num_sets * sizeof(std::uint32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fail.data(), d_fail,
                          batch.num_sets * sizeof(std::uint32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_iters.data(), d_iters,
                          batch.num_sets * sizeof(std::uint32_t),
                          cudaMemcpyDeviceToHost));
    if (full) {
        CUDA_CHECK(cudaMemcpy(h_full_R.data(), d_full_R,
                              elements * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_full_iters.data(), d_full_iters,
                              elements * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaEventRecord(d2h_stop));
    CUDA_CHECK(cudaEventSynchronize(d2h_stop));

    float h2d = 0.0f, kernel = 0.0f, d2h = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d, h2d_start, h2d_stop));
    CUDA_CHECK(cudaEventElapsedTime(&kernel, kernel_start, kernel_stop));
    CUDA_CHECK(cudaEventElapsedTime(&d2h, d2h_start, d2h_stop));

    CudaRtaOutput out;
    out.timing.h2d_ms = h2d;
    out.timing.kernel_ms = kernel;
    out.timing.d2h_ms = d2h;
    out.sets.resize(batch.num_sets);
    for (std::uint32_t s = 0; s < batch.num_sets; ++s) {
        RtaSetResult& result = out.sets[s];
        result.schedulable = h_sched[s] != 0;
        result.first_failing_task = h_fail[s];
        result.total_iterations = h_iters[s];
        result.tasks.reserve(batch.n[s]);
        for (std::uint32_t i = 0; i < batch.n[s] && i < MAX_TASKS; ++i) {
            RtaTaskResult task;
            if (full) {
                const std::size_t at =
                    static_cast<std::size_t>(i) * batch.num_sets + s;
                task.response_time = h_full_R[at];
                task.iterations = h_full_iters[at];
            }
            result.tasks.push_back(task);
        }
    }

    cudaFree(d_C);
    cudaFree(d_T);
    cudaFree(d_D);
    cudaFree(d_n);
    cudaFree(d_sched);
    cudaFree(d_fail);
    cudaFree(d_iters);
    cudaFree(d_full_R);
    cudaFree(d_full_iters);
    cudaHostUnregister(layout.C.data());
    cudaHostUnregister(layout.T.data());
    cudaHostUnregister(layout.D.data());
    cudaHostUnregister(layout.n.data());
    cudaHostUnregister(h_sched.data());
    cudaHostUnregister(h_fail.data());
    cudaHostUnregister(h_iters.data());
    if (full) {
        cudaHostUnregister(h_full_R.data());
        cudaHostUnregister(h_full_iters.data());
    }
    cudaEventDestroy(h2d_start);
    cudaEventDestroy(h2d_stop);
    cudaEventDestroy(kernel_start);
    cudaEventDestroy(kernel_stop);
    cudaEventDestroy(d2h_start);
    cudaEventDestroy(d2h_stop);
    return out;
}

KernelStaticInfo rta_thread_per_set_kernel_info(int block_size) {
    return query_kernel_info("rta_thread_per_set_kernel",
                             rta_thread_per_set_kernel, block_size);
}

}  // namespace gpu_rta
