#include "rta_gpu_session.hpp"

#include "rta_cuda_launch.hpp"

#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace gpu_rta {

namespace {

#define CUDA_SESSION_CHECK(call)                                             \
    do {                                                                     \
        cudaError_t error = (call);                                          \
        if (error != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA session error %s:%d: %s\n",           \
                          __FILE__, __LINE__, cudaGetErrorString(error));   \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

// Why pinned memory: cudaMallocHost returns page-locked memory that the copy
// engine can DMA from directly, which cudaMemcpyAsync needs in order to be
// truly asynchronous. Pinning is slow, so the session pins once at
// construction and reuses the buffers for every run.
template <typename T>
T* host_alloc(std::size_t count) {
    void* p = nullptr;
    CUDA_SESSION_CHECK(cudaMallocHost(&p, count * sizeof(T)));
    return static_cast<T*>(p);
}

template <typename T>
T* device_alloc(std::size_t count) {
    void* p = nullptr;
    CUDA_SESSION_CHECK(cudaMalloc(&p, count * sizeof(T)));
    return static_cast<T*>(p);
}

}  // namespace

struct CudaRtaStreamSession::Impl {
    std::uint32_t max_sets = 0;
    bool full = false;
    int block_size = 128;
    std::uint32_t subchunks = 1;
    std::vector<cudaStream_t> streams;
    // Four events per sub-chunk: h2d start, kernel start, d2h start, d2h end.
    std::vector<cudaEvent_t> events;

    // Sub-chunk k of a run occupies [begin_k * MAX_TASKS, ...) in the
    // per-task buffers (task-major with stride = sub-chunk size) and
    // [begin_k, end_k) in the per-set buffers, so sub-chunks never alias.
    std::uint32_t *h_C, *h_T, *h_D, *h_n, *h_sched, *h_fail, *h_iters,
        *h_R = nullptr, *h_I = nullptr;
    std::uint32_t *d_C, *d_T, *d_D, *d_n, *d_sched, *d_fail, *d_iters,
        *d_R = nullptr, *d_I = nullptr;
};

CudaRtaStreamSession::CudaRtaStreamSession(std::uint32_t max_sets, bool full,
                                           int block_size,
                                           std::uint32_t streams,
                                           std::uint32_t subchunks)
    : impl_(new Impl) {
    if (max_sets == 0 || block_size <= 0 || streams == 0 || subchunks == 0) {
        throw std::invalid_argument("invalid CUDA RTA session config");
    }
    Impl& s = *impl_;
    s.max_sets = max_sets;
    s.full = full;
    s.block_size = block_size;
    s.subchunks = subchunks;
    s.streams.resize(streams);
    // Non-blocking streams allow separate copies/kernels to be scheduled
    // concurrently instead of silently joining the GPU's default stream.
    for (cudaStream_t& stream : s.streams) {
        CUDA_SESSION_CHECK(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    s.events.resize(4 * static_cast<std::size_t>(subchunks));
    for (cudaEvent_t& event : s.events) {
        CUDA_SESSION_CHECK(cudaEventCreate(&event));
    }
    const std::size_t task_elems =
        static_cast<std::size_t>(max_sets) * MAX_TASKS;
    s.h_C = host_alloc<std::uint32_t>(task_elems);
    s.h_T = host_alloc<std::uint32_t>(task_elems);
    s.h_D = host_alloc<std::uint32_t>(task_elems);
    s.h_n = host_alloc<std::uint32_t>(max_sets);
    s.h_sched = host_alloc<std::uint32_t>(max_sets);
    s.h_fail = host_alloc<std::uint32_t>(max_sets);
    s.h_iters = host_alloc<std::uint32_t>(max_sets);
    s.d_C = device_alloc<std::uint32_t>(task_elems);
    s.d_T = device_alloc<std::uint32_t>(task_elems);
    s.d_D = device_alloc<std::uint32_t>(task_elems);
    s.d_n = device_alloc<std::uint32_t>(max_sets);
    s.d_sched = device_alloc<std::uint32_t>(max_sets);
    s.d_fail = device_alloc<std::uint32_t>(max_sets);
    s.d_iters = device_alloc<std::uint32_t>(max_sets);
    if (full) {
        s.h_R = host_alloc<std::uint32_t>(task_elems);
        s.h_I = host_alloc<std::uint32_t>(task_elems);
        s.d_R = device_alloc<std::uint32_t>(task_elems);
        s.d_I = device_alloc<std::uint32_t>(task_elems);
    }
}

CudaRtaStreamSession::~CudaRtaStreamSession() {
    Impl& s = *impl_;
    for (std::uint32_t* p : {s.h_C, s.h_T, s.h_D, s.h_n, s.h_sched, s.h_fail,
                             s.h_iters, s.h_R, s.h_I}) {
        if (p) cudaFreeHost(p);
    }
    for (std::uint32_t* p : {s.d_C, s.d_T, s.d_D, s.d_n, s.d_sched, s.d_fail,
                             s.d_iters, s.d_R, s.d_I}) {
        if (p) cudaFree(p);
    }
    for (cudaEvent_t event : s.events) cudaEventDestroy(event);
    for (cudaStream_t stream : s.streams) cudaStreamDestroy(stream);
}

CudaStreamTiming CudaRtaStreamSession::run(const Batch& batch,
                                           std::uint32_t begin,
                                           std::uint32_t end,
                                           RtaCompactResults& out) {
    CudaStreamTiming timing;
    if (begin >= end) {
        return timing;
    }
    Impl& s = *impl_;
    const std::uint32_t total = end - begin;
    if (total > s.max_sets || end > batch.num_sets) {
        throw std::invalid_argument("CUDA RTA session range exceeds capacity");
    }
    const std::uint32_t pieces = std::min(s.subchunks, total);
    const std::uint32_t piece_size = (total + pieces - 1) / pieces;
    // A sub-chunk is a small batch. Multiple sub-chunks can be in flight:
    // one packing on the CPU while earlier sub-chunks copy or execute.
    // Why two streams (the default config): sub-chunk k goes to stream
    // k % streams, so with 4 sub-chunks streams alternate 0,1,0,1 and the
    // copies of one sub-chunk can overlap the kernel of the previous one.
    // Measured overlap was small: copies overlapped kernels for 0.6% of copy
    // time at f = 0, because the GPU was mostly waiting for packing
    // (REPORT.md, results/profiling/phase10_nsys_overlap.csv).
    std::vector<std::uint32_t> piece_begin, piece_count;

    for (std::uint32_t k = 0; k * piece_size < total; ++k) {
        const std::uint32_t lo = k * piece_size;  // offset within the range
        const std::uint32_t count = std::min(piece_size, total - lo);
        std::uint32_t rows = 0;
        for (std::uint32_t j = 0; j < count; ++j) {
            rows = std::max<std::uint32_t>(
                rows, static_cast<std::uint32_t>(
                          batch.sets[begin + lo + j].tasks.size()));
        }
        rows = std::min(rows, MAX_TASKS);
        nvtxRangePushA("pack_subchunk");
        const std::size_t base = static_cast<std::size_t>(lo) * MAX_TASKS;
        // Reuse the session's pinned host staging buffers, then pack this
        // sub-chunk as task-major so the existing CUDA kernel can find set j.
        // Pack task-major with stride `count`; only `rows` rows are used.
        // Example: 12,500 sets of 16 tasks -> rows = 16, task i of set j sits
        // at base + i*12500 + j, and we copy 16 rows instead of MAX_TASKS,
        // half the bytes. This packing loop is the CPU work the GPU waits on.
        for (std::uint32_t j = 0; j < count; ++j) {
            const TaskSet& set = batch.sets[begin + lo + j];
            const std::uint32_t n = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(set.tasks.size()), MAX_TASKS);
            s.h_n[lo + j] = n;
            for (std::uint32_t i = 0; i < n; ++i) {
                const std::size_t at = base +
                    static_cast<std::size_t>(i) * count + j;
                s.h_C[at] = set.tasks[i].C;
                s.h_T[at] = set.tasks[i].T;
                s.h_D[at] = set.tasks[i].D;
            }
        }
        nvtxRangePop();
        cudaStream_t stream = s.streams[k % s.streams.size()];
        cudaEvent_t* ev = &s.events[4 * static_cast<std::size_t>(k)];
        const std::size_t row_bytes =
            static_cast<std::size_t>(rows) * count * sizeof(std::uint32_t);
        const std::size_t set_bytes = count * sizeof(std::uint32_t);
        CUDA_SESSION_CHECK(cudaEventRecord(ev[0], stream));
        // Async copies are submitted to this sub-chunk's stream. They do not
        // wait for the host packing/copy calls to complete unless synchronized.
        CUDA_SESSION_CHECK(cudaMemcpyAsync(s.d_C + base, s.h_C + base,
                                           row_bytes, cudaMemcpyHostToDevice,
                                           stream));
        CUDA_SESSION_CHECK(cudaMemcpyAsync(s.d_T + base, s.h_T + base,
                                           row_bytes, cudaMemcpyHostToDevice,
                                           stream));
        CUDA_SESSION_CHECK(cudaMemcpyAsync(s.d_D + base, s.h_D + base,
                                           row_bytes, cudaMemcpyHostToDevice,
                                           stream));
        CUDA_SESSION_CHECK(cudaMemcpyAsync(s.d_n + lo, s.h_n + lo, set_bytes,
                                           cudaMemcpyHostToDevice, stream));
        CUDA_SESSION_CHECK(cudaEventRecord(ev[1], stream));
        launch_rta_thread_per_set(
            s.d_C + base, s.d_T + base, s.d_D + base, s.d_n + lo, count,
            s.d_sched + lo, s.d_fail + lo, s.d_iters + lo,
            s.full ? s.d_R + base : nullptr, s.full ? s.d_I + base : nullptr,
            s.block_size, stream);
        CUDA_SESSION_CHECK(cudaEventRecord(ev[2], stream));
        CUDA_SESSION_CHECK(cudaMemcpyAsync(s.h_sched + lo, s.d_sched + lo,
                                           set_bytes, cudaMemcpyDeviceToHost,
                                           stream));
        CUDA_SESSION_CHECK(cudaMemcpyAsync(s.h_fail + lo, s.d_fail + lo,
                                           set_bytes, cudaMemcpyDeviceToHost,
                                           stream));
        CUDA_SESSION_CHECK(cudaMemcpyAsync(s.h_iters + lo, s.d_iters + lo,
                                           set_bytes, cudaMemcpyDeviceToHost,
                                           stream));
        if (s.full) {
            CUDA_SESSION_CHECK(cudaMemcpyAsync(
                s.h_R + base, s.d_R + base, row_bytes,
                cudaMemcpyDeviceToHost, stream));
            CUDA_SESSION_CHECK(cudaMemcpyAsync(
                s.h_I + base, s.d_I + base, row_bytes,
                cudaMemcpyDeviceToHost, stream));
        }
        CUDA_SESSION_CHECK(cudaEventRecord(ev[3], stream));
        piece_begin.push_back(lo);
        piece_count.push_back(count);
    }

    nvtxRangePushA("sync_unpack");
    // Synchronize streams first, then read pinned host results. Copy back
    // happens into pinned memory, avoiding a second pageable-memory step.
    for (cudaStream_t stream : s.streams) {
        CUDA_SESSION_CHECK(cudaStreamSynchronize(stream));
    }

    // The per-stage times below are summed over sub-chunks. When sub-chunks
    // overlap, these sums can exceed the run's wall time, so they measure
    // GPU work per stage, not elapsed time.
    for (std::size_t k = 0; k < piece_begin.size(); ++k) {
        cudaEvent_t* ev = &s.events[4 * k];
        float h2d = 0.0f, kernel = 0.0f, d2h = 0.0f;
        CUDA_SESSION_CHECK(cudaEventElapsedTime(&h2d, ev[0], ev[1]));
        CUDA_SESSION_CHECK(cudaEventElapsedTime(&kernel, ev[1], ev[2]));
        CUDA_SESSION_CHECK(cudaEventElapsedTime(&d2h, ev[2], ev[3]));
        timing.h2d_ms += h2d;
        timing.kernel_ms += kernel;
        timing.d2h_ms += d2h;

        const std::uint32_t lo = piece_begin[k];
        const std::uint32_t count = piece_count[k];
        std::copy(s.h_sched + lo, s.h_sched + lo + count,
                  out.schedulable.begin() + begin + lo);
        std::copy(s.h_fail + lo, s.h_fail + lo + count,
                  out.first_failing.begin() + begin + lo);
        std::copy(s.h_iters + lo, s.h_iters + lo + count,
                  out.total_iterations.begin() + begin + lo);
        if (s.full) {
            const std::size_t base = static_cast<std::size_t>(lo) * MAX_TASKS;
            for (std::uint32_t j = 0; j < count; ++j) {
                const std::uint32_t n = s.h_n[lo + j];
                const std::size_t dst =
                    static_cast<std::size_t>(begin + lo + j) * MAX_TASKS;
                for (std::uint32_t i = 0; i < n; ++i) {
                    const std::size_t at = base +
                        static_cast<std::size_t>(i) * count + j;
                    out.response[dst + i] = s.h_R[at];
                    out.iterations[dst + i] = s.h_I[at];
                }
            }
        }
    }
    nvtxRangePop();
    return timing;
}

}  // namespace gpu_rta
