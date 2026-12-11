#define CL_TARGET_OPENCL_VERSION 120

#include "rta_opencl.hpp"

#include "task_types.hpp"

#include <CL/cl.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpu_rta {
namespace {

using Clock = std::chrono::steady_clock;

const char* kernel_source = R"CLC(
#define MAX_TASKS 32u
#define INVALID_TASK 255u

__kernel void rta_thread_per_set(
    __global const uint* C, __global const uint* T,
    __global const uint* D, __global const uint* n,
    const uint num_sets, __global uint* schedulable,
    __global uint* first_failing, __global uint* total_iterations,
    __global uint* full_R, __global uint* full_iterations,
    __global uint* overflow, const uint full) {
    // OpenCL get_global_id(0) is the same idea as CUDA threadIdx/blockIdx:
    // each work-item calculates one complete task set.
    const uint set = (uint)get_global_id(0);
    if (set >= num_sets) return;

    uint set_schedulable = 1u;
    uint failing = INVALID_TASK;
    uint iterations_total = 0u;
    uint set_overflow = 0u;
    const uint count = min(n[set], MAX_TASKS);

    for (uint i = 0u; i < count; ++i) {
        const size_t at = (size_t)i * num_sets + set;
        const uint Ci = C[at];
        const uint Di = D[at];
        uint response = Ci;
        uint iterations = 0u;
        uint task_failed = 0u;

        for (;;) {
            ulong next = Ci;
            for (uint j = 0u; j < i; ++j) {
                const size_t lower = (size_t)j * num_sets + set;
                const uint period = T[lower];
                if (period == 0u) {
                    set_overflow = 1u;
                    break;
                }
                const ulong ceil_interference =
                    ((ulong)response + (ulong)period - 1ul) / period;
                const ulong execution = C[lower];
                if (execution != 0ul &&
                    ceil_interference > 0xfffffffful / execution) {
                    set_overflow = 1u;
                    break;
                }
                const ulong contribution = ceil_interference * execution;
                if (contribution > 0xfffffffful ||
                    next > 0xfffffffful - contribution) {
                    set_overflow = 1u;
                    break;
                }
                next += contribution;
            }
            ++iterations;
            if (set_overflow) break;

            if (next > Di) {
                response = (uint)next;
                task_failed = 1u;
                break;
            }
            if ((uint)next == response) break;
            response = (uint)next;
        }

        iterations_total += iterations;
        if (full != 0u) {
            full_R[at] = response;
            full_iterations[at] = iterations;
        }
        if (task_failed != 0u && set_schedulable != 0u) {
            set_schedulable = 0u;
            failing = i;
        }
        if (set_overflow) break;
    }

    schedulable[set] = set_schedulable;
    first_failing[set] = failing;
    total_iterations[set] = iterations_total;
    overflow[set] = set_overflow;
}
)CLC";

void check_cl(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) +
                                 " failed with OpenCL status " +
                                 std::to_string(status));
    }
}

class Event {
public:
    Event() = default;
    ~Event() {
        if (value_ != nullptr) {
            clReleaseEvent(value_);
        }
    }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cl_event* put() { return &value_; }
    cl_event get() const { return value_; }

private:
    cl_event value_ = nullptr;
};

double event_duration_ms(cl_event event) {
    cl_ulong start = 0;
    cl_ulong end = 0;
    check_cl(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START,
                                     sizeof(start), &start, nullptr),
             "clGetEventProfilingInfo(start)");
    check_cl(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END,
                                     sizeof(end), &end, nullptr),
             "clGetEventProfilingInfo(end)");
    return static_cast<double>(end - start) / 1.0e6;
}

std::string program_build_log(cl_program program, cl_device_id device) {
    std::size_t length = 0;
    check_cl(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0,
                                   nullptr, &length),
             "clGetProgramBuildInfo(size)");
    std::string log(length, '\0');
    if (length != 0) {
        check_cl(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                       length, log.data(), nullptr),
                 "clGetProgramBuildInfo(log)");
    }
    return log;
}

}  // namespace

struct OpenClRtaSession::Impl {
    std::uint32_t max_sets;
    bool full;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem c = nullptr;
    cl_mem t = nullptr;
    cl_mem d = nullptr;
    cl_mem n = nullptr;
    cl_mem schedulable = nullptr;
    cl_mem first_failing = nullptr;
    cl_mem total_iterations = nullptr;
    cl_mem full_r = nullptr;
    cl_mem full_iterations = nullptr;
    cl_mem overflow = nullptr;

    Impl(std::uint32_t max_sets_in, bool full_in)
        : max_sets(max_sets_in), full(full_in) {
        if (max_sets == 0) {
            throw std::invalid_argument("OpenCL max_sets must be positive");
        }
        const std::size_t max_size =
            std::numeric_limits<std::size_t>::max();
        if (max_sets > max_size / MAX_TASKS ||
            static_cast<std::size_t>(MAX_TASKS) * max_sets >
                max_size / sizeof(std::uint32_t)) {
            throw std::overflow_error("OpenCL RTA allocation size overflow");
        }
        const std::size_t elements =
            static_cast<std::size_t>(MAX_TASKS) * max_sets;

        try {
            cl_uint platform_count = 0;
            check_cl(clGetPlatformIDs(0, nullptr, &platform_count),
                     "clGetPlatformIDs(count)");
            if (platform_count == 0) {
                throw std::runtime_error("No OpenCL platform is available");
            }
            std::vector<cl_platform_id> platforms(platform_count);
            check_cl(clGetPlatformIDs(platform_count, platforms.data(), nullptr),
                     "clGetPlatformIDs");
            for (cl_platform_id platform : platforms) {
                cl_uint device_count = 0;
                const cl_int status = clGetDeviceIDs(
                    platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count);
                if (status == CL_DEVICE_NOT_FOUND ||
                    (status == CL_SUCCESS && device_count == 0)) {
                    continue;
                }
                check_cl(status, "clGetDeviceIDs(count)");
                if (device_count != 0) {
                    std::vector<cl_device_id> devices(device_count);
                    check_cl(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU,
                                            device_count, devices.data(),
                                            nullptr),
                             "clGetDeviceIDs");
                    device = devices.front();
                    break;
                }
            }
            if (device == nullptr) {
                throw std::runtime_error("No OpenCL GPU device is available");
            }

            cl_int status = CL_SUCCESS;
            context = clCreateContext(nullptr, 1, &device, nullptr, nullptr,
                                      &status);
            check_cl(status, "clCreateContext");
            queue = clCreateCommandQueue(context, device,
                                         CL_QUEUE_PROFILING_ENABLE, &status);
            check_cl(status, "clCreateCommandQueue");
            const char* source = kernel_source;
            const std::size_t source_length =
                std::char_traits<char>::length(source);
            program = clCreateProgramWithSource(context, 1, &source,
                                                &source_length, &status);
            check_cl(status, "clCreateProgramWithSource");
            status = clBuildProgram(program, 1, &device, "-cl-std=CL1.2",
                                    nullptr, nullptr);
            if (status != CL_SUCCESS) {
                throw std::runtime_error(
                    "OpenCL RTA kernel build failed: " +
                    program_build_log(program, device));
            }
            kernel = clCreateKernel(program, "rta_thread_per_set", &status);
            check_cl(status, "clCreateKernel");

            c = create_buffer(CL_MEM_READ_ONLY, elements);
            t = create_buffer(CL_MEM_READ_ONLY, elements);
            d = create_buffer(CL_MEM_READ_ONLY, elements);
            n = create_buffer(CL_MEM_READ_ONLY, max_sets);
            schedulable = create_buffer(CL_MEM_WRITE_ONLY, max_sets);
            first_failing = create_buffer(CL_MEM_WRITE_ONLY, max_sets);
            total_iterations = create_buffer(CL_MEM_WRITE_ONLY, max_sets);
            full_r = create_buffer(CL_MEM_WRITE_ONLY, elements);
            full_iterations = create_buffer(CL_MEM_WRITE_ONLY, elements);
            overflow = create_buffer(CL_MEM_WRITE_ONLY, max_sets);
        } catch (...) {
            release();
            throw;
        }
    }

    ~Impl() { release(); }

    cl_mem create_buffer(cl_mem_flags flags, std::size_t count) {
        cl_int status = CL_SUCCESS;
        cl_mem buffer = clCreateBuffer(context, flags,
                                       count * sizeof(std::uint32_t), nullptr,
                                       &status);
        check_cl(status, "clCreateBuffer");
        return buffer;
    }

    void release() noexcept {
        if (overflow != nullptr) clReleaseMemObject(overflow);
        if (full_iterations != nullptr) clReleaseMemObject(full_iterations);
        if (full_r != nullptr) clReleaseMemObject(full_r);
        if (total_iterations != nullptr) clReleaseMemObject(total_iterations);
        if (first_failing != nullptr) clReleaseMemObject(first_failing);
        if (schedulable != nullptr) clReleaseMemObject(schedulable);
        if (n != nullptr) clReleaseMemObject(n);
        if (d != nullptr) clReleaseMemObject(d);
        if (t != nullptr) clReleaseMemObject(t);
        if (c != nullptr) clReleaseMemObject(c);
        if (kernel != nullptr) clReleaseKernel(kernel);
        if (program != nullptr) clReleaseProgram(program);
        if (queue != nullptr) clReleaseCommandQueue(queue);
        if (context != nullptr) clReleaseContext(context);
        overflow = full_iterations = full_r = total_iterations =
            first_failing = schedulable = n = d = t = c = nullptr;
        kernel = nullptr;
        program = nullptr;
        queue = nullptr;
        context = nullptr;
    }

    OpenClRtaOutput run(const Batch& batch) {
        if (batch.num_sets > max_sets) {
            throw std::invalid_argument(
                "OpenCL RTA batch exceeds session capacity");
        }
        if (batch.sets.size() != batch.num_sets ||
            batch.n.size() != batch.num_sets) {
            throw std::invalid_argument("OpenCL RTA batch dimensions disagree");
        }
        for (std::uint32_t set = 0; set < batch.num_sets; ++set) {
            if (batch.n[set] != batch.sets[set].tasks.size() ||
                batch.n[set] > MAX_TASKS) {
                throw std::invalid_argument(
                    "OpenCL RTA task counts disagree with task sets");
            }
            for (const Task& task : batch.sets[set].tasks) {
                if (task.T == 0) {
                    throw std::invalid_argument(
                        "OpenCL RTA task periods must be positive");
                }
            }
        }

        OpenClRtaOutput output;
        output.sets.resize(batch.num_sets);
        if (batch.num_sets == 0) {
            return output;
        }
        const TaskMajorSoA layout = to_task_major(batch);
        const std::size_t elements =
            static_cast<std::size_t>(MAX_TASKS) * batch.num_sets;
        std::vector<std::uint32_t> host_schedulable(batch.num_sets);
        std::vector<std::uint32_t> host_first_failing(batch.num_sets);
        std::vector<std::uint32_t> host_total_iterations(batch.num_sets);
        std::vector<std::uint32_t> host_overflow(batch.num_sets);
        std::vector<std::uint32_t> host_full_r(full ? elements : 0);
        std::vector<std::uint32_t> host_full_iterations(full ? elements : 0);

        cl_uint argument = 0;
        check_cl(clSetKernelArg(kernel, argument++, sizeof(c), &c),
                 "clSetKernelArg(C)");
        check_cl(clSetKernelArg(kernel, argument++, sizeof(t), &t),
                 "clSetKernelArg(T)");
        check_cl(clSetKernelArg(kernel, argument++, sizeof(d), &d),
                 "clSetKernelArg(D)");
        check_cl(clSetKernelArg(kernel, argument++, sizeof(n), &n),
                 "clSetKernelArg(n)");
        check_cl(clSetKernelArg(kernel, argument++, sizeof(batch.num_sets),
                                &batch.num_sets),
                 "clSetKernelArg(num_sets)");
        check_cl(clSetKernelArg(kernel, argument++, sizeof(schedulable),
                                &schedulable),
                 "clSetKernelArg(schedulable)");
        check_cl(clSetKernelArg(kernel, argument++, sizeof(first_failing),
                                &first_failing),
                 "clSetKernelArg(first_failing)");
        check_cl(clSetKernelArg(kernel, argument++, sizeof(total_iterations),
                                &total_iterations),
                 "clSetKernelArg(total_iterations)");
        check_cl(clSetKernelArg(kernel, argument++, sizeof(full_r), &full_r),
                 "clSetKernelArg(full_R)");
        check_cl(clSetKernelArg(kernel, argument++, sizeof(full_iterations),
                                &full_iterations),
                 "clSetKernelArg(full_iterations)");
        check_cl(clSetKernelArg(kernel, argument++, sizeof(overflow),
                                &overflow),
                 "clSetKernelArg(overflow)");
        const cl_uint full_arg = full ? 1u : 0u;
        check_cl(clSetKernelArg(kernel, argument, sizeof(full_arg), &full_arg),
                 "clSetKernelArg(full)");

        const auto h2d_start = Clock::now();
        check_cl(clEnqueueWriteBuffer(queue, c, CL_TRUE, 0,
                                      elements * sizeof(std::uint32_t),
                                      layout.C.data(), 0, nullptr, nullptr),
                 "clEnqueueWriteBuffer(C)");
        check_cl(clEnqueueWriteBuffer(queue, t, CL_TRUE, 0,
                                      elements * sizeof(std::uint32_t),
                                      layout.T.data(), 0, nullptr, nullptr),
                 "clEnqueueWriteBuffer(T)");
        check_cl(clEnqueueWriteBuffer(queue, d, CL_TRUE, 0,
                                      elements * sizeof(std::uint32_t),
                                      layout.D.data(), 0, nullptr, nullptr),
                 "clEnqueueWriteBuffer(D)");
        check_cl(clEnqueueWriteBuffer(queue, n, CL_TRUE, 0,
                                      batch.num_sets * sizeof(std::uint32_t),
                                      layout.n.data(), 0, nullptr, nullptr),
                 "clEnqueueWriteBuffer(n)");
        output.timing.h2d_ms =
            std::chrono::duration<double, std::milli>(
                Clock::now() - h2d_start).count();

        const std::size_t global_size = batch.num_sets;
        Event kernel_event;
        check_cl(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global_size,
                                        nullptr, 0, nullptr,
                                        kernel_event.put()),
                 "clEnqueueNDRangeKernel");
        cl_event kernel_handle = kernel_event.get();
        check_cl(clWaitForEvents(1, &kernel_handle),
                 "clWaitForEvents(kernel)");
        output.timing.kernel_ms = event_duration_ms(kernel_event.get());

        const auto d2h_start = Clock::now();
        check_cl(clEnqueueReadBuffer(queue, schedulable, CL_TRUE, 0,
                                     batch.num_sets * sizeof(std::uint32_t),
                                     host_schedulable.data(), 0, nullptr,
                                     nullptr),
                 "clEnqueueReadBuffer(schedulable)");
        check_cl(clEnqueueReadBuffer(queue, first_failing, CL_TRUE, 0,
                                     batch.num_sets * sizeof(std::uint32_t),
                                     host_first_failing.data(), 0, nullptr,
                                     nullptr),
                 "clEnqueueReadBuffer(first_failing)");
        check_cl(clEnqueueReadBuffer(queue, total_iterations, CL_TRUE, 0,
                                     batch.num_sets * sizeof(std::uint32_t),
                                     host_total_iterations.data(), 0, nullptr,
                                     nullptr),
                 "clEnqueueReadBuffer(total_iterations)");
        check_cl(clEnqueueReadBuffer(queue, overflow, CL_TRUE, 0,
                                     batch.num_sets * sizeof(std::uint32_t),
                                     host_overflow.data(), 0, nullptr, nullptr),
                 "clEnqueueReadBuffer(overflow)");
        if (full) {
            check_cl(clEnqueueReadBuffer(queue, full_r, CL_TRUE, 0,
                                         elements * sizeof(std::uint32_t),
                                         host_full_r.data(), 0, nullptr,
                                         nullptr),
                     "clEnqueueReadBuffer(full_R)");
            check_cl(clEnqueueReadBuffer(queue, full_iterations, CL_TRUE, 0,
                                         elements * sizeof(std::uint32_t),
                                         host_full_iterations.data(), 0,
                                         nullptr, nullptr),
                     "clEnqueueReadBuffer(full_iterations)");
        }
        output.timing.d2h_ms =
            std::chrono::duration<double, std::milli>(
                Clock::now() - d2h_start).count();

        for (std::uint32_t set = 0; set < batch.num_sets; ++set) {
            if (host_overflow[set] != 0) {
                throw std::overflow_error(
                    "OpenCL RTA intermediate sum exceeds uint32_t");
            }
            RtaSetResult& result = output.sets[set];
            result.schedulable = host_schedulable[set] != 0;
            result.first_failing_task = host_first_failing[set];
            result.total_iterations = host_total_iterations[set];
            result.tasks.resize(batch.n[set]);
            if (full) {
                for (std::uint32_t task = 0; task < batch.n[set]; ++task) {
                    const std::size_t at =
                        static_cast<std::size_t>(task) * batch.num_sets + set;
                    result.tasks[task].response_time = host_full_r[at];
                    result.tasks[task].iterations =
                        host_full_iterations[at];
                }
            }
        }
        return output;
    }
};

OpenClRtaSession::OpenClRtaSession(std::uint32_t max_sets, bool full)
    : impl_(std::make_unique<Impl>(max_sets, full)) {}

OpenClRtaSession::~OpenClRtaSession() = default;
OpenClRtaSession::OpenClRtaSession(OpenClRtaSession&&) noexcept = default;
OpenClRtaSession& OpenClRtaSession::operator=(OpenClRtaSession&&) noexcept =
    default;

OpenClRtaOutput OpenClRtaSession::run(const Batch& batch) {
    if (!impl_) {
        throw std::logic_error("OpenCL RTA session has been moved from");
    }
    return impl_->run(batch);
}

}  // namespace gpu_rta
