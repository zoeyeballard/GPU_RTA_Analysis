#pragma once

#include "rta.hpp"

#include <cstdint>
#include <memory>

namespace gpu_rta {

struct OpenClRtaTiming {
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
};

struct OpenClRtaOutput {
    std::vector<RtaSetResult> sets;
    OpenClRtaTiming timing;
};

class OpenClRtaSession {
public:
    OpenClRtaSession(std::uint32_t max_sets, bool full);
    ~OpenClRtaSession();

    OpenClRtaSession(const OpenClRtaSession&) = delete;
    OpenClRtaSession& operator=(const OpenClRtaSession&) = delete;
    OpenClRtaSession(OpenClRtaSession&&) noexcept;
    OpenClRtaSession& operator=(OpenClRtaSession&&) noexcept;

    OpenClRtaOutput run(const Batch& batch);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gpu_rta
