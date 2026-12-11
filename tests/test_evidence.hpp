#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

namespace gpu_rta_test {

inline void append_evidence(const std::string& invariant,
                            const std::string& test,
                            const std::string& status,
                            std::uint64_t sets_per_cell,
                            std::uint64_t cells,
                            const std::string& tasks,
                            const std::string& utilization,
                            const std::string& models,
                            std::uint32_t trials,
                            const std::string& note) {
    const std::string path = GPU_RTA_EVIDENCE_PATH;
    std::ifstream existing(path);
    const bool write_header = !existing.good();
    const std::string key = invariant + "," + test + ",";
    std::string line;
    while (std::getline(existing, line)) {
        if (line.rfind(key, 0) == 0) {
            return;
        }
    }
    existing.close();

    std::ofstream output(path, std::ios::app);
    if (!output) {
        throw std::runtime_error("unable to open correctness evidence CSV");
    }
    if (write_header) {
        output << "invariant,test,status,sets_per_cell,cells,total_set_checks,"
                  "n_tasks,utilization,models,trials,note\n";
    }
    output << invariant << ',' << test << ',' << status << ','
           << sets_per_cell << ',' << cells << ','
           << sets_per_cell * cells << ','
           << '"' << tasks << '"' << ','
           << '"' << utilization << '"' << ','
           << '"' << models << '"' << ','
           << trials << ','
           << '"' << note << '"' << '\n';
}

}  // namespace gpu_rta_test
