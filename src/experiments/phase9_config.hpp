#pragma once

#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_rta {

class Phase9Config {
public:
    explicit Phase9Config(const std::string& path) {
        std::ifstream input(path);
        if (!input) {
            throw std::runtime_error("unable to open Phase 9 config: " + path);
        }
        std::string line;
        std::uint32_t line_number = 0;
        while (std::getline(input, line)) {
            ++line_number;
            const std::size_t comment = line.find('#');
            if (comment != std::string::npos) {
                line.erase(comment);
            }
            const std::size_t equals = line.find('=');
            if (equals == std::string::npos) {
                if (line.find_first_not_of(" \t\r") != std::string::npos) {
                    throw std::runtime_error(
                        "invalid Phase 9 config line " +
                        std::to_string(line_number));
                }
                continue;
            }
            const std::string key = trim(line.substr(0, equals));
            const std::string value = trim(line.substr(equals + 1));
            if (key.empty() || value.empty() ||
                !values_.emplace(key, value).second) {
                throw std::runtime_error(
                    "invalid or duplicate Phase 9 config key at line " +
                    std::to_string(line_number));
            }
        }
    }

    std::string string_value(const std::string& key) const {
        auto it = values_.find(key);
        if (it == values_.end()) {
            throw std::runtime_error("missing Phase 9 config key: " + key);
        }
        return it->second;
    }

    std::uint64_t uint_value(const std::string& key) const {
        return std::stoull(string_value(key));
    }

    double double_value(const std::string& key) const {
        return std::stod(string_value(key));
    }

    std::vector<std::string> list_value(const std::string& key) const {
        std::vector<std::string> values;
        std::stringstream stream(string_value(key));
        std::string value;
        while (std::getline(stream, value, ',')) {
            values.push_back(trim(value));
        }
        if (values.empty()) {
            throw std::runtime_error("empty Phase 9 list: " + key);
        }
        return values;
    }

private:
    static std::string trim(std::string value) {
        const std::size_t first = value.find_first_not_of(" \t\r");
        if (first == std::string::npos) {
            return {};
        }
        const std::size_t last = value.find_last_not_of(" \t\r");
        return value.substr(first, last - first + 1);
    }

    std::map<std::string, std::string> values_;
};

}  // namespace gpu_rta
