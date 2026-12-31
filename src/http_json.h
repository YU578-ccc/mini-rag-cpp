#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>

#include <httplib.h>
#include <nlohmann/json.hpp>

namespace http_json {

inline std::string response_detail(const httplib::Response& response) {
    std::string detail = response.body;
    if (detail.size() > 500) {
        detail.resize(500);
        detail += "...";
    }
    return detail;
}

inline nlohmann::json post(httplib::Client& client,
                           const std::string& path,
                           const nlohmann::json& body) {
    const auto response = client.Post(path, body.dump(), "application/json");
    if (!response) {
        throw std::runtime_error("HTTP request failed for " + path + ": " +
                                 httplib::to_string(response.error()));
    }
    if (response->status != 200) {
        throw std::runtime_error("HTTP " + std::to_string(response->status) + " for " + path + ": " +
                                 response_detail(*response));
    }
    try {
        return nlohmann::json::parse(response->body);
    } catch (const std::exception& error) {
        throw std::runtime_error("invalid JSON from " + path + ": " + error.what());
    }
}

}  // namespace http_json
