// log.cpp - the library's lines to the server's log, or to stderr (log.h).
#include "engine/log.h"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <vector>

namespace fp4 {
namespace {

// Held while a line is written, so a LogTo cannot end under one of its own lines.
std::mutex g_mutex;
std::vector<const LogTo*> g_to;   // the living ones, the newest last

void to_stderr(std::string_view line) {
    const std::string text = std::string(line) + '\n';   // one write: lines of several threads do not mix
    std::fwrite(text.data(), 1, text.size(), stderr);
}

}  // namespace

LogTo::LogTo(Write write, bool details) : write_(std::move(write)), details_(details) {
    std::lock_guard lock(g_mutex);
    g_to.push_back(this);
}

LogTo::~LogTo() {
    std::lock_guard lock(g_mutex);
    std::erase(g_to, this);
}

void log_line(LogLevel level, std::string_view line) {
    std::lock_guard lock(g_mutex);
    if (g_to.empty()) to_stderr(line);
    else g_to.back()->write_(level, line);
}

void log_detail(std::string_view text) {
    std::lock_guard lock(g_mutex);
    const LogTo* to = g_to.empty() ? nullptr : g_to.back();
    if (to && !to->details_) return;
    while (!text.empty()) {
        const size_t end = std::min(text.find('\n'), text.size());
        const std::string_view line = text.substr(0, end);
        text.remove_prefix(std::min(end + 1, text.size()));
        if (to) to->write_(LogLevel::info, line);
        else to_stderr(line);
    }
}

}  // namespace fp4
