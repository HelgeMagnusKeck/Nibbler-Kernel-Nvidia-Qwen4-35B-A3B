// log.h - where this library's lines go. The server lends its log (kernel/kernel.cpp): a LogTo lives as long as the
// engine. A program without a server, a test or the runner, has none, and its lines go to stderr. Nothing here writes to
// stdout, which belongs to the program.
#pragma once

#include <format>
#include <functional>
#include <string>
#include <string_view>

namespace fp4 {

enum class LogLevel { info, warning, error };

// While one lives, the lines go to `write`: one whole line per call, without its end, from any thread, one call at a
// time. `write` must not log. When there are several, the newest gets them: a plan may be asked for beside an engine.
class LogTo {
public:
    using Write = std::function<void(LogLevel, std::string_view)>;
    // `details`: also log_detail's lines.
    LogTo(Write write, bool details);
    ~LogTo();
    LogTo(const LogTo&) = delete;
    LogTo& operator=(const LogTo&) = delete;

private:
    friend void log_line(LogLevel level, std::string_view line);
    friend void log_detail(std::string_view text);
    Write write_;
    bool details_;
};

void log_line(LogLevel level, std::string_view line);

// What explains a start in full: every allocation, the form each part runs in. One line or several. For those who
// measure: always without a LogTo, else only when it asks for details.
void log_detail(std::string_view text);

template <class... Args>
void log_info(std::format_string<Args...> text, Args&&... args) {
    log_line(LogLevel::info, std::format(text, std::forward<Args>(args)...));
}
template <class... Args>
void log_warning(std::format_string<Args...> text, Args&&... args) {
    log_line(LogLevel::warning, std::format(text, std::forward<Args>(args)...));
}
template <class... Args>
void log_error(std::format_string<Args...> text, Args&&... args) {
    log_line(LogLevel::error, std::format(text, std::forward<Args>(args)...));
}

}  // namespace fp4
