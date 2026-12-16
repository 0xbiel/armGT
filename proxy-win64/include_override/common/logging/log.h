#pragma once
#include <cstdio>
#include <cstdlib>
#include <fmt/format.h>

namespace Common::Log {
enum class Class { Debug, Common, Core, Loader, Lib_GnmDriver, Lib_VideoOut, Kernel_Vmm, Render_Vulkan };
enum class Level { Trace, Debug, Info, Warning, Error, Critical };

inline void VLog(Class, Level lvl, const char* file, unsigned int line, const char* func,
                 fmt::string_view fmt_str, fmt::format_args args) {
    if (lvl == Level::Trace || lvl == Level::Debug) return;
    if (lvl == Level::Info) {
        const char* v = std::getenv("ARMGT_PROXY_VERBOSE");
        if (!v || v[0] != '1') return;
    }
    auto msg = fmt::vformat(fmt_str, args);
    std::fprintf(stderr, "[armgt-proxy][%s:%u %s] %s\n", file, line, func, msg.c_str());
    std::fflush(stderr);
}
} // namespace Common::Log

#define LOG_TRACE(log_class, ...) ((void)0)
#define LOG_DEBUG(log_class, ...) ((void)0)
#define LOG_INFO(log_class, ...)                                                                   \
    do {                                                                                           \
        if (const char* _armgt_v = std::getenv("ARMGT_PROXY_VERBOSE"); _armgt_v && _armgt_v[0] == '1') { \
            auto _s = fmt::format(__VA_ARGS__);                                                    \
            std::fprintf(stderr, "[armgt-proxy][I][" #log_class "] %s\n", _s.c_str());             \
            std::fflush(stderr);                                                                   \
        }                                                                                          \
    } while (0)
#define LOG_WARNING(log_class, ...)                                                                \
    do {                                                                                           \
        auto _s = fmt::format(__VA_ARGS__);                                                        \
        std::fprintf(stderr, "[armgt-proxy][W][" #log_class "] %s\n", _s.c_str());                 \
        std::fflush(stderr);                                                                       \
    } while (0)
#define LOG_ERROR(log_class, ...)                                                                  \
    do {                                                                                           \
        auto _s = fmt::format(__VA_ARGS__);                                                        \
        std::fprintf(stderr, "[armgt-proxy][E][" #log_class "] %s\n", _s.c_str());                 \
        std::fflush(stderr);                                                                       \
    } while (0)
#define LOG_CRITICAL(log_class, ...)                                                               \
    do {                                                                                           \
        auto _s = fmt::format(__VA_ARGS__);                                                        \
        std::fprintf(stderr, "[armgt-proxy][C][" #log_class "] %s\n", _s.c_str());                 \
        std::fflush(stderr);                                                                       \
    } while (0)
