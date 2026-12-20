#pragma once
#include <cstdlib>
#include <cstring>

namespace armgt::aot {
enum class LocalPads { Solo, Independent, Mirror };
inline LocalPads local_pads() {
    static const auto mode = [] {
        const auto* v = std::getenv("ARMGT_LOCAL_PADS");
        if (v && std::strcmp(v, "independent") == 0) return LocalPads::Independent;
        if (v && std::strcmp(v, "mirror") == 0) return LocalPads::Mirror;
        return LocalPads::Solo;
    }();
    return mode;
}
inline bool two_players() { return local_pads() != LocalPads::Solo; }
// A local display name only. The numeric user, save mounts and PSN state never change.
inline const char* local_user_name(bool second) {
    const char* fallback = second ? "Player 2" : "armGT";
    const char* value = std::getenv(second ? "ARMGT_USER_NAME_2" : "ARMGT_USER_NAME");
    if (!value || !*value || *value == ' ') return fallback;
    size_t i = 0;
    for (; value[i]; ++i) {
        if (i >= 16 || value[i] < ' ' || value[i] > '~') return fallback;
    }
    return value[i - 1] == ' ' ? fallback : value;
}

} // namespace armgt::aot
