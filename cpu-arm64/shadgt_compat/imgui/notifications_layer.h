#pragma once
#include <string_view>

namespace shadNotifications {

enum class position { TopLeft, TopRight, BottomLeft, BottomRight };
enum class stockIcons { shadPS4 };

inline void QueueNotification(std::string_view /*msg*/, float /*duration*/ = 5.0f,
                              position /*pos*/ = position::BottomRight,
                              stockIcons /*icon*/ = stockIcons::shadPS4) {}

}  // namespace shadNotifications
