#include "aot_server.hpp"
#include <cassert>
#include <cstdlib>
// Only the parts that need no game are tested here.
namespace armgt::aot { bool run_guest_callback(Address, uint64_t, uint64_t, uint64_t, uint64_t&) { return false; } }
using namespace armgt::aot::server;
int main() {
    const std::string original =
        R"({"GTParameter::OnlineParameter":{"RoomType":"LanRoom","Track":{"CourseLabel":""}},)"
        R"("GTParameter::RaceParameter":{"GridList":[-1,-1],"RaceLimitLaps":3,"EnableDamage":true,"Start":{"GapV":20.0},"Last": 1.5},)"
        R"("GTParameter::TrackParameter":{"CourseLabel":"oval_01","Hour":17}})";
    auto json = original;
    assert(replace(json, "Track", "CourseLabel", "\"spa\"") && replace(json, "Race", "RaceLimitLaps", "12") &&
           replace(json, "Race", "EnableDamage", "false") && replace(json, "Race", "Last", "2.0") && replace(json, "Track", "Hour", "9"));
    assert(json == R"({"GTParameter::OnlineParameter":{"RoomType":"LanRoom","Track":{"CourseLabel":""}},)"
                   R"("GTParameter::RaceParameter":{"GridList":[-1,-1],"RaceLimitLaps":12,"EnableDamage":false,"Start":{"GapV":20.0},"Last": 2.0},)"
                   R"("GTParameter::TrackParameter":{"CourseLabel":"spa","Hour":9}})");
    // Missing names, other sections' names and whole lists or objects stay as they are.
    json = original;
    assert(!replace(json, "Weather", "Hour", "1") && !replace(json, "Race", "Hour", "1") && !replace(json, "Race", "GridList", "1") &&
           !replace(json, "Race", "Start", "1") && !replace(json, "Track", "Laps", "1") && json == original);
    std::string cut = R"({"GTParameter::TrackParameter":{"CourseLabel":"ova)";
    assert(!replace(cut, "Track", "CourseLabel", "\"spa\""));

    char folder[] = "/tmp/armgt-server-XXXXXX";
    assert(mkdtemp(folder));
    Control control(folder, 0);
    assert(control.get("race").empty() && !control.opened());
    control.seen("open"); assert(control.opened() && control.get("room") == "open");
    control.seen("practice"); assert(control.get("room") == "practice");
    control.seen("open"); assert(control.get("room") == "practice");  // Never back.
    unlink((std::string(folder) + "/room").c_str());
    assert(rmdir(folder) == 0);  // No partial files.
}
