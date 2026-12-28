// Standalone service test. No renderer or game files needed.
#include "aot_ime.hpp"
#include "test_check.hpp"
#include <tuple>
#include <vector>
using namespace armgt::aot;

static std::vector<uint32_t> events;
static std::u16string expected=u"Test";
static int32_t delta=0;
static uint32_t prefix=0;
namespace armgt::aot {
bool run_guest_callback(Address fn, uint64_t context, uint64_t arg, uint64_t, uint64_t&) {
    ARMGT_CHECK(fn == 17 && context == 19);
    auto* e = reinterpret_cast<const ime::Event*>(arg);
    events.push_back(e->id);
    if (e->id == 1) {
        ARMGT_CHECK(e->caret == expected.size() && e->count == 1);
        ARMGT_CHECK(e->areas[0].length == delta && e->areas[0].index == prefix);
        ARMGT_CHECK(std::u16string(e->text) == expected);
    }
    return true;
}
bool register_nid_service(const char*, Service) { return true; }
}

int main() {
    char file[] = "/tmp/armgt-ime.XXXXXX";
    int fd = mkstemp(file);
    ARMGT_CHECK(fd >= 0 && !ftruncate(fd,4096));
    close(fd);
    setenv("ARMGT_TEXT_INPUT",file,1);
    auto* ch = armgt::text_input();
    unlink(file);
    ARMGT_CHECK(room_name::allowed("armGT 17") && room_name::allowed("RACE"));
    ARMGT_CHECK(room_name::allowed("Sunday Cup #2") && room_name::allowed("Tom's Room!") && room_name::allowed("123456789012345"));
    ARMGT_CHECK(!room_name::allowed("1234567890123456") && !room_name::allowed(" Race") && !room_name::allowed("Race "));
    ARMGT_CHECK(!room_name::allowed("a%s") && !room_name::allowed("a\"b") && !room_name::allowed("<b>") && !room_name::allowed("Caf\xc3\xa9"));
    ARMGT_CHECK(!room_name::allowed("") && !room_name::allowed("Race\n"));
    char regions[52]{};
    ThreadState drivers{};
    drivers.gpr[15]=Address(regions);
    drivers.gpr[14]=Address(regions+48);
    setenv("ARMGT_USER_COUNTRY","ES",1);
    setenv("ARMGT_USER_COUNTRY_2","JP",1);
    setenv("ARMGT_LOCAL_PADS","independent",1);
    race_options::setLocalRegions(drivers);
    ARMGT_CHECK(!std::strcmp(regions,"ES") && !std::strcmp(regions+48,"JP"));
    setenv("ARMGT_USER_COUNTRY","USA",1);
    drivers.gpr[14]--;
    race_options::setLocalRegions(drivers);
    ARMGT_CHECK(!std::strcmp(regions,"ES") && !std::strcmp(regions+48,"JP"));
    ARMGT_CHECK(ch);
    ch->available = 1;
    char16_t field[6] = u"Room";
    field[5] = 123;
    ime::Param p{};
    p.buffer = field;
    p.handler = 17;
    p.context = 19;
    p.limit = 4;
    ThreadState cpu{};
    ServiceCall c{cpu,"ime"};
    auto openText = [&] {
        cpu.gpr[DI] = Address(&p);
        ARMGT_CHECK(ime::open(c) && cpu.gpr[AX] == 0);
        ARMGT_CHECK(ch->request != 0 && ch->buttons == UINT32_MAX);
        ARMGT_CHECK(ime::consume(0x4000) && ch->buttons == 0x4000);
        cpu.gpr[DI] = 9;
        ARMGT_CHECK(ime::update(c) && events.empty());
        cpu.gpr[DI] = 17;
        ARMGT_CHECK(ime::update(c) && events == std::vector<uint32_t>{0});
        // The text already in the field comes next, before anything is typed.
        const auto typed = expected;
        const auto change = std::pair{delta, prefix};
        expected = std::u16string(p.buffer);
        delta = 0, prefix = 0;
        ARMGT_CHECK(ime::update(c) && events == std::vector<uint32_t>({0,1}));
        expected = typed;
        std::tie(delta, prefix) = change;
        ARMGT_CHECK(ime::update(c) && events.size() == 2);
    };
    openText();
    ARMGT_CHECK(ch->initial[0]==u'R' && ch->initial[3]==u'm' && !ch->initial[4]);
    ch->accepted = 0;
    ch->reply = ch->request.load();
    ARMGT_CHECK(ime::update(c) && events.back() == 4);
    ARMGT_CHECK(ime::close(c) && std::u16string(field) == u"Room");
    ARMGT_CHECK(ime::consume(0x2000) && ime::consume(0) && !ime::consume(0));
    events.clear();
    openText();
    ch->accepted = 1;
    std::copy_n(u"Testing", 7, ch->result);
    ch->reply = ch->request.load();
    ARMGT_CHECK(ime::update(c) && ime::update(c) && ime::update(c));
    ARMGT_CHECK(events == std::vector<uint32_t>({0,1,1,5}));
    ARMGT_CHECK(ime::close(c) && !ch->request && field[5] == 123);
    events.clear();
    openText();
    auto old=ch->request.load();
    cpu.gpr[DI]=Address(u"Race");
    cpu.gpr[SI]=5;
    ARMGT_CHECK(ime::setText(c) && cpu.gpr[AX]!=0 && ch->request==old);
    cpu.gpr[SI]=4;
    ARMGT_CHECK(ime::setText(c) && !cpu.gpr[AX] && ch->request!=old && ch->initial[0]==u'R');
    cpu.gpr[DI]=17;
    ch->reply=old;
    ARMGT_CHECK(ime::update(c) && events.size()==2);
    expected=u"Ra";
    delta=-2;
    prefix=2;
    std::copy_n(u"Ra",3,ch->result);
    ch->reply=ch->request.load();
    ARMGT_CHECK(ime::update(c) && ime::update(c));
    ARMGT_CHECK(events == std::vector<uint32_t>({0,1,1,5}));
    ARMGT_CHECK(ime::close(c) && !ch->initial[0] && field[5]==123);
    // A number field takes digits only.
    events.clear();
    p.type = ime::number;
    openText();
    expected=u"27";
    delta=0;
    prefix=0;
    std::copy_n(u"2a7",4,ch->result);
    ch->reply=ch->request.load();
    ARMGT_CHECK(ime::update(c) && ime::update(c) && std::u16string(field)==u"27");
    ARMGT_CHECK(ime::close(c));
    p.type = ime::number + 1;
    cpu.gpr[DI] = Address(&p);
    ARMGT_CHECK(ime::open(c) && cpu.gpr[AX] != 0 && !ch->request);
    p.type = 0;
    p.options = 4;
    cpu.gpr[DI] = Address(&p);
    ARMGT_CHECK(ime::open(c) && cpu.gpr[AX] != 0 && !ch->request);
}
