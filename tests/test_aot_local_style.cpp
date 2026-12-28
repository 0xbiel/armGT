#include "aot_local_style.hpp"
#include "test_check.hpp"
#include <fstream>
#include <unistd.h>

int main() {
    using namespace armgt::aot::local_style;
    namespace fs = std::filesystem;
    constexpr Address base = 1ull << 40;
    constexpr Address car = base + 0x3a4ec00;
    constexpr uint64_t mark = 10ull << 47;
    const auto data = fs::temp_directory_path() / ("armgt-style-" + std::to_string(getpid()));
    fs::remove_all(data);
    fs::create_directories(data / "temp0/livery");
    std::ofstream(data / "temp0/livery/temporary_4k.dds") << "picture";
    std::ofstream(data / "temp0/s.json") << "style";
    const auto read = [](const fs::path& path) {
        std::ifstream file(path);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };

    // GT7 stores short paths inside the string and longer ones outside.
    char longPath[] = "/APP_CACHE/livery/temporary_4k.dds", shortPath[] = "/APP_CACHE/s.json", tiny[] = "/APP_DATA/x",
         thumbnail[] = "/APP_DATA/missing.png";
    char nameOfStyle[32] = "edit.json", nameOf4k[32] = "4k.dat", nameOfThumb[32] = "thumb.png", other[32] = "other";
    GuestFile files[5]{};
    const auto fill = [](GuestFile& file, char* name, char* text) {
        file.name = Address(name);
        file.path.length = std::strlen(text);
        file.path.capacity = file.path.length < 16 ? 15 : 63;
        if (file.path.length < 16) std::memcpy(file.path.text, text, file.path.length);
        else std::memcpy(file.path.text, &text, sizeof(text));
    };
    fill(files[0], nameOfStyle, shortPath);
    fill(files[1], nameOf4k, longPath);
    fill(files[2], other, tiny);  // a file that GT7 never reads back
    fill(files[3], nameOfThumb, thumbnail);
    files[4].name = Address(other);  // an unused entry

    Address vtable[3]{0, 0, car}, callback[1]{Address(vtable)}, self[9]{};
    Address body[filesSlot / 8 + 2]{}, request[bodySlot / 8 + 1]{};
    body[filesSlot / 8] = Address(files);
    body[filesSlot / 8 + 1] = Address(files + 5);
    request[bodySlot / 8] = Address(body);
    self[callbackSlot / 8] = Address(callback);
    self[requestSlot / 8] = Address(request);
    ARMGT_CHECK(uploads(Address(self)).size() == 4 && uploads(Address(self))[2].path == tiny);
    ARMGT_CHECK(uploads(Address(self))[1].name == "4k.dat" && uploads(Address(self))[1].path == longPath);

    uint8_t ok = 0;
    Address stack[2]{0x5678, 0};
    ThreadState s{};
    int step = 0;
    uint64_t number = 0, told = 0;
    const auto reset = [&] {
        s = {};
        s.gpr[DI] = Address(self);
        s.gpr[SI] = Address(&ok);
        s.gpr[SP] = Address(stack);
        step = 0;
    };
    const auto call = [&](Address function, uint64_t a, uint64_t b, uint64_t c) {
        if (function == base + construct) {
            ARMGT_CHECK(step++ == 0);
            std::memset(reinterpret_cast<void*>(a), 0x5a, responseSize);
        } else if (function == base + kinds[0].remember) {
            ARMGT_CHECK(!step);  // before GT7 hears about the new look
            told = a;
            ARMGT_CHECK(c - b == 2 * sizeof(GuestPart));
            const auto* parts = reinterpret_cast<const GuestPart*>(b);
            const char* text;
            std::memcpy(&text, parts[1].path.text, sizeof(text));
            ARMGT_CHECK(parts[0].type == 0 && parts[1].type == 4 && parts[1].path.capacity >= 16);
            ARMGT_CHECK(std::string(text, parts[1].path.length) ==
                        "/APP_CACHE/armgt-looks/" + std::to_string(a) + "/4k_4.dat");
        } else if (function == car) {
            ARMGT_CHECK(step++ == 1 && a == Address(callback));
            ARMGT_CHECK(*reinterpret_cast<const uint8_t*>(b) == 1 && !*reinterpret_cast<const int64_t*>(c));
            ARMGT_CHECK(!*reinterpret_cast<const int32_t*>(s.gpr[R8]));
            const auto* response = reinterpret_cast<const uint8_t*>(s.gpr[CX]);
            std::memcpy(&number, response + responseNumber, sizeof(number));
            ARMGT_CHECK(response[responseNumber - 1] == 0x5a && response[responseNumber + 8] == 0x5a);
        } else {
            ARMGT_CHECK(function == base + destroy && a == s.gpr[CX] && step++ == 2);
        }
        return true;
    };
    const auto never = [](Address, uint64_t, uint64_t, uint64_t) { ARMGT_CHECK(false); return false; };

    uint64_t first = 0;
    {
        Store store(data);
        reset();
        ARMGT_CHECK(succeed(s, base, store, call) && step == 3);
        ARMGT_CHECK(s.pc == 0x5678 && s.gpr[SP] == Address(stack + 1));
        first = number;
        ARMGT_CHECK(first == told && first >> 40 == mark >> 40 && (first ^ mark) > firstNumber);
        const auto folder = store.folder(kinds[0]) / std::to_string(first ^ mark);
        ARMGT_CHECK(read(folder / "style_0.json") == "style" && read(folder / "4k_4.dat") == "picture");
        ARMGT_CHECK(std::distance(fs::directory_iterator(folder), {}) == 2);
        reset();
        ARMGT_CHECK(succeed(s, base, store, call) && number > first);

        // GT7 keeps every answer from a server, and any upload that this store doesn't know.
        reset(); ok = 1;
        ARMGT_CHECK(!succeed(s, base, store, never) && s.gpr[SP] == Address(stack));
        ok = 0; vtable[2] = base + 0x123;
        ARMGT_CHECK(!succeed(s, base, store, never));
        vtable[2] = car; body[filesSlot / 8 + 1] = Address(files);
        ARMGT_CHECK(!succeed(s, base, store, never));
        body[filesSlot / 8 + 1] = Address(files + 5); self[callbackSlot / 8] = 0;
        ARMGT_CHECK(!succeed(s, base, store, never));
        self[callbackSlot / 8] = Address(callback);

        // A missing file must not leave half a look behind.
        fs::remove(data / "temp0/s.json");
        ARMGT_CHECK(!succeed(s, base, store, never));
        ARMGT_CHECK(std::distance(fs::directory_iterator(store.folder(kinds[0])), {}) == 2 && store.size() == 2);
    }
    // Another session finds both looks again and ignores everything else.
    fs::create_directories(data / "download0/armgt-looks/style/new-549755813999");
    fs::create_directories(data / "download0/armgt-looks/style/17");
    Store again(data);
    ARMGT_CHECK(again.size() == 2);
    ARMGT_CHECK(again.find(first) && !again.find(first ^ mark));

    // Suits have other names, marks and a folder of their own.
    std::ofstream(data / "temp0/set.json") << "suit";
    const Upload suit[]{{"livery_set.json", "/APP_CACHE/set.json"}};
    const auto worn = again.keep(kinds[2], suit);
    ARMGT_CHECK(worn && worn->full() >> 47 == 12);
    ARMGT_CHECK(read(data / "download0/armgt-looks/suitLiverySet" / std::to_string(worn->number) / "set_0.json") == "suit");
    ARMGT_CHECK(Store(data).size() == 3);
    int calls = 0;
    again.remember(*worn, base, [&](Address function, uint64_t a, uint64_t b, uint64_t c) {
        ARMGT_CHECK(function == base + 0x3b9c930 && a == worn->full() && c - b == sizeof(GuestPart));
        return ++calls;
    });
    ARMGT_CHECK(calls == 1);

    // GT7 couldn't ask about two looks. One is from here.
    constexpr Address handler = base + inspected;
    uint64_t asked[]{first + 5, first};
    Address question[5]{0, 0, Address(asked), Address(asked + 2), Address(asked + 2)};
    const auto ask = [&] {
        s = {};
        s.pc = handler;
        s.gpr[DI] = Address(question);
        s.gpr[SI] = Address(&ok);
        s.gpr[SP] = Address(stack);
        s.gpr[CX] = 0x77;
        step = 0;
        calls = 0;
    };
    const auto answer = [&](Address function, uint64_t a, uint64_t b, uint64_t c) {
        if (function == base + 0x3b9c460) {
            ARMGT_CHECK(a == first && read(data / "temp0/armgt-looks" / std::to_string(first) / "4k_4.dat") == "picture");
            return bool(++calls);
        }
        ARMGT_CHECK(function == handler && a == Address(question) && c == s.gpr[DX]);
        if (step++ == 0) {
            const auto* list = reinterpret_cast<const GuestList*>(s.gpr[CX]);
            const auto* verdict = reinterpret_cast<const Verdict*>(list->begin);
            ARMGT_CHECK(*reinterpret_cast<const uint8_t*>(b) == 1 && !*reinterpret_cast<const int32_t*>(s.gpr[R8]));
            ARMGT_CHECK(list->end - list->begin == 16 && verdict->exists && !verdict->hidden && verdict->number == first);
        } else {
            ARMGT_CHECK(!*reinterpret_cast<const uint8_t*>(b) && s.gpr[CX] == 0x77);
            ARMGT_CHECK(question[3] - question[2] == 8 && *reinterpret_cast<const uint64_t*>(question[2]) == first + 5);
        }
        return true;
    };
    ask();
    ARMGT_CHECK(approve(s, base, again, answer) && step == 2 && calls == 1);  // the cache lost its files
    ARMGT_CHECK(question[2] == Address(asked) && question[3] == Address(asked + 2) && s.pc == 0x5678);
    const auto cache = data / "download0/APP_DATA/style" / std::to_string(first);
    fs::create_directories(cache);
    std::ofstream(cache / "style_0.json") << "style";
    ask();
    ARMGT_CHECK(approve(s, base, again, answer) && step == 2 && !calls);
    question[2] = Address(asked + 1);
    ask();
    ARMGT_CHECK(approve(s, base, again, answer) && step == 1);
    question[2] = Address(asked);
    question[3] = Address(asked + 1);
    ask();
    ARMGT_CHECK(!approve(s, base, again, never) && s.gpr[SP] == Address(stack));
    question[3] = Address(asked + 2);
    ask(); ok = 1;
    ARMGT_CHECK(!approve(s, base, again, never));
    fs::remove_all(data);
}
