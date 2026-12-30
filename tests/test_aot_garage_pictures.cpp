#include "aot_garage_pictures.hpp"
#include "test_check.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace armgt::aot {
bool register_services(const NamedService*, const NamedService*) { return true; }
bool register_nid_service(const char*, Service) { return true; }
}

using namespace armgt::aot;
using namespace armgt::aot::garage_pictures;
namespace fs = std::filesystem;

static void savePhoto(const fs::path& path, uint8_t red, bool withCar) {
    std::vector<uint8_t> pixels(1920 * 1080 * 4);
    if (withCar) for (int y = 300; y < 900; ++y) for (int x = 300; x < 1500; ++x) {
        auto* p = &pixels[(y * 1920 + x) * 4];
        p[0] = red, p[1] = 80, p[2] = 20, p[3] = 255;
    }
    std::ofstream out(path, std::ios::binary);
    stbi_write_png_to_func([](void* to, void* data, int size) {
        static_cast<std::ofstream*>(to)->write(static_cast<const char*>(data), size);
    }, &out, 1920, 1080, 4, pixels.data(), 1920 * 4);
}

int main() {
    const auto data = fs::temp_directory_path() / ("armgt-garage-" + std::to_string(getpid()));
    const auto folder = data / "download0/APP_DATA/armgt-garage";
    fs::remove_all(data);
    fs::create_directories(data);
    const auto photo = data / "photo.png";
    const auto files = [&] {
        size_t n = 0;
        for (const auto& entry : fs::directory_iterator(folder)) n += entry.path().extension() == ".png";
        return n;
    };
    std::string first;
    {
        Album album(data);
        ARMGT_CHECK(album.empty() && !album.find(908, 0x61a));
        ARMGT_CHECK(!album.keep(908, photo));  // no file
        savePhoto(photo, 0, false);
        ARMGT_CHECK(!album.keep(908, photo) && album.empty());  // no car in it
        savePhoto(photo, 200, true);
        ARMGT_CHECK(!album.keep(noCar, photo));
        ARMGT_CHECK(album.keep(908, photo) && !album.empty());
        first = *album.find(908, 0x61a);
        ARMGT_CHECK(first.starts_with("/APP_DATA/armgt-garage/908-") && first.ends_with(".png"));
        ARMGT_CHECK(!album.find(907, 0x61a));
        ARMGT_CHECK(!album.find(908, 0x700));  // another model with the number of a sold car
        // The picture is a third of the photo and keeps the color up to its edge.
        std::ifstream file(folder / first.substr(first.rfind('/') + 1), std::ios::binary);
        const std::vector<char> png(std::istreambuf_iterator<char>(file), {});
        int w = 0, h = 0, n = 0;
        auto* pixels = stbi_load_from_memory(reinterpret_cast<const uint8_t*>(png.data()), int(png.size()), &w, &h, &n, 4);
        ARMGT_CHECK(pixels && w == 640 && h == 360);
        const auto* edge = pixels + (100 * 640 + 100) * 4;
        ARMGT_CHECK(edge[0] == 200 && edge[1] == 80 && edge[3] == 255 && pixels[3] == 0);
        stbi_image_free(pixels);
    }
    {
        Album album(data);  // the next start
        ARMGT_CHECK(!album.empty() && album.find(908, 0x61a) == first && !album.find(908, 0x700));
        savePhoto(photo, 90, true);
        ARMGT_CHECK(album.keep(908, photo) && files() == 1);  // a new name, and the old file is gone
        ARMGT_CHECK(*album.find(908, 0x61a) != first);
    }

    // A menu row: the script's stack points to an object that holds the car's record.
    alignas(16) static uint64_t stack[256]{}, row[64]{}, frame[64]{}, record[64]{}, other[64]{};
    const auto at = [](const auto& p) { return Address(&p[0]); };
    const auto here = [] { return Peek(0x100000000, 0x800000000000); };
    const auto owner = [&](Address argument, uint32_t model) {
        return armgt::aot::garage_pictures::owner(argument, model, here());
    };
    stack[128] = 0x61a;
    ARMGT_CHECK(owner(Address(&stack[128]), 0x61a) == noCar);  // a shop
    record[1] = 0x61aull << 32 | 908;
    row[15] = at(record);
    frame[21] = at(row);
    stack[40] = at(frame);
    ARMGT_CHECK(owner(Address(&stack[128]), 0x61a) == 908);
    ARMGT_CHECK(owner(Address(&stack[128]), 0x700) == noCar);
    other[1] = 0x61aull << 32 | 12;  // the same model in this row, closer than the other car
    stack[90] = at(other);
    ARMGT_CHECK(owner(Address(&stack[128]), 0x61a) == 12);
    stack[90] = 0;
    // Values that look like pointers must not crash the game: a file's page past its end reads as a fault.
    auto* past = mmap(nullptr, 32768, PROT_READ, MAP_SHARED, open("/etc/hosts", O_RDONLY), 0);
    auto* closed = mmap(nullptr, 16384, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    ARMGT_CHECK(past != MAP_FAILED && closed != MAP_FAILED);
    stack[91] = Address(past) + 16384;
    stack[92] = Address(closed);
    stack[93] = 0x200000000;
    stack[94] = ~0ull - 7;
    row[3] = Address(past) + 16384 - 8;
    ARMGT_CHECK(owner(Address(&stack[128]), 0x61a) == 908);
    // Only script data counts, and only the nearest part of it.
    ARMGT_CHECK(armgt::aot::garage_pictures::owner(Address(&stack[128]), 0x61a) == noCar);

    Album album(data);
    uint32_t model = 0x61a, color = 0;
    stack[128] = 0x61a;
    Address arguments[2]{Address(&stack[128]), Address(&color)}, returnTo[2]{0x5678, 0};
    ThreadState s{};
    const auto reset = [&] {
        s = {};
        s.gpr[DI] = 0x1000;
        s.gpr[SI] = Address(arguments);
        s.gpr[SP] = Address(returnTo);
    };
    std::string told;
    const auto call = [&](Address function, uint64_t to, uint64_t path) {
        ARMGT_CHECK(function == 0x40000000 + text && to == 0x1000);
        told = reinterpret_cast<const char*>(path);
        return true;
    };
    reset();
    ARMGT_CHECK(answer(s, 0x40000000, album, call, here()) && told == *album.find(908, model));
    ARMGT_CHECK(s.pc == 0x5678 && s.gpr[SP] == Address(returnTo + 1) && s.gpr[AX] == 0x1000);
    stack[128] = 0x700;  // a factory car
    reset();
    told.clear();
    ARMGT_CHECK(!answer(s, 0x40000000, album, call, here()) && told.empty() && s.gpr[SP] == Address(returnTo));

    ARMGT_CHECK(!takingPhoto());
    startPhoto();
    ARMGT_CHECK(takingPhoto());
    fs::remove_all(data);
    return 0;
}
