#include "metal_fragment_alias.h"
#include "metal_stage_file.h"
#include "metal_warm_record.h"

#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>

using armgt::metal::EquivalentFragmentLocals;
using armgt::metal::NormalizeFragmentLocals;
using std::string;
using Text = std::string_view;

static int checks;
#define CHECK(test) do { ++checks; if (!(test)) { \
    std::fprintf(stderr, "failed check %d at line %d\n", checks, __LINE__); \
    std::exit(1); } } while (false)

// Invented generated-style text. These tests never load Metal or a game.
static string Shader(Text body, Text extra = {}) {
    return string("#include <metal_stdlib>\n#include <simd/simd.h>\n\nusing namespace metal;\n")
        + string(extra)
        + "struct main0_out { float4 color [[color(0)]]; };\n"
          "fragment main0_out main0(float _5 [[user(locn0)]])\n"
          "{\n    main0_out out = {};\n"
        + string(body) + "\n    return out;\n}\n\n";
}

static string Change(string s, Text before, Text after) {
    auto i = s.find(before);
    CHECK(i != string::npos);
    return s.replace(i, before.size(), after);
}

static bool Eq(Text a, Text b) { return EquivalentFragmentLocals(a,b,"main0"); }
static string Key(Text s) { return NormalizeFragmentLocals(s, "main0"); }

namespace {
using namespace armgt;
using namespace armgt::metal;
using namespace armgt::stage_file;
namespace fs = std::filesystem;
using Bytes = std::vector<std::uint8_t>;

struct Directory {
    fs::path path;
    Directory() {
        auto text = (fs::canonical(fs::temp_directory_path()) / "armgt-alias.XXXXXX").string();
        CHECK(::mkdtemp(text.data()) != nullptr);
        path = text;
    }
    ~Directory() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void Write(const fs::path& path, const Bytes& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), data.size());
    CHECK(out.good());
}

Bytes Read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

void Put(int fd, off_t pos, const void* data, std::size_t n) {
    CHECK(::pwrite(fd, data, n, pos) == static_cast<ssize_t>(n));
}

void IndexTest(bool packed) {
    Directory scratch;
    const auto cache = scratch.path / "cache";
    const auto libs = cache / msl::kLibraryFolder;
    const auto path = cache / (packed ? "armgt_spirv_msl_v2.bin" : "armgt_spirv_msl_v1.bin");
    const auto index_path = cache / "armgt_fragment_alias_31_safe_v1.bin";
    fs::create_directories(libs);
    const int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    CHECK(fd >= 0);
    const auto magic = packed ? kPackedMslMagic : kMslMagic;
    Put(fd, 0, &magic, sizeof(magic));
    auto shader = [](Text name) {
        string body = "float " + string(name) + " = _5;\n";
        for (int i = 0; i < 80; ++i) body += string(name) + " += 0.125f;\n";
        return Shader(body + "out.color = float4(" + string(name) + ");");
    };
    const MetalMslSource source{shader("_13"), "main0"};
    auto block = packed ? stage_payload::PackSource(source.source)
                        : Bytes(source.source.begin(), source.source.end());
    CHECK(!block.empty());
    const std::array<StageDiskBinding,2> bindings{{
        {3, 1, 2, 4, 7, 3, 15}, {1, 2, 5, 6, 0, 4, 0}
    }};
    MetalTessellationMslStage live{
        {shader("_57"), "main0"},
        {{MetalTessellationResourceKind::Texture, 1, 2, 4, 7, 3, true, true, true},
         {MetalTessellationResourceKind::StorageBuffer, 2, 5, 6, {}, 4}},
        true};
    StageRecordHeader raster{{11, 12, 31, 2u << 24}, 5, static_cast<std::uint32_t>(block.size()),
                             2, 3, static_cast<std::uint8_t>(packed ? 7 : 3)};
    StageRecordHeader tess = raster;
    tess.key.kind_extra = 8u << 24;
    tess.fragment_outputs = 0;
    tess.flags &= ~2u;
    const auto append = [&](const StageRecordHeader& h) {
        const auto start = ::lseek(fd, 0, SEEK_END);
        Put(fd, start, &h, kStageHeaderBytes);
        off_t pos = start + kStageHeaderBytes;
        Put(fd, pos, source.entry_point.data(), source.entry_point.size());
        pos += source.entry_point.size();
        Put(fd, pos, block.data(), block.size());
        Put(fd, pos + block.size(), bindings.data(), sizeof(bindings));
        return static_cast<std::uint64_t>(start);
    };
    const auto offset = append(raster);
    const auto tess_offset = append(tess);
    const auto digest = msl::LibraryDigest(source);
    const auto file = libs / (digest + ".metallib");
    const Bytes payload{9, 3, 6, 2};
    Write(file, payload);
    auto build = [&](bool validated, const std::function<bool()>& more) {
        FragmentAliasBuilder builder;
        builder.Observe(fd, magic, offset, raster, source);
        builder.Observe(fd, magic, offset, raster, source);
        builder.Observe(fd, magic, tess_offset, tess, source);
        auto invalid = raster;
        invalid.key.kind_extra |= 7;
        builder.Observe(fd, magic, offset, invalid, source);
        invalid = raster;
        invalid.flags |= 128;
        builder.Observe(fd, magic, offset, invalid, source);
        invalid = tess;
        invalid.fragment_outputs = 1;
        builder.Observe(fd, magic, tess_offset, invalid, source);
        return builder.Publish(cache, [&](const string& d) { return validated && d == digest; }, more);
    };
    const auto yes = [] { return true; };
    for (const char* k : {"ARMGT_FRAGMENT_ALIAS", "ARMGT_PRECOMPILED_MSL",
                          "ARMGT_MSL_CONSTANT_BUFFERS", "ARMGT_METAL_MATH_MODE"}) ::unsetenv(k);
    CHECK(!build(true, yes) && !fs::exists(index_path));
    ::setenv("ARMGT_FRAGMENT_ALIAS", "true", 1);
    CHECK(!build(true, yes));
    ::setenv("ARMGT_FRAGMENT_ALIAS", "1", 1);
    CHECK(!FragmentAliasIndex::Open(cache));
    CHECK(!build(false, yes) && !fs::exists(index_path));
    CHECK(build(true, yes) == 2);
    const auto original = Read(index_path);
    CHECK(original.size() == 56 + 2 * 128);
    auto index = FragmentAliasIndex::Open(cache);
    CHECK(index && index->Find(live.shader).empty());
    FragmentAliasScope active(live, 3, true);
    auto lookup = [&] { return index->Find(live.shader); };
    CHECK(lookup().empty()); // Shared pipeline paths may also run on the render thread.
    FragmentAliasWorker worker;
    CHECK(lookup() == payload);
    MetalMslSource copy = live.shader;
    CHECK(index->Find(copy).empty());
    {
        FragmentAliasScope bad(live, 3, true, FragmentAliasKind::Raster, &copy);
        CHECK(index->Find(copy).empty());
        auto moved = std::move(live.shader);
        FragmentAliasScope raster_scope(live, 3, true, FragmentAliasKind::Raster, &moved);
        CHECK(index->Find(moved) == payload);
        live.shader = std::move(moved);
    }
    {
        FragmentAliasScope inner(live, 0, false, FragmentAliasKind::Tessellation);
        CHECK(lookup() == payload);
    }
    { FragmentAliasScope wrong(live, 0, false); CHECK(lookup().empty()); }
    { FragmentAliasScope wrong(live, 3, false); CHECK(lookup().empty()); }
    { FragmentAliasScope wrong(live, 3, true, FragmentAliasKind::Tessellation); CHECK(lookup().empty()); }
    CHECK(lookup() == payload);
    const auto saved = live;
    auto reject = [&] { CHECK(lookup().empty()); live = saved; };
    live.shader.entry_point = "other"; reject();
    live.shader = source; reject();
    live.shader.source = Change(live.shader.source, "0.125f", "0.126f"); reject();
    live.shader.source = Change(live.shader.source, "_57 +=", "_123 +="); reject();
    live.uses_buffer_sizes = false; reject();
    std::swap(live.resources[0], live.resources[1]); reject();
    live.resources[0].kind = MetalTessellationResourceKind::Sampler; reject();
    live.resources[0].descriptor_set++; reject();
    live.resources[0].descriptor_binding++; reject();
    live.resources[0].metal_index++; reject();
    live.resources[0].sampler_index.reset(); reject();
    live.resources[0].sampler_index = 0; reject();
    live.resources[0].count++; reject();
    live.resources[0].shadgt_aux_data = false; reject();
    live.resources[0].writable = false; reject();
    live.resources[0].runtime_array_at_zero = false; reject();
    live.resources.pop_back(); reject();
    for (auto [key,value] : {std::pair{"ARMGT_FRAGMENT_ALIAS","0"}, {"ARMGT_PRECOMPILED_MSL","0"},
                             {"ARMGT_MSL_CONSTANT_BUFFERS","1"}, {"ARMGT_METAL_MATH_MODE","relaxed"}}) {
        ::setenv(key, value, 1);
        CHECK(!FragmentAliasIndex::Open(cache) && lookup().empty() && !build(true, yes));
        ::unsetenv(key);
        ::setenv("ARMGT_FRAGMENT_ALIAS", "1", 1);
    }
    CHECK(lookup() == payload);
    int calls = 0;
    CHECK(build(true, [&]{ ++calls; return true; }) == 2);
    CHECK(!build(true, [&]{ return --calls != 0; }));
    CHECK(Read(index_path) == original);
    for (std::size_t i : {0u, 8u, 12u, 16u, 24u, 59u, 189u}) {
        auto damaged = original;
        damaged[i] ^= 1;
        Write(index_path, damaged);
        CHECK(!FragmentAliasIndex::Open(cache));
    }
    fs::resize_file(index_path, 55);
    CHECK(!FragmentAliasIndex::Open(cache));
    Write(index_path, original);
    const auto held = scratch.path / "held";
    for (const auto& target : {index_path, path, libs, cache}) {
        fs::rename(target, held);
        fs::create_symlink(held, target);
        CHECK(!FragmentAliasIndex::Open(cache));
        CHECK(!build(true, yes));
        fs::remove(target);
        fs::rename(held, target);
    }
    fs::rename(file, held);
    fs::create_symlink(held, file);
    CHECK(lookup().empty() && !build(true, yes));
    fs::remove(file);
    CHECK(lookup().empty());
    fs::rename(held, file);
    Write(file, Bytes{9, 3, 6, 3});
    CHECK(lookup().empty());
    Write(file, payload);
    CHECK(lookup() == payload);
    const auto binding_offset = offset + kStageHeaderBytes + raster.ep_len + block.size();
    unsigned char value = 0;
    Put(fd, binding_offset + 24, &value, 1);
    CHECK(lookup().empty());
    Put(fd, binding_offset, bindings.data(), sizeof(bindings));
    value = 0xab;
    Put(fd, binding_offset + 27, &value, 1); // Alignment is not ABI.
    CHECK(lookup() == payload);
    value = block.back() ^ 1;
    Put(fd, binding_offset - 1, &value, 1);
    CHECK(lookup().empty());
    Put(fd, binding_offset - 1, &block.back(), 1);
    CHECK(lookup() == payload);
    append(tess);
    auto extended = FragmentAliasIndex::Open(cache);
    CHECK(extended && extended->Find(live.shader) == payload);
    CHECK(::ftruncate(fd, offset + 8) == 0);
    CHECK(lookup().empty() && !FragmentAliasIndex::Open(cache));
    CHECK(::close(fd) == 0);
}
} // namespace

int main() {
    IndexTest(false);
    IndexTest(true);
    const auto a = Shader("    float _1 = _5 + 2.0f;\n    out.color = float4(_1);");
    const auto b = Shader("    float _901 = _5 + 2.0f;\n    out.color = float4(_901);");
    CHECK(Eq(a,b) && Eq(b,a) && Key(a) == Key(b));
    CHECK(!Eq(a,a)); // Exact source is handled before this fallback.
    CHECK(!EquivalentFragmentLocals(a,b,"other"));
    CHECK(!EquivalentFragmentLocals(a,b,Text("main0\0",6)));
    CHECK(Key(Shader("out.color = float4(1.0);")).empty());
    const auto pragma = "#pragma clang diagnostic ignored \"-Wmissing-prototypes\"\n\n";
    CHECK(Eq(pragma + a, pragma + b) && !Eq(pragma + a,b));
    CHECK(Eq(Shader("float _7;\n_7 = _5;\nif (_7 > 0.0f)\n{\nfloat2 _8 = float2(_7);\n"
                    "out.color = float4(_8.x);\n}\nelse\n{\n_7 += 1.0f;\n}"),
             Shader("float _8;\n_8 = _5;\nif (_8 > 0.0f)\n{\nfloat2 _7 = float2(_8);\n"
                    "out.color = float4(_7.x);\n}\nelse\n{\n_8 += 1.0f;\n}")));
    CHECK(Eq(Shader("for (;;)\n{\nfloat _1 = _5;\nif (_1 == _5)\n{\nbreak;\n}\ncontinue;\n}"),
             Shader("for (;;)\n{\nfloat _0 = _5;\nif (_0 == _5)\n{\nbreak;\n}\ncontinue;\n}")));
    CHECK(Eq(Shader("float _9_copy;\nfloat _9 = _5;\n_9_copy = _9;"),
             Shader("float _9_copy;\nfloat _16383 = _5;\n_9_copy = _16383;")));
    CHECK(!Eq(Shader("float _9_copy;\nfloat _9 = _5;\n_9_copy = _9;"),
              Shader("float _7_copy;\nfloat _7 = _5;\n_7_copy = _7;")));
    CHECK(!Eq(Shader("float _1 = foo_1;"), Shader("float _2 = foo_2;")));
    CHECK(!Eq(Shader("float _1 = 1.0f_1;"), Shader("float _2 = 1.0f_2;")));
    CHECK(!Eq(Shader("float _1 = _5;\nfloat _2 = _1;\nout.color = float4(_1);"),
              Shader("float _3 = _5;\nfloat _4 = _3;\nout.color = float4(_4);")));
    for (Text literal : {"2.0", "2.00f", "2.0h", "-2.0f", "0x1.0p+1f", "3.0f"})
        CHECK(!Eq(a,Change(b,"2.0f",literal)));
    for (Text suffix : {"_901a", "_901_2", "prefix_901", "0_901", "_9010", "_901_copy"})
        CHECK(!Eq(a,Change(b,"(_901)",string("(")+string(suffix)+")")));
    CHECK(!Eq(a,Change(b,"_5 +","_6 +")));
    CHECK(!Eq(a,Change(b,"color(0)","color(1)")));
    CHECK(!Eq(a,Change(b,"locn0","locn1")));
    CHECK(!Eq(a,Change(b,"float4(_901)","half4(_901)")));
    CHECK(!Eq(a,Change(b,"_5 +","_5 -")));
    CHECK(!Eq(a,Change(b,"    float _901","  float _901")));
    CHECK(!Eq(a,Change(b,"_901 =","_901  =")));
    CHECK(!Eq(a,Change(b,".color",".value")));
    for (Text replacement : {"vertex", "kernel", "Fragment", "fragmented"})
        CHECK(Key(Change(a,"fragment",replacement)).empty());
    for (Text extra : {"#if 1\n", "#define _1 x\n", "#include <custom.h>\n",
                       "#pragma foo\n", "// comment\n", "/* comment */\n", "float _1;\n",
                       "const char* q = \"_1\";\n", "float x = '_';\n", "float __x;\n",
                       "int x;\\\n", "%:define _1 value\n", "float @1@;\n", "float nonascii_é;\n"})
        CHECK(Key(Shader("float _1 = _5;",extra)).empty());
    CHECK(Key(Change(a,"float _1",Text("fl\0at _1",8))).empty());
    for (Text text : {
        "float _1;", "int _1 = 0;", "float3 _1 = float3(1);", "float _01 = 0;",
        "float _5 = 0;", "float _16384 = _5;", "float _99999999999999999 = _5;",
        "float _2 = _2;", "float _2 = _3;\nfloat _3 = _1;", "_3 = _1;",
        "float _2 = _1, _3 = _1;", "float _2(_1);", "float (_2) = _1;", "auto _2 = _1;",
        "float* _2 = &_1;", "uint _2[2];", "float _2 = ;", "float _2 = _1; _2 = _5;",
        "float _2 = v._1;", "float _2 = v.  _1;", "float _2 = v::_1;",
        "float _2 = v:: _1;", "float _2 = v-> _1;", "float _2 = _1();",
        "float _2 = _1 (x);", "float _2 = 1e+_1;", "float _2 = ._1;",
        "float _2 = float4(_1;", "float _2 = (_1];", "float _2 = val[_1;",
        "if (_1)\nfloat _2 = _1;", "if (_1) {", "if (bool _2 = _1)\n{\n}",
        "if (Foo* _1 = p)\n{\n}", "if (_1)\n{\nfloat _1 = _5;\n}",
        "if (_1)\n{\nfloat _2;\n}\n_2 = _1;",
        "if (_1)\n{\nfloat _2;\n}\nelse\n{\n_2 = _1;\n}",
        "if (_1)\n{\nfloat _2;\n}\nelse\n{\nfloat _2;\n}",
        "else\n{\n}", "for (int _1 = 0; _1 < 3; _1++)\n{\n}",
        "while (_1)\n{\n}", "do\n{\n}", "switch (_1)\n{\n}",
        "constant Foo& named = _1;", "constant Foo& _1 = named;", "int local = 1;",
        "#define NEXT 1", "float _2 = \"_1\";", "float _2 = '_';", "float _2 = __LINE__;",
        "_1 = 1; // comment", "_1 = /* here */ 1;", "_1 = @1@;", "_1 = \\\n2;",
        "}", "{", "if (_1)\n{", "if (_1)", "main0_out out = {};"
    }) {
        const auto src = Shader("float _1 = _5;\n" + string(text));
        CHECK(Key(src).empty());
    }
    CHECK(Key(a + "float _1;\n").empty());
    CHECK(Key(a + string(260 * 1024, '\n')).empty());
    CHECK(Key(Shader("float _1 = " + string(4097, '0') + ";")).empty());
    CHECK(Key(Shader("float _1 = " + string(65, '(') + "_5" + string(65, ')') + ";")).empty());
    string deep = "float _1 = _5;\n";
    for (int i = 0; i != 40; ++i) deep += "if (_1)\n{\n";
    for (int i = 0; i != 40; ++i) deep += "}\n";
    CHECK(Key(Shader(deep)).empty());
    std::array<int,4> order{1, 2, 3, 4};
    auto permutation = [&](bool changed) {
        auto id = [&](int n) { return "_" + std::to_string(order[n]); };
        return Shader("float " + id(0) + " = _5;\nfloat " + id(1) + " = 1.0f;\nfloat " + id(2)
            + " = " + id(0) + " - " + id(1) + ";\nfloat " + id(3) + " = " + id(2) + " + "
            + id(changed ? 1 : 0) + ";\nout.color = float4(" + id(3) + ");");
    };
    const auto base = permutation(false);
    do {
        CHECK(Key(base) == Key(permutation(false)));
        CHECK(!Eq(base,permutation(true)));
    } while (std::next_permutation(order.begin(),order.end()));
    std::printf("%d generated fragment alias checks passed\n",checks);
}
