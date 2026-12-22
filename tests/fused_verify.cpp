// Runs a fused guest function and the pieces it was made from out of the same random registers
// and memory, and compares every register, flag and byte they leave behind. test_fused.py
// builds both libraries. Usage: fused_verify FUSED REFERENCE SYMBOLS ENTRIES CASES SEED STAGE SEGMENTS
#include "aot_state.hpp"
#include <csetjmp>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/time.h>
#include <fcntl.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
using Fn = void (*)(ThreadState*);
constexpr uint64_t kArena = 0x20000000000ull, kSize = 1 << 18, kPage = 16384;
// Seven flag bytes without AF, which x86 leaves undefined after logical instructions.
constexpr uint64_t kDefinedFlags = 0xff00ffffffffffull;
static long nans, returned; static int budget; static std::map<uint64_t, Fn>* entryTable;
static sigjmp_buf jump; static volatile uint64_t fault; static volatile int stop; static volatile sig_atomic_t armed;
static std::map<uint64_t, int> extra; static uint64_t caseSeed;
static uint64_t mix(uint64_t x) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27; x *= 0x94d049bb133111ebull; return x ^ (x >> 31); }
static uint64_t word(uint64_t at) {
    const uint64_t r = mix(at * 0x9e3779b97f4a7c15ull + caseSeed), v = mix(r), style = mix(caseSeed + 77) % 4; const uint64_t k = style == 0 ? r % 16 : style == 1 ? (r % 16 < 13 ? 0 : 6 + r % 10) : style == 2 ? (r % 16 < 9 ? 0 : 6 + r % 4) : (r % 16 < 8 ? 0 : 12);
    if (k < 6) return kArena + (v % (kSize - 0x10000) & ~15ull) + 0x8000;
    if (k < 9) return v % 5;
    if (k < 10) return v % 5 | (v >> 40) % 5 << 32;
    if (k < 11) return 0;
    if (k < 12) { double d = double(int64_t(v % 4001) - 2000) / 16; uint64_t u; memcpy(&u, &d, 8); return u; }
    float f[2] = {float(int64_t(v % 4001) - 2000) / 64, float(int64_t((v >> 32) % 4001) - 2000) / 512}; uint64_t u; memcpy(&u, f, 8); return u;
}
static void fill(uint64_t at, uint64_t n) { for (uint64_t i = 0; i < n; i += 8) *(uint64_t*)(at + i) = word(at + i); }
static void handler(int sig, siginfo_t* info, void*) {
    const uint64_t a = uint64_t(info->si_addr);
    if (!armed) { signal(sig, SIG_DFL); return; }
    if ((sig == SIGSEGV || sig == SIGBUS) && a > 0x30000000000ull && a < 0x600000000000ull && extra.size() < 48 && !extra.count(a & ~(kPage - 1))) {
        const uint64_t p = a & ~(kPage - 1);
        if (mmap((void*)p, kPage, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0) != MAP_FAILED) { fill(p, kPage); extra[p] = 1; return; }
    }
    fault = sig == SIGALRM ? 0 : a; stop = sig;
    siglongjmp(jump, 1);
}
struct Outcome { ThreadState s; int stop; uint64_t fault; std::vector<char> arena; std::map<uint64_t, std::vector<char>> pages; };
static std::unordered_map<uint64_t, Fn> pieces; static std::set<uint64_t> covered; static long steps;
static void alarmIn(int ms) { itimerval t{{0, 0}, {ms / 1000, ms % 1000 * 1000}}; setitimer(ITIMER_REAL, &t, nullptr); }
extern "C" void fakeCallee(ThreadState* s);
// What Runtime::Step does: a call through a pointer may also land inside this function.
static void step(ThreadState* s) {
    if (auto it = entryTable->find(s->pc); it != entryTable->end()) return it->second(s);
    if (auto it = pieces.find(s->pc); it != pieces.end()) return it->second(s);
    fakeCallee(s);
}
template <class F> static Outcome attempt(const ThreadState& start, F f) {
    Outcome o; o.s = start; for (auto& [p, _] : extra) munmap((void*)p, kPage); extra.clear();
    fill(kArena, kSize); stop = 0; fault = 0; budget = 8;
    static ThreadState live; live = start;
    if (!sigsetjmp(jump, 1)) { armed = 1; alarmIn(60); f(live); }
    alarmIn(0); armed = 0;
    o.s = live; o.stop = stop; o.fault = fault; o.arena.assign((char*)kArena, (char*)kArena + kSize);
    for (auto& [p, _] : extra) o.pages[p].assign((char*)p, (char*)p + kPage);
    return o;
}

// A stand-in callee: scramble what a call may change, then return, now and then somewhere else.
extern "C" __attribute__((visibility("default"))) void fakeCallee(ThreadState* s) {
    const uint64_t sp = s->gpr[SP]; if (sp < kArena || sp + 8 > kArena + kSize) return;
    uint64_t to; memcpy(&to, (void*)sp, 8); if (!entryTable->count(to) || budget-- <= 0) return;
    const uint64_t h = mix(s->pc * 31 + to + budget + caseSeed); ++returned;
    for (int i = 0; i < 16; ++i) if (i != SP && i != 5) s->gpr[i] = mix(h + i) % 4 ? kArena + 0x8000 + (mix(h * 3 + i) % 0x30000 & ~31ull) : mix(h ^ i) % 9;
    for (int i = 0; i < 6; ++i) ((uint8_t*)&s->flags)[i] = mix(h + 50 + i) & 1;
    for (int i = 0; i < 32; ++i) { uint64_t v[2] = {word(h % 100000 + i * 2), word(h % 100000 + 1 + i * 2)}; memcpy(i < 16 ? &s->xmm[i] : &s->ymm_high[i - 16], v, 16); }
    s->gpr[SP] = sp + 8; s->pc = to;
    if (h % 13 == 0) { auto it = entryTable->begin(); std::advance(it, h / 13 % entryTable->size()); s->pc = it->first; }
}

static bool same(const char* a, const char* b, size_t n, size_t* where) {
    if (!memcmp(a, b, n)) return true;
    for (size_t i = 0; i + 4 <= n; i += 4) if (memcmp(a + i, b + i, 4)) {
        float x, y; memcpy(&x, a + i, 4); memcpy(&y, b + i, 4); double p, q; memcpy(&p, a + (i & ~7ul), 8); memcpy(&q, b + (i & ~7ul), 8);
        if ((x != x && y != y) || (p != p && q != q)) { ++nans; continue; }
        *where = i; return false;
    }
    return true;
}
int main(int argc, char** argv) {
    freopen("/dev/null", "w", stderr); const int cases = atoi(argv[5]); uint64_t seed = strtoull(argv[6], nullptr, 0);
    const std::string image = std::string(argv[7]) + "/";
    std::ifstream segs(argv[8]); uint64_t at, size; int prot; std::string file;
    while (segs >> at >> size >> prot >> file) {
        int fd = open((image + file).c_str(), O_RDONLY); const uint64_t whole = (size + kPage - 1) & ~(kPage - 1);
        if (mmap((void*)at, whole, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0) == MAP_FAILED) { perror("image"); return 2; }
        pread(fd, (void*)at, size, 0); mprotect((void*)at, whole, PROT_READ); close(fd);
    }
    if (mmap((void*)kArena, kSize, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0) == MAP_FAILED) return 2;
    void *fused = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), *ref = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!fused || !ref) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    std::string name; std::ifstream syms(argv[3]);
    while (syms >> name) pieces[strtoull(name.c_str() + 13, nullptr, 16)] = (Fn)dlsym(ref, name.c_str() + 1);
    struct sigaction sa{}; sa.sa_sigaction = handler; sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    for (int s : {SIGSEGV, SIGBUS, SIGABRT, SIGALRM, SIGTRAP, SIGILL}) sigaction(s, &sa, nullptr);
    std::map<uint64_t, Fn> entries; std::ifstream list(argv[4]); std::string fn; uint64_t pc;
    while (list >> std::hex >> pc >> fn) entries[pc] = (Fn)dlsym(fused, fn.c_str());
    entryTable = &entries; if (auto* p = (Fn*)dlsym(fused, "armgt_fused_step")) *p = step;
    long done = 0, faulted = 0, skipped = 0, bad = 0;
    for (auto& [entry, code] : entries) for (int c = 0; c < cases; ++c) {
        caseSeed = mix(seed + entry * 1315423911ull + uint64_t(c) * 2654435761ull);
        ThreadState s{}; s.pc = entry;
        for (int i = 0; i < 16; ++i) s.gpr[i] = word(i + 1);
        for (int i : {0, 1, 2, 6, 7, 3}) if (mix(caseSeed + i) % 3) s.gpr[i] = kArena + 0x8000 + (mix(caseSeed ^ i) % 0x30000 & ~31ull);
        s.gpr[SP] = kArena + 0x20000 + (mix(caseSeed + 99) % 64) * 16 + 8; s.gpr[5] = s.gpr[SP] + 0x400 + (mix(caseSeed + 98) % 64) * 32 - 8;
        s.fsbase = kArena + 0x10000; s.gsbase = kArena + 0x18000;
        for (int i = 0; i < 6; ++i) ((uint8_t*)&s.flags)[i] = mix(caseSeed + 200 + i) & 1; 
        for (int i = 0; i < 32; ++i) { uint64_t v[2] = {word(1000 + i * 2), word(1001 + i * 2)}; memcpy(i < 16 ? &s.xmm[i] : &s.ymm_high[i - 16], v, 16); }
        s.x87.control = 0x37f;
        steps = 0;
        auto a = attempt(s, [&](ThreadState& t) { for (;;) { auto it = pieces.find(t.pc); if (it == pieces.end()) { const uint64_t was = t.pc, sp = t.gpr[SP]; fakeCallee(&t); if (t.gpr[SP] == sp) return; continue; } covered.insert(t.pc); if (++steps > 100000) { stop = SIGALRM; return; } it->second(&t); } });
        if (a.stop == SIGALRM) { ++skipped; continue; }
        auto b = attempt(s, [&](ThreadState& t) { t.host.stack_limit = c % 5 == 0 ? ~0ull : 0; for (;;) {
            if (auto it = entries.find(t.pc); it != entries.end()) { it->second(&t); continue; }
            if (auto it = pieces.find(t.pc); it != pieces.end()) { it->second(&t); continue; }
            const uint64_t sp = t.gpr[SP]; fakeCallee(&t); if (t.gpr[SP] == sp) return; } });
        size_t w = 0; std::string why;
        if (a.stop != b.stop || (a.stop && a.fault - b.fault + 32 > 64)) why = "stop " + std::to_string(a.stop) + "/" + std::to_string(b.stop);
        else if (!same(a.arena.data(), b.arena.data(), kSize, &w)) { char t[120]; snprintf(t, 120, "memory rsp %llx rbp %llx %016llx/%016llx", a.s.gpr[SP] - kArena, a.s.gpr[5] - kArena, *(uint64_t*)&a.arena[w & ~7ull], *(uint64_t*)&b.arena[w & ~7ull]); why = t; }
        else if (a.pages.size() != b.pages.size()) why = "pages";
        else for (auto& [p, v] : a.pages) { auto it = b.pages.find(p); if (it == b.pages.end() || !same(v.data(), it->second.data(), kPage, &w)) { why = "page"; break; } }
        if (why.empty() && !a.stop) {
            // Did it leave through a call (its return address is on top) or a return (just popped)?
            const uint64_t sp = a.s.gpr[SP]; uint64_t top = 0, popped = 0;
            if (sp >= kArena + 8 && sp + 8 <= kArena + kSize) { memcpy(&top, &a.arena[sp - kArena], 8); memcpy(&popped, &a.arena[sp - 8 - kArena], 8); }
            const bool left = entries.count(top) || popped == a.s.pc;
            if (a.s.pc != b.s.pc) why = "pc";
            else if (memcmp(&a.s.gpr, &b.s.gpr, 128)) { why = "gpr"; for (int i = 0; i < 16; ++i) if (a.s.gpr[i] != b.s.gpr[i]) { w = i; break; } }
            else if (!left && ((a.s.flags ^ b.s.flags) & kDefinedFlags)) { char t[80]; snprintf(t, 80, "flags %014llx/%014llx", a.s.flags & 0xffffffffffffffull, b.s.flags & 0xffffffffffffffull); why = t; }
            else if (!same((char*)&a.s.xmm, (char*)&b.s.xmm, 512, &w)) why = "vector";
            else if (memcmp(&a.s.x87, &b.s.x87, sizeof a.s.x87)) why = "x87";
        }
        if (!why.empty()) { if (++bad <= 4) printf("MISMATCH entry %llx case %d: %s at %#zx, pc %llx/%llx fault %llx/%llx\n", entry, c, why.c_str(), w, a.s.pc, b.s.pc, a.fault, b.fault); }
        else a.stop ? ++faulted : ++done;
    }
    printf("ok %ld to-fault %ld skipped %ld bad %ld nan %ld pieces %zu/%zu returns %ld\n", done, faulted, skipped, bad, nans, covered.size(), pieces.size(), returned);
    return bad ? 1 : 0;
}
