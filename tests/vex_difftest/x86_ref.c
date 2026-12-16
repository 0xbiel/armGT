// x86-64 reference executor (test tooling only; runs under Rosetta on Apple Silicon).
// Reads cases from argv[1], executes each instruction at its original address with the
// supplied register and memory state, and writes results to argv[2].
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

enum { kMem = 1024 };
typedef struct {
    uint64_t gpr[16];
    uint64_t rflags;
    uint8_t ymm[16][32];
    uint8_t fx[512];  // FXSAVE image: x87 control, status, abridged tags, ST(0)..ST(7)
} State;
typedef struct {
    uint64_t code_addr, mem_addr;
    uint32_t insn_len, pad;
    uint8_t insn[16];
    State state;
    uint8_t mem[kMem];
} Case;
typedef struct {
    State state;
    uint8_t mem[kMem];
} Result;

extern void run_case(State* ctx);
extern void armgt_after(void);
extern uint64_t g_target;
extern uint8_t g_fx[512];

static void map_fixed(uint64_t start, uint64_t end, int prot) {
    const uint64_t page = 0x4000;
    start &= ~(page - 1);
    end = (end + page - 1) & ~(page - 1);
    void* p = mmap((void*)start, end - start, prot, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "mmap %#llx-%#llx prot %d: ", (unsigned long long)start, (unsigned long long)end, prot); perror("");
        exit(1);
    }
}

int main(int argc, char** argv) {
    FILE* in = fopen(argv[1], "rb");
    FILE* out = fopen(argv[2], "wb");
    if (!in || !out) return 2;
    Case c;
    const int trace = getenv("X86_REF_TRACE") != NULL;
    while (fread(&c, sizeof(c), 1, in) == 1) {
        uint64_t code_end = c.code_addr + c.insn_len + 14;
        map_fixed(c.code_addr, code_end, PROT_READ | PROT_WRITE);
        uint64_t lo = c.mem_addr, hi = c.mem_addr + kMem;
        if (hi <= c.code_addr - 0x4000 || lo >= code_end + 0x4000) map_fixed(lo, hi, PROT_READ | PROT_WRITE);
        memcpy((void*)c.mem_addr, c.mem, kMem);
        uint8_t* code = (uint8_t*)c.code_addr;
        memcpy(code, c.insn, c.insn_len);
        // jmp qword ptr [rip+0] followed by the absolute return address.
        uint8_t* jump = code + c.insn_len;
        jump[0] = 0xFF;
        jump[1] = 0x25;
        memset(jump + 2, 0, 4);
        uint64_t after = (uint64_t)&armgt_after;
        memcpy(jump + 6, &after, 8);
        uint64_t code_page = c.code_addr & ~(uint64_t)0x3fff;
        if (mprotect((void*)code_page, ((code_end + 0x3fff) & ~(uint64_t)0x3fff) - code_page, PROT_READ | PROT_EXEC)) {
            perror("mprotect");
            return 1;
        }
        g_target = c.code_addr;
        if (trace) fprintf(stderr, "case %u at %#llx\n", c.pad, (unsigned long long)c.code_addr);
        Result r;
        memcpy(&r.state, &c.state, sizeof(State));
        memcpy(g_fx, c.state.fx, sizeof(g_fx));
        run_case(&r.state);
        memcpy(r.state.fx, g_fx, sizeof(g_fx));
        memcpy(r.mem, (void*)c.mem_addr, kMem);
        fwrite(&r, sizeof(r), 1, out);
    }
    fclose(out);
    return 0;
}
