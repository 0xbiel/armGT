// Opt-in sampling profiler for guest threads, for diagnosing guest CPU bottlenecks under
// Wine/Rosetta where native profilers cannot unwind translated code.
//
// ARMGT_GUEST_PROFILE="<thread-name substring>,<delay s>,<duration s>,<Windows output path>"
// Example: ARMGT_GUEST_PROFILE=Job#0,150,20,Z:\tmp\job0.prof
// Writes "<count> <module>+<offset> <- <caller module>+<offset>" lines, most frequent first,
// plus per-module totals for the sampled instruction pointer.
#include <windows.h>
#include <tlhelp32.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <string>
#include <utility>
#include <vector>

namespace {

struct ProfileSpec {
    std::wstring thread_name;
    DWORD delay_ms = 0;
    DWORD duration_ms = 0;
    std::wstring output;
};

std::wstring Widen(const std::string& text) {
    if (text.empty()) return {};
    const int length = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring wide(static_cast<std::size_t>(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()), wide.data(), length);
    return wide;
}

bool ParseSpec(ProfileSpec& spec) {
    const char* raw = std::getenv("ARMGT_GUEST_PROFILE");
    if (!raw || !*raw) return false;
    std::vector<std::string> fields;
    std::string current;
    for (const char* p = raw; *p; ++p) {
        if (*p == ',' && fields.size() < 3) {
            fields.push_back(current);
            current.clear();
        } else {
            current.push_back(*p);
        }
    }
    fields.push_back(current);
    if (fields.size() != 4) return false;
    spec.thread_name = Widen(fields[0]);
    spec.delay_ms = static_cast<DWORD>(std::strtoul(fields[1].c_str(), nullptr, 10) * 1000);
    spec.duration_ms = static_cast<DWORD>(std::strtoul(fields[2].c_str(), nullptr, 10) * 1000);
    spec.output = Widen(fields[3]);
    return !spec.thread_name.empty() && spec.duration_ms && !spec.output.empty();
}

using GetThreadDescriptionFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);

struct SampledThread {
    HANDLE handle;
    std::wstring name;
};

std::vector<SampledThread> FindThreads(const std::wstring& name) {
    std::vector<SampledThread> threads;
    auto* describe = reinterpret_cast<GetThreadDescriptionFn>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadDescription"));
    if (!describe) {
        describe = reinterpret_cast<GetThreadDescriptionFn>(
            GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "GetThreadDescription"));
    }
    if (!describe) return threads;
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot == INVALID_HANDLE_VALUE) return threads;
    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    const DWORD self = GetCurrentProcessId();
    const DWORD me = GetCurrentThreadId();
    for (BOOL ok = Thread32First(snapshot, &entry); ok; ok = Thread32Next(snapshot, &entry)) {
        if (entry.th32OwnerProcessID != self || entry.th32ThreadID == me) continue;
        const HANDLE thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION,
                                         FALSE, entry.th32ThreadID);
        if (!thread) continue;
        PWSTR description = nullptr;
        bool match = false;
        std::wstring thread_name;
        if (SUCCEEDED(describe(thread, &description)) && description) {
            thread_name = description;
            match = name == L"*" || thread_name.find(name) != std::wstring::npos;
            LocalFree(description);
        }
        if (match) {
            threads.push_back({thread, thread_name.empty() ? std::to_wstring(entry.th32ThreadID) : thread_name});
        } else {
            CloseHandle(thread);
        }
    }
    CloseHandle(snapshot);
    return threads;
}

std::string Describe(DWORD64 address, std::map<std::wstring, unsigned long long>* modules = nullptr,
                     unsigned long long weight = 0) {
    HMODULE module = nullptr;
    char text[384];
    if (address && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                      reinterpret_cast<LPCWSTR>(address), &module) && module) {
        wchar_t path[MAX_PATH]{};
        GetModuleFileNameW(module, path, MAX_PATH);
        std::wstring file(path);
        const auto slash = file.find_last_of(L"\\/");
        if (slash != std::wstring::npos) file = file.substr(slash + 1);
        if (modules) (*modules)[file] += weight;
        std::snprintf(text, sizeof(text), "%ls+%#llx", file.c_str(),
                      static_cast<unsigned long long>(address - reinterpret_cast<DWORD64>(module)));
    } else {
        if (modules) (*modules)[L"<no module>"] += weight;
        std::snprintf(text, sizeof(text), "%#llx", static_cast<unsigned long long>(address));
    }
    return text;
}

struct ModuleRange {
    DWORD64 begin;
    DWORD64 end;
};

std::vector<ModuleRange> CodeModules() {
    std::vector<ModuleRange> ranges;
    const wchar_t* names[] = {L"GT7-CUSA24769-1.71-host-strchr.exe", L"libkernel.prx", L"libc.prx.guest.prx",
                              L"libSceVideoOut.prx", L"libc.prx"};
    for (const auto* name : names) {
        const HMODULE module = GetModuleHandleW(name);
        if (!module) continue;
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(module);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(reinterpret_cast<const BYTE*>(module) + dos->e_lfanew);
        ranges.push_back({reinterpret_cast<DWORD64>(module), reinterpret_cast<DWORD64>(module) + nt->OptionalHeader.SizeOfImage});
    }
    return ranges;
}

bool LooksLikeReturn(DWORD64 value, const std::vector<ModuleRange>& modules) {
    bool inside = false;
    for (const auto& range : modules) inside |= value >= range.begin + 8 && value < range.end;
    if (!inside) return false;
    BYTE before[7]{};
    SIZE_T read = 0;
    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(value - 7), before, sizeof(before), &read) || read != 7) {
        return false;
    }
    // call rel32 (E8), call [rip+disp32] (FF 15), call r/m (FF /2 with 2..7 byte encodings).
    if (before[2] == 0xE8 || (before[1] == 0xFF && before[2] == 0x15)) return true;
    for (int length = 2; length <= 7; ++length) {
        const BYTE op = before[7 - length];
        const BYTE modrm = length >= 2 ? before[8 - length] : 0;
        if (op == 0xFF && ((modrm >> 3) & 7) == 2) return true;
    }
    return false;
}

DWORD WINAPI ProfileThread(void* parameter) {
    auto* spec = static_cast<ProfileSpec*>(parameter);
    Sleep(spec->delay_ms);
    const auto threads = FindThreads(spec->thread_name);
    const auto modules = CodeModules();
    // key: thread name | rip | first two return addresses on the stack
    std::map<std::tuple<std::wstring, DWORD64, DWORD64, DWORD64>, unsigned long long> samples;
    std::map<std::wstring, unsigned long long> per_thread;
    unsigned long long total = 0;
    const DWORD start = GetTickCount();
    std::vector<DWORD64> stack(1024);
    while (!threads.empty() && GetTickCount() - start < spec->duration_ms) {
        for (const auto& thread : threads) {
            if (SuspendThread(thread.handle) == static_cast<DWORD>(-1)) continue;
            CONTEXT context{};
            context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
            DWORD64 callers[2]{};
            if (GetThreadContext(thread.handle, &context)) {
                SIZE_T read = 0;
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(context.Rsp), stack.data(),
                                  stack.size() * sizeof(DWORD64), &read);
                std::size_t found = 0;
                for (std::size_t i = 0; i < read / sizeof(DWORD64) && found < 2; ++i) {
                    if (LooksLikeReturn(stack[i], modules)) callers[found++] = stack[i];
                }
                ++samples[{thread.name, context.Rip & ~DWORD64{0xf}, callers[0], callers[1]}];
                ++per_thread[thread.name];
                ++total;
            }
            ResumeThread(thread.handle);
        }
        Sleep(2);
    }
    std::vector<std::pair<unsigned long long, std::tuple<std::wstring, DWORD64, DWORD64, DWORD64>>> sorted;
    for (const auto& [key, count] : samples) sorted.push_back({count, key});
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (FILE* out = _wfopen(spec->output.c_str(), L"w")) {
        std::fprintf(out, "threads=%zu samples=%llu\n", threads.size(), total);
        std::fprintf(out, "# count thread | rip <- caller1 <- caller2\n");
        for (std::size_t i = 0; i < sorted.size() && i < 400; ++i) {
            const auto& [count, key] = sorted[i];
            const auto& [name, rip, c1, c2] = key;
            std::fprintf(out, "%llu %ls | %s <- %s <- %s\n", count, name.c_str(), Describe(rip).c_str(),
                         c1 ? Describe(c1).c_str() : "-", c2 ? Describe(c2).c_str() : "-");
        }
        std::fclose(out);
    }
    for (const auto& thread : threads) CloseHandle(thread.handle);
    return 0;
}

} // namespace

void ArmgtStartGuestProfiler() {
    static ProfileSpec spec;
    if (!ParseSpec(spec)) return;
    if (const HANDLE thread = CreateThread(nullptr, 0, ProfileThread, &spec, 0, nullptr)) CloseHandle(thread);
}
