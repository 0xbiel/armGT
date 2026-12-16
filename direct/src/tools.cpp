#include <armgt/direct/tools.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <initializer_list>
#include <utility>

#if defined(__APPLE__)
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace armgt::direct {

MetalTools::MetalTools(std::string assembler, std::string linker)
    : assembler_(std::move(assembler)), linker_(std::move(linker)) {}

namespace {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using Bytes = std::vector<std::uint8_t>;
using Error = ToolError;

std::uint64_t Elapsed(Time start) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now()-start).count());
}

#if defined(__APPLE__)

struct FD {
    int value{-1};
    FD() = default;
    ~FD() { Reset(); }
    FD(const FD&) = delete;
    FD& operator=(const FD&) = delete;
    FD(FD&& other) noexcept : value(std::exchange(other.value,-1)) {}
    FD& operator=(FD&& other) noexcept {
        if (this != &other) Reset(std::exchange(other.value,-1));
        return *this;
    }
    void Reset(int fd = -1) {
        if (value >= 0) ::close(value);
        value = fd;
    }
    bool Nonblocking() const {
        int f = ::fcntl(value,F_GETFL);
        return f >= 0 && ::fcntl(value,F_SETFL,f | O_NONBLOCK) == 0;
    }
};

struct Spawn {
    posix_spawn_file_actions_t actions{};
    posix_spawnattr_t attrs{};
    bool a{}, b{};
    std::vector<FD> sources;
    Spawn() = default;
    Spawn(const Spawn&) = delete;
    ~Spawn() {
        if (a) posix_spawn_file_actions_destroy(&actions);
        if (b) posix_spawnattr_destroy(&attrs);
    }
    bool Init() {
        a = posix_spawn_file_actions_init(&actions) == 0;
        b = posix_spawnattr_init(&attrs) == 0;
        if (!a || !b) return false;
        sigset_t allowed, defaults;
        sigemptyset(&allowed);
        sigemptyset(&defaults);
        sigaddset(&defaults,SIGPIPE);
        return posix_spawnattr_setflags(&attrs,POSIX_SPAWN_CLOEXEC_DEFAULT |
                  POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF) == 0 &&
               posix_spawnattr_setsigmask(&attrs,&allowed) == 0 &&
               posix_spawnattr_setsigdefault(&attrs,&defaults) == 0;
    }
    bool Pipe(FD& parent, int target, int floor, bool input) {
        int pair[2];
        if (::pipe(pair) != 0) return false;
        FD child;
        child.Reset(pair[input ? 0 : 1]);
        parent.Reset(pair[input ? 1 : 0]);
        if (::fcntl(parent.value,F_SETFD,FD_CLOEXEC) ||
            ::fcntl(child.value,F_SETFD,FD_CLOEXEC) || !parent.Nonblocking()) return false;
        // Per-descriptor SIGPIPE handling never changes application policy.
        if (input && ::fcntl(parent.value,F_SETNOSIGPIPE,1) != 0) return false;
        // Keep source descriptors above every dup2 destination, even if the
        // embedding application has closed a standard descriptor.
        if (child.value < floor) {
            int high = ::fcntl(child.value,F_DUPFD_CLOEXEC,floor);
            if (high < 0) return false;
            child.Reset(high);
        }
        if (posix_spawn_file_actions_adddup2(&actions,child.value,target) != 0) return false;
        sources.push_back(std::move(child));
        return true;
    }
};

// Keep xcrun's normal developer selection, without inheriting arbitrary
// tool overrides or dynamic loader settings from the launching process.
struct Environment {
    std::vector<std::string> entries{"PATH=/usr/bin:/bin:/usr/sbin:/sbin", "LC_ALL=C"};
    std::vector<char*> pointers;
    Environment() {
        for (const char* name : {"HOME","TMPDIR","DEVELOPER_DIR","SDKROOT","TOOLCHAINS",
                                 "CLANG_MODULE_CACHE_PATH"}) {
            if (const auto* value = std::getenv(name); value && *value)
                entries.push_back(std::string(name) + '=' + value);
        }
        for (auto& entry : entries) pointers.push_back(entry.data());
        pointers.push_back(nullptr);
    }
};

int Target(std::size_t i) { return i ? static_cast<int>(i+2) : STDIN_FILENO; }
struct Channel {
    FD fd;
    std::string_view text;
    std::size_t sent{};
};

struct Child {
    Child(Error stage, std::size_t cap) : failure(stage), limit(cap) {}
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;
    ~Child() {
        if (pid > 0) {
            pid_t r;
            do { r = ::waitpid(pid,nullptr,WNOHANG); } while (r < 0 && errno == EINTR);
            if (r == 0) {
                ::kill(pid,SIGKILL);
                while (::waitpid(pid,nullptr,0) < 0 && errno == EINTR) {}
            }
        }
    }

    const Error failure;
    const std::size_t limit;
    pid_t pid{-1};
    Time start{};
    std::uint64_t elapsed{};
    int status{};
    FD out, err;
    std::vector<Channel> inputs;
    Bytes data;
    const Child* upstream{};
    bool broken{};

    Error Launch(std::vector<std::string> command,
                 std::span<const std::string_view> contents, Environment& env) {
        Spawn spawn;
        if (!spawn.Init()) return Error::System;
        inputs.resize(std::max<std::size_t>(contents.size(),1));
        const auto floor = static_cast<int>(inputs.size()+2);
        for (std::size_t i=0;i<inputs.size();++i) {
            if (i < contents.size()) inputs[i].text = contents[i];
            if (!spawn.Pipe(inputs[i].fd,Target(i),floor,true)) return Error::System;
        }
        if (!spawn.Pipe(out,STDOUT_FILENO,floor,false) ||
            !spawn.Pipe(err,STDERR_FILENO,floor,false)) return Error::System;
        std::vector<char*> argv;
        for (auto& s : command) argv.push_back(s.data());
        argv.push_back(nullptr);
        pid_t child = -1;
        start = Clock::now();
        const int rc = ::posix_spawn(&child,argv[0],&spawn.actions,&spawn.attrs,
                                     argv.data(),env.pointers.data());
        if (rc != 0) return rc == ENOENT || rc == EACCES ? Error::Unavailable : Error::System;
        pid = child;
        return Error::None;
    }
    bool Closed() const { return out.value < 0 && err.value < 0; }
    bool Done() const { return pid < 0 && Closed(); }
    Error Reap() {
        if (pid > 0) {
            pid_t r = ::waitpid(pid,&status,WNOHANG);
            if (r < 0 && errno != EINTR) {
                if (errno == ECHILD) pid = -1;
                return Error::System;
            }
            if (r > 0) {
                pid = -1;
                elapsed = Elapsed(start);
            }
        }
        if (Done()) {
            if (broken || !WIFEXITED(status) || WEXITSTATUS(status)) return failure;
            for (const auto& c : inputs) if (c.sent != Size(c)) return failure;
            if (upstream && !upstream->Done()) return failure;
        }
        return Error::None;
    }
    std::size_t Size(const Channel& c) const {
        return upstream ? upstream->data.size() : c.text.size();
    }
    bool CanWrite(Channel& c) const {
        if (c.fd.value < 0) return false;
        if (c.sent < Size(c)) return true;
        // A failing assembler can close stdout before reporting an error.
        // Only tell the linker that the object is complete on successful exit.
        if (!upstream || upstream->Done()) c.fd.Reset();
        return false;
    }
    Error Write(Channel& c) {
        if (!CanWrite(c)) return Error::None;
        const void* begin = upstream ? static_cast<const void*>(upstream->data.data()+c.sent)
                                     : static_cast<const void*>(c.text.data()+c.sent);
        const auto count = std::min<std::size_t>(Size(c)-c.sent,16384);
        const auto n = ::write(c.fd.value,begin,count);
        if (n > 0) c.sent += static_cast<std::size_t>(n);
        else if (n < 0 && errno == EPIPE) {
            broken = true;
            c.fd.Reset();
        } else if (n < 0 && errno != EINTR && errno != EAGAIN) return Error::System;
        return Error::None;
    }
    Error Drain(FD& fd, std::string& diagnostic, std::size_t diagnostic_cap) {
        std::array<std::uint8_t,16384> chunk;
        const auto n = ::read(fd.value,chunk.data(),chunk.size());
        if (n == 0) fd.Reset();
        else if (n < 0) {
            if (errno != EINTR && errno != EAGAIN) return Error::System;
        } else if (&fd == &out) {
            if (static_cast<std::size_t>(n) > limit-data.size()) return Error::Limit;
            data.insert(data.end(),chunk.begin(),chunk.begin()+n);
        } else {
            const auto avail = diagnostic_cap-diagnostic.size();
            diagnostic.append(reinterpret_cast<const char*>(chunk.data()),
                              std::min<std::size_t>(avail,n));
            if (static_cast<std::size_t>(n) > avail) return Error::Limit;
        }
        return Error::None;
    }
};

struct Watch {
    Child* process;
    FD* reader;
    Channel* writer;
};

Error Pump(std::initializer_list<Child*> children, Time deadline,
           std::string& diagnostics, std::size_t log_cap) {
    std::vector<pollfd> fds;
    std::vector<Watch> watch;
    for (;;) {
        if (Clock::now() >= deadline) return Error::Timeout;
        fds.clear();
        watch.clear();
        bool done = true;
        bool reaping = false;
        for (auto* p : children) {
            if (auto e=p->Reap(); e!=Error::None) return e;
            if (p->Done()) continue;
            done = false;
            reaping |= p->Closed();
            for (auto* r : {&p->out,&p->err}) {
                if (r->value < 0) continue;
                fds.push_back({r->value,POLLIN,0});
                watch.push_back({p,r,nullptr});
            }
            for (auto& c : p->inputs) if (p->CanWrite(c)) {
                fds.push_back({c.fd.value,POLLOUT,0});
                watch.push_back({p,nullptr,&c});
            }
        }
        if (done) return Error::None;
        const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline-Clock::now()).count();
        if (left <= 0) return Error::Timeout;
        const auto timeout = static_cast<int>(std::min<std::int64_t>(left,reaping?1:100));
        const auto ready = ::poll(fds.data(),static_cast<nfds_t>(fds.size()),timeout);
        if (ready < 0) {
            if (errno == EINTR) continue;
            return Error::System;
        }
        for (std::size_t k=0;k<fds.size();++k) {
            const auto bits = fds[k].revents;
            if (!bits) continue;
            if (bits & POLLNVAL) return Error::System;
            auto w=watch[k];
            auto e = w.reader ? w.process->Drain(*w.reader,diagnostics,log_cap)
                              : w.process->Write(*w.writer);
            if (e!=Error::None) return e;
        }
    }
}

bool ToolPath(const std::string& path, std::string_view name) {
    if (path.empty() || path.front()!='/' || !path.ends_with(std::string("/") + std::string(name)) ||
        std::any_of(path.begin(),path.end(),[](unsigned char c){return c < 32 || c == 127;}))
        return false;
    struct stat st{};
    // Preserve the xcrun spelling. Apple ships dispatchers as symlinks
    // whose argv[0] selects the documented command-line interface.
    return ::stat(path.c_str(),&st)==0 && S_ISREG(st.st_mode) &&
           !(st.st_mode & S_IWOTH) && ::access(path.c_str(),X_OK)==0;
}

std::string Find(const char* name, Environment& env) {
    Child p(Error::Unavailable,4096);
    std::string diagnostic;
    if (p.Launch({"/usr/bin/xcrun","-f",name},{},env)!=Error::None ||
        Pump({&p},Clock::now()+std::chrono::seconds(3),diagnostic,4096)!=Error::None) return {};
    std::string path(p.data.begin(),p.data.end());
    if (!path.empty() && path.back()=='\n') path.pop_back();
    return ToolPath(path,name) ? path : std::string{};
}
#endif
} // namespace

std::optional<MetalTools> MetalTools::Discover() noexcept {
#if defined(__APPLE__)
    try {
        Environment env;
        auto a=Find("metal-as",env);
        if (a.empty()) return {};
        auto l=Find("metallib",env);
        if (l.empty() || a.substr(0,a.rfind('/'))!=l.substr(0,l.rfind('/'))) return {};
        return MetalTools(std::move(a),std::move(l));
    } catch (...) {}
#endif
    return {};
}

ToolResult MetalTools::Assemble(std::string_view ir,const ToolLimits& limits) const noexcept {
    return Assemble(std::span<const std::string_view>(&ir,1),limits);
}

ToolResult MetalTools::Assemble(std::span<const std::string_view> modules,
                                const ToolLimits& limits) const noexcept {
    ToolResult result;
    const auto begin=Clock::now();
    auto fail = [&](Error e) {
        result.error=e;
        result.bytes.clear();
        result.elapsed_ns=Elapsed(begin);
        return std::move(result);
    };
#if defined(__APPLE__)
    try {
        if (modules.empty() || limits.timeout.count()<=0 ||
            limits.timeout>std::chrono::minutes(1)) return fail(Error::InvalidInput);
        if (modules.size()>limits.max_modules || modules.size()>64) return fail(Error::Limit);
        std::size_t input=0;
        for (auto ir:modules) {
            if (ir.size()>limits.max_ir_bytes-input) return fail(Error::Limit);
            if (ir.empty() || ir.find('\0')!=std::string_view::npos) return fail(Error::InvalidInput);
            input+=ir.size();
        }
        const auto deadline=begin+limits.timeout;
        if (!ToolPath(assembler_,"metal-as") || !ToolPath(linker_,"metallib"))
            return fail(Error::Unavailable);
        Environment env;
        const bool stream=limits.overlap && modules.size()==1;
        Child linker(Error::Linker,limits.max_library_bytes);
        std::vector<Bytes> objects;
        objects.reserve(modules.size());
        std::vector<std::string> args{linker_,"-o","-"};
        for (auto ir : modules) {
            if (Clock::now()>=deadline) return fail(Error::Timeout);
            Child assembler(Error::Assembler,limits.max_air_bytes-result.air_bytes);
            auto e=assembler.Launch({assembler_,"-","-o","-"},
                                    std::span<const std::string_view>(&ir,1),env);
            if (e!=Error::None) return fail(e);
            if (stream) {
                linker.upstream=&assembler;
                args.emplace_back("-");
                if ((e=linker.Launch(std::move(args),{},env))!=Error::None) return fail(e);
                e=Pump({&assembler,&linker},deadline,result.diagnostic,limits.max_diagnostic_bytes);
                result.linker_ns=linker.elapsed;
                linker.upstream=nullptr;
            } else {
                e=Pump({&assembler},deadline,result.diagnostic,limits.max_diagnostic_bytes);
            }
            result.assembler_ns+=assembler.elapsed;
            if (e!=Error::None) return fail(e);
            if (assembler.data.size()<4) return fail(Error::InvalidOutput);
            result.air_bytes+=assembler.data.size();
            if (!stream) objects.push_back(std::move(assembler.data));
        }
        if (!stream) {
            if (Clock::now()>=deadline) return fail(Error::Timeout);
            std::vector<std::string_view> views;
            for (const auto& object:objects) {
                args.push_back(objects.size()==1?"-":"/dev/fd/"+std::to_string(Target(views.size())));
                views.emplace_back(reinterpret_cast<const char*>(object.data()),object.size());
            }
            auto e=linker.Launch(std::move(args),views,env);
            if (e!=Error::None) return fail(e);
            e=Pump({&linker},deadline,result.diagnostic,limits.max_diagnostic_bytes);
            result.linker_ns=linker.elapsed;
            if (e!=Error::None) return fail(e);
        }
        const auto& bytes=linker.data;
        if (bytes.size()<4 || !std::equal(bytes.begin(),bytes.begin()+4,"MTLB"))
            return fail(Error::InvalidOutput);
        result.bytes=std::move(linker.data);
        result.elapsed_ns=Elapsed(begin);
        return result;
    } catch (...) {return fail(Error::System);}
#else
    (void)modules;
    (void)limits;
    return fail(Error::Unavailable);
#endif
}
} // namespace armgt::direct
