#include <armgt/direct/relative.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
using namespace armgt::direct;
using U = std::uint32_t;
using WordMask = std::uint64_t;

void Check(bool ok, int line) {
    if (ok) return;
    std::fprintf(stderr, "relative test failed on line %d\n", line);
    std::abort();
}
#define CHECK(x) Check(bool(x), __LINE__)

// Synthetic instruction encoders. All immediate assignments, register numbers
// and empty scheduling slots below are arbitrary legal test values.
struct Words { U lo{}, hi{}; };
constexpr U V(U r) { return r+256; }
constexpr U K(U n) { return n+128; }
constexpr Words Mov(U d, U s, bool pair = false) {
    return {0xbe800000u | (d<<16) | ((pair ? 4u : 3u)<<8) | s};
}
constexpr Words AndNot(U d, U s, U remove) {
    return {0x80000000u | (21u<<23) | (d<<16) | (remove<<8) | s};
}
constexpr Words Unary(U op, U d, U s) {
    return {0x7e000000u | (d<<17) | (op<<9) | s};
}
constexpr Words Binary(U op, U d, U a, U b) {
    return {(op<<25) | (d<<17) | (b<<9) | a};
}
constexpr Words Ternary(U op, U d, U a, U b, U c = 0) {
    return {0xd0000000u | (op<<17) | d, (c<<18) | (b<<9) | a};
}
constexpr Words Guard(U n, U v) {
    return {0x7c000000u | (214u<<17) | (v<<9) | K(n)};
}
constexpr Words Sop(U op, U imm = 0) {
    return {0xbf800000u | (op<<16) | (imm&65535)};
}
constexpr U exec = 126, m0 = 124, vcc = 106, mask = 6, saved = 20, rem = 24;
constexpr U eq = 28, pick = 12, spare = 13, g = 5, sel = 23, offset = 13;
constexpr U base = 40, vgprs = 64, sgprs = 48;
constexpr std::array<U,3> dest = {17,6,23};
enum Slot : U {
    Entry, Anchor, Extra, Init, Test1, Skip1, Pick1, Advance, Pad1, Restore1,
    Test2, Skip2, Pick0, Pad2, Restore2, Test3, Skip3, Mul, Wait, SaveM, SaveE,
    SaveR, Head, Eq, SetM, Remove, X, Y, Z, Resume, Back, RestoreE, PadM,
    RestoreM, Tail, A, B, C, D, E, Done, Count
};
struct Program {
    std::array<Words,Count> raw{};
    std::array<Instruction,Count> code{};
    bool decode() {
        U pc = 0;
        for (U j=0; j<Count; ++j) {
            const U w[] = {raw[j].lo, raw[j].hi};
            auto d = Decode(w,0);
            if (!d) return false;
            d->pc = pc;
            pc += d->words;
            code[j] = *d;
        }
        return true;
    }
    void link(Slot from, U op, Slot to) {
        CHECK(decode());
        raw[from] = Sop(op,code[to].pc - (code[from].pc+1));
    }
    Program() {
        raw.fill(Sop(0));
        raw[Anchor] = Mov(mask, exec, true);
        raw[Init] = Ternary(256, g, K(1), K(2), vcc);
        raw[Test1] = Guard(1,g);
        raw[Pick1] = Unary(1,sel,K(1));
        raw[Advance] = Ternary(256, g, K(4), K(3), 36);
        raw[Restore1] = Mov(exec,mask,true);
        raw[Test2] = Guard(2,g);
        raw[Pick0] = Unary(1,sel,K(0));
        raw[Restore2] = Mov(exec,mask,true);
        raw[Test3] = Guard(3,g);
        raw[Mul] = Binary(11,offset,K(3),sel);
        raw[Wait] = Sop(12,0x7f);
        raw[SaveM] = Mov(spare,m0);
        raw[SaveE] = Mov(saved,exec,true);
        raw[SaveR] = Mov(rem,exec,true);
        raw[Head] = Unary(2,pick,V(offset));
        raw[Eq] = Ternary(210,eq,pick,V(offset));
        raw[SetM] = Mov(m0,pick);
        raw[Remove] = AndNot(rem,rem,eq);
        for (U k=0;k<3;++k) raw[X+k] = Unary(67,dest[k],V(base+k));
        raw[Resume] = Mov(exec,rem,true);
        raw[RestoreE] = Mov(exec,saved,true);
        raw[RestoreM] = Mov(m0,spare);
        raw[Done] = Sop(1);
        link(Skip1,8,Restore1);
        link(Skip2,8,Restore2);
        link(Skip3,8,Tail);
        link(Back,5,Head);
        CHECK(decode());
    }
    std::optional<RelativeLoop> match() {
        if (!decode()) return std::nullopt;
        return MatchRelativeLoop(code,Head,vgprs,sgprs);
    }
};

void StructuralTests() {
    Program p;
    auto hit = p.match();
    CHECK(hit && hit->begin==Head && hit->end==PadM);
    CHECK(hit->selector==sel && hit->index==offset);
    CHECK(hit->dst==dest);
    for (U k=0;k<3;++k) CHECK(hit->base[k]==base+k);
    CHECK(MatchRelativeLoop(p.code,Head,vgprs));
    auto without_wait = p;
    for (U n=Wait;n<Done;++n) without_wait.raw[n]=without_wait.raw[n+1];
    without_wait.link(Skip3,8,static_cast<Slot>(Tail-1));
    CHECK(without_wait.decode());
    auto shorter=MatchRelativeLoop(without_wait.code,Head-1,vgprs,sgprs);
    CHECK(shorter && shorter->begin==Head-1 && shorter->end==PadM-1);
    CHECK(!MatchRelativeLoop({},0,vgprs));
    CHECK(!MatchRelativeLoop(p.code,std::numeric_limits<std::size_t>::max(),vgprs));
    CHECK(!MatchRelativeLoop(p.code,Eq,vgprs));
    CHECK(!MatchRelativeLoop(p.code,Head,base+5));
    CHECK(!MatchRelativeLoop(p.code,Head,257));
    CHECK(!MatchRelativeLoop(p.code,Head,vgprs,eq+1));
    CHECK(!MatchRelativeLoop(p.code,Head,vgprs,105));
    for (U n=0;n<Count;++n) CHECK(!MatchRelativeLoop(std::span(p.code).first(n),Head,vgprs));
    for (U n=0;n<Count;++n) {
        auto bad=p.code;
        ++bad[n].pc;
        CHECK(!MatchRelativeLoop(bad,Head,vgprs));
        bad=p.code;
        ++bad[n].words;
        CHECK(!MatchRelativeLoop(bad,Head,vgprs));
        bad=p.code;
        ++bad[n].opcode;
        CHECK(!MatchRelativeLoop(bad,Head,vgprs));
    }

    auto reject = [&](Slot n, Words w, int line) {
        auto q=p;
        q.raw[n]=w;
        Check(!q.match(),line);
    };
#define DENY(n,w) reject((n),(w),__LINE__)
    auto scheduled = p;
    scheduled.raw[Extra] = scheduled.raw[Init];
    scheduled.raw[Init] = Unary(8,7,V(11));
    CHECK(scheduled.match());
    scheduled.raw[Init] = Unary(8,g,V(11));
    CHECK(!scheduled.match());
    scheduled.raw[Init] = Mov(exec,rem,true);
    CHECK(!scheduled.match());
    scheduled.raw[Init] = Ternary(1,mask,V(1),V(2));
    CHECK(!scheduled.match());
    // GET_RESINFO reads its full resource descriptor, even after M0 restore.
    auto info = p;
    info.raw[Tail] = {0xf0384800,0x00080a02};
    CHECK(info.match());
    info.raw[Tail].hi = 0x00030a02;
    CHECK(!info.match());
    // A lane-address chain and private LDS traffic can bracket the loop.
    // Neither side may hide a read of an erased scalar or of temporary M0.
    constexpr Words store{0xd8340000, 0x709}, load{0xd8d80000, 0x29000034};
    auto spill = p;
    spill.raw[Extra] = store;
    spill.raw[Tail] = Ternary(292,9,193,K(0));
    spill.raw[A] = Binary(35,9,193,9);
    spill.raw[B] = Binary(26,9,K(2),9);
    spill.raw[C] = load;
    CHECK(spill.match());
    spill.raw[D] = Mov(4,rem);
    CHECK(!spill.match());
    DENY(Tail,Ternary(292,9,193,pick));
    DENY(Tail,Binary(35,9,rem,9));
    DENY(Tail,Binary(26,9,eq,9));
    DENY(PadM,load);
    DENY(PadM,store);
    DENY(Pad1,store);
    DENY(Anchor,Mov(mask,2,true));
    DENY(Extra,Mov(mask+1,3));
    DENY(Init,Ternary(256,g,K(0),K(2),vcc));
    auto abs=p.raw[Init]; abs.lo |= 1u<<8;
    DENY(Init,abs);
    DENY(Test1,Guard(2,g));
    DENY(Test2,Guard(3,g));
    DENY(Test3,Guard(2,g));
    DENY(Pick1,Unary(1,sel,K(2)));
    DENY(Pick0,Unary(1,sel,K(1)));
    DENY(Pad1,Unary(1,sel,K(4)));
    DENY(Pad2,Unary(1,g,K(1)));
    DENY(Pad1,Mov(exec,rem,true));
    DENY(Pad2,Mov(mask,3));
    DENY(Advance,Ternary(256,g,K(4),K(1),36));
    DENY(Restore1,Mov(exec,rem,true));
    DENY(Restore2,Mov(exec,saved,true));
    DENY(Mul,Binary(11,offset,K(4),sel));
    DENY(Mul,Binary(11,offset,K(3),sel+1));
    DENY(SaveM,Mov(spare,pick));
    DENY(SaveE,Mov(saved,vcc,true));
    DENY(SaveR,Mov(rem,vcc,true));
    DENY(Head,Unary(2,pick,V(offset+1)));
    DENY(Eq,Ternary(210,eq,pick+1,V(offset)));
    DENY(Eq,Ternary(210,eq,pick,V(offset+1)));
    DENY(Eq,Ternary(210,eq,pick,V(offset),1));
    DENY(SetM,Mov(m0,spare));
    DENY(Remove,AndNot(rem,rem,saved));
    DENY(Resume,Mov(exec,saved,true));
    DENY(RestoreE,Mov(exec,rem,true));
    DENY(RestoreM,Mov(m0,pick));
    DENY(PadM,Mov(19,m0));
    DENY(PadM,Mov(spare,4));
    DENY(X,Unary(67,dest[0],V(base+1)));
    DENY(Y,Unary(67,dest[1],V(base+3)));
    DENY(Z,Unary(67,dest[2],V(base+5)));
    DENY(Z,Unary(67,dest[1],V(base+2)));
    DENY(Y,Unary(67,offset,V(base+1)));
    DENY(Y,Unary(67,base+4,V(base+1)));
    DENY(X,Unary(67,vgprs,V(base)));
    DENY(Z,Unary(67,dest[2],base+2));
    DENY(Entry,Sop(5,p.code[Head].pc-1));
    DENY(Entry,Sop(2,p.code[Eq].pc));
    DENY(Entry,Sop(2,p.code[Anchor].pc));
    DENY(Entry,Sop(2,0x7fff));
    for (auto branch : {Skip1,Skip2,Skip3,Back}) {
        auto q=p;
        q.raw[branch].lo+=1;
        CHECK(!q.match());
        q=p;
        q.raw[branch].lo^=1u<<16;
        CHECK(!q.match());
    }
    // A material discard may bypass the entire selection, never part of it.
    auto q=p;
    q.link(Extra,4,Tail);
    CHECK(q.match());
    for (auto target : {Anchor, Init, Test1, Head, RestoreM}) {
        q.link(Extra,4,target);
        CHECK(!q.match());
    }
    q.link(Extra,4,Tail);
    q.link(Tail,4,Init);
    CHECK(!q.match());
    q=p;
    q.raw[Anchor]=Mov(exec,mask,true);
    CHECK(q.match());
    q=p;
    q.raw[Anchor]=Mov(exec,vcc,true);
    q.raw[Extra]=Mov(mask,vcc,true);
    CHECK(q.match());
    q.raw[Entry]=Mov(exec,vcc,true);
    q.raw[Anchor]=Mov(vcc,2,true);
    CHECK(!q.match());
    // SGPR0 is a valid saved mask. Distinguish it from no pending copy.
    q=p;
    q.raw[Restore1]=q.raw[Restore2]=Mov(exec,0,true);
    q.raw[Anchor]=Mov(0,exec,true);
    q.raw[Extra]=Mov(exec,vcc,true);
    CHECK(!q.match());
    q.raw[Anchor]=Mov(0,vcc,true);
    CHECK(q.match());
}


void LivenessTests() {
    Program p;
    for (U s : {pick,eq,eq+1,rem,rem+1,253u}) {
        auto q=p;
        q.raw[A]=Mov(40,s);
        CHECK(!q.match());
        q.raw[Tail]=s == 253 ? AndNot(40,36,38) : Mov(s,K(0));
        CHECK(q.match());
        q.link(Entry,2,Head);
        CHECK(!q.match());
    }
    p.link(Tail,6,B);
    p.raw[A]=Mov(pick,K(0));
    p.raw[B]=Mov(40,pick);
    CHECK(!p.match());
    p.raw[A]=Mov(40,pick);
    p.raw[B]=Mov(pick,K(0));
    CHECK(!p.match());
    p.raw[A]=Mov(40,K(0));
    p.raw[C]=Mov(40,pick);
    CHECK(p.match());
    p.link(B,2,A);
    CHECK(!p.match());
    p=Program{};
    p.link(A,4,C);
    CHECK(!p.match());
    p=Program{};
    p.raw[Tail]=Unary(1,1,eq+1);
    CHECK(!p.match());
    p.raw[Tail]=Ternary(256,1,K(0),K(1),rem);
    CHECK(!p.match());
    p.raw[Tail]=Mov(34,eq,true);
    CHECK(!p.match());
    p=Program{};
    // A masked tail loop can carry an unchanged subset of live temporaries.
    p.raw[Tail]={0x7d2a2c80};
    p.raw[B]={0xe0302000,0x80081802};
    p.link(A,8,E);
    p.link(D,2,Tail);
    CHECK(p.match());
    p.raw[B].hi=(p.raw[B].hi & 0x00ffffff) | (pick<<24);
    CHECK(!p.match());
    p.raw[B]={0xe0302000,0x80031802}; // descriptor overlaps pick
    CHECK(!p.match());
    p.raw[B]={0xc0000000u | (1u<<22) | (eq<<15) | (1u<<8)};
    p.link(A,8,E);
    p.link(D,2,Tail);
    CHECK(!p.match()); // newly pending at the backedge
    p.raw[C]=Sop(12,0);
    CHECK(p.match());
    p.raw[E]=Mov(40,eq);
    CHECK(!p.match()); // header can exit without executing the load
    p=Program{};
    // S_LOAD_DWORDX2 overwrites the match pair asynchronously.
    p.raw[Tail]={0xc0000000u | (1u<<22) | (eq<<15) | (1u<<8)};
    p.raw[B]=Mov(40,eq);
    CHECK(!p.match());
    p.raw[A]=Sop(12,0x100);
    CHECK(!p.match());
    p.raw[A]=Sop(12,0x0);
    CHECK(p.match());
    p.raw[Tail].lo+=1u<<15;
    CHECK(!p.match());
}

using Regs = std::array<U,vgprs>;
using Wave = std::array<Regs,64>;
void Equivalence(const RelativeLoop& m, WordMask initial, WordMask low, WordMask high) {
    Wave input{};
    WordMask active = 0;
    for (U n = 0; n<64; ++n) {
        auto& v = input[n];
        const WordMask bit = WordMask{1} << n;
        for (U i = 0; i<vgprs; ++i)
            v[i] = ((0x9e3779b9u * (i+1)) ^ (0xdeadbeefu * (n+1)));
        v[base] = n % 2 ? 0x7fc03333u : 0x80000000u;
        v[base+3] = n % 2 ? 0xff812345u : 0;
        if (!(initial&bit)) continue;
        v[g] = (low&bit) ? 2 : 1;
        if (v[g]<=1) {
            v[sel]=1;
            v[g]=(high&bit) ? 3 : 4;
        }
        if (v[g]<=2) v[sel]=0;
        if (v[g]>3) continue;
        active |= bit;
        v[offset]=3*(v[sel]&0xffffff);
    }
    auto reference=input, candidate=input;
    WordMask remaining=active;
    U groups = 0;
    while (remaining) {
        CHECK(++groups <= 2);
        const U m0_value=reference[static_cast<std::size_t>(std::countr_zero(remaining))][offset];
        WordMask matched=0;
        for (U n=0;n<64;++n) {
            const WordMask bit=WordMask{1}<<n;
            auto& v=reference[n];
            if (!(remaining&bit) || v[offset]!=m0_value) continue;
            matched |= bit;
            for (U k=0;k<3;++k) v[dest[k]]=v[base+k+m0_value];
        }
        CHECK(matched);
        remaining &= ~matched;
    }
    for (U n=0;n<64;++n) {
        if (!(active&(WordMask{1}<<n))) continue;
        auto& v=candidate[n];
        const U index=v[m.index];
        CHECK(index == 0 || index == 3);
        for (U k=0;k<3;++k)
            v[m.dst[k]]=index==0 ? v[m.base[k]] : v[m.base[k]+3];
    }
    CHECK(candidate==reference);
}
} // namespace

int main() {
    StructuralTests();
    LivenessTests();
    Program p;
    auto hit = p.match();
    CHECK(hit);
    for (U bits=0;bits<4096;++bits)
        Equivalence(*hit,bits&15,(bits>>4)&15,bits>>8);
    WordMask rng=0xfe0123456789abcdull;
    const auto next=[&]{
        rng^=rng<<13; rng^=rng>>7; rng^=rng<<17;
        return rng;
    };
    for (U n=0;n<512;++n) {
        const auto active=next(), low=next(), high=next();
        Equivalence(*hit,active,low,high);
    }
    Equivalence(*hit,~WordMask{},0xaaaaaaaaaaaaaaaaull,~WordMask{});
    Equivalence(*hit,WordMask{1}<<63,0,~WordMask{});
    std::puts("RelativeLoop structural, liveness and 4,610 synthetic wave checks passed");
}

