#include <armgt/direct/air.hpp>
#include <armgt/direct/compiler.hpp>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace armgt::direct;
using U = std::uint32_t;
using Code = std::vector<U>;

constexpr U nop = 0xbf800000u, wait = 0xbf8c007fu;
constexpr U branch(U op, U delta) {
    return nop | op << 16 | (delta & 65535);
}
constexpr U scalar(U op, U dst, U a, U b) {
    return 0x80000000u | op << 23 | dst << 16 | b << 8 | a;
}
constexpr U load(U dest, U off, U op = 2) {
    return 0xc0000000u | op << 22 | dest << 15 | off;
}
constexpr U mov(U v, U s) {
    return 0x7e000200u | v << 17 | s;
}
constexpr U read_count = load(4, 256 + 63, 0);
constexpr U compare = 0xbf000000u | (10u << 16) | (4u << 8) | 2u;
constexpr U vector_compare = 0x7c000000u | (209u << 17) | (6u << 9) | 2u;
enum Pos : U {
    Entry,
    Count,
    Retire,
    Save,
    Cmp,
    Select,
    Merge,
    SaveMask,
    SetExec,
    Skip,
    Shift,
    Read0,
    Add1,
    Read1,
    Add2,
    Read2,
    Add3,
    Read3,
    Drain,
    Red,
    Green,
    Blue,
    Alpha,
    Export,
    Output,
    End
};

// User s0:1 is the root and s2 selects a 64-byte row. The count at byte
// 252 belongs to the mandatory static prefix, which fits four full rows.
Code Sample(bool vector = false) {
    Code p{nop,
           read_count,
           wait,
           0xbe86047eu,
           compare,
           scalar(11, 106, 126, 128),
           scalar(23, 106, 106, 126),
           scalar(15, 6, 6, 106),
           scalar(15, 126, 126, 106),
           branch(8, Export - Skip - 1),
           scalar(30, 8, 2, 134),
           load(12, 8),
           scalar(2, 9, 8, 144),
           load(16, 9),
           scalar(2, 9, 8, 160),
           load(20, 9),
           scalar(2, 8, 8, 176),
           load(24, 8),
           wait,
           mov(0, 12),
           mov(1, 16),
           mov(2, 20),
           mov(3, 24),
           0xf800180fu,
           0x03020100u,
           0xbf810000u};
    if (vector) {
        p[Cmp] = p[Select] = nop;
        p[Merge] = mov(6, 4);
        p[SaveMask] = mov(7, 3);
        p[SetExec] = vector_compare;
    }
    return p;
}

FragmentState State() {
    FragmentState s;
    s.user_sgprs = 4;
    s.sgprs = 32;
    s.vgprs = 12;
    s.io.targets[0] = IoTarget::Float;
    s.io.target_mask = s.io.shader_mask = 15;
    s.io.spi_color_format = 9;
    return s;
}

void Validate(const Code& code, bool expected, int line) {
    const auto s = State();
    auto m = CompileFragment(code, s);
    auto a = air::Build(code, s);
    if (!m || !a || a.entries.size() != 1 || HasBoundedRoots(m) != expected ||
        HasBoundedRoots(a.entries[0]) != expected) {
        std::fprintf(stderr, "root proof check at line %d: expected %d MSL failure %u AIR success %d\n",
                     line, expected, U(m.failure), bool(a));
        std::abort();
    }
    if (!expected)
        return;
    for (const auto* stage :
         {static_cast<const FragmentInfo*>(&m), static_cast<const FragmentInfo*>(&a.entries[0])}) {
        assert(stage->root_bound && stage->bindings.size() == 1 && stage->uses_parameters);
        const auto& b = *stage->root_bound;
        assert(b.resource == 0 && b.count_resource == 0 && b.count_offset == 252);
        assert(b.stride == 64 && b.width == 64);
        assert(stage->bindings[0].resource.dynamic && stage->bindings[0].resource.min_bytes == 256);
        assert(b.Fits(0, 256) && b.Fits(4, 256) && !b.Fits(5, 256));
        assert(!b.Fits(0, 255) && !b.Fits(0xffffffffu, 65536));
    }
    m.root_bound->count_resource = 1;
    assert(!HasBoundedRoots(m));
    m.root_bound->count_resource = 0;
    m.root_bound->stride = 0;
    assert(!HasBoundedRoots(m));
    m.root_bound.reset();
    assert(!HasBoundedRoots(m));
}

// A selected row first loaded by scalar instructions is reloaded through
// a synthetic byte-address V# after reconvergence. Lanes with no selected
// row keep -1, which must be excluded before calculating the byte offset.
Code Alias() {
    auto p=Sample(true);
    p.resize(Drain+1);
    p[Entry]=mov(5,193);
    p[Skip]=branch(8,Drain+2-Skip-1);
    p.insert(p.end(), {
        mov(5,2), 0xbefe0406u,                   // preserve s2, restore saved EXEC
        0x7c000000u|(133u<<17)|(5u<<9)|193u,    // V_CMP_NE_I32 -1, v5
        0xbe86246au, branch(8,15),               // s6 = EXEC, EXEC &= VCC
        (26u<<25)|(4u<<17)|(5u<<9)|134u,        // v4 = v5 << 6
        0xbe880300u, 0xbe890301u, 0xbe8a03c1u, 0xbe8b03ffu, 0x2000c004u,
        0xe0381000u, 0x80020004u, 0xe0381010u, 0x80020804u,
        0xe0381020u, 0x80020c04u, 0xe0381030u, 0x80021004u,
        wait, 0xf800180fu, 0x130e0900u, 0xbf810000u
    });
    return p;
}

void CheckAlias() {
    auto s=State();
    s.vgprs=20;
    auto words=Alias();
    const auto off=CompileFragment(words,s);
    assert(off && off.root_bound && off.bindings.size()==2 && !off.bindings[1].root_alias);
    s.prove_root_alias=true;
    const auto m=CompileFragment(words,s);
    const auto a=air::Build(words,s);
    assert(m && m.root_bound && m.bindings[1].root_alias && m.msl==off.msl);
    assert(a && a.entries.size()==1 && a.entries[0].bindings[1].root_alias);
    const auto reject=[&](U pos,U word) {
        auto altered=words;
        altered.at(pos)=word;
        const auto f=CompileFragment(altered,s);
        if (f) for (const auto& b:f.bindings) assert(!b.root_alias);
    };
    reject(Entry,mov(5,194));                       // wrong sentinel
    reject(Drain+1,mov(5,3));                       // unproved scalar
    reject(Drain,scalar(2,2,2,129));               // index changed after check
    reject(Drain+3,words[Drain+3]^(7u<<17));       // compare equal instead of unequal
    reject(Drain+4,0xbe86247eu);                   // mask source changed
    reject(Drain+6,words[Drain+6]^1u);             // wrong row stride
    reject(Drain+7,0xbe880302u);                   // different root
    reject(Drain+9,0xbe8a0381u);                   // finite V# count
    reject(Drain+11,0x20027204u);                  // noncanonical control
    reject(Drain+13,0x80020404u);                  // clobber address before next read
    reject(Drain+14,0xe0381000u);                  // duplicate row field
    reject(Drain+15,0x80020807u);                  // alternate address
    reject(Drain+18,0xe0381040u);                  // crosses the 64-byte row
    reject(Entry,branch(8,Drain+6-1));             // bypass the guard
}

// The first loop selects a row under a scalar count guard. A second loop
// scans successors and reloads the last selected row after restoring EXEC.
void CheckPair() {
    const auto move_s=[](U d,U s){ return 0xbe800300u|(d<<16)|s; };
    const auto vector=[](U op,U d,U a,U b){ return (op<<25)|(d<<17)|(b<<9)|a; };
    const auto cmp=[](U op,U a,U b){ return 0x7c000000u|(op<<17)|(b<<9)|a; };
    Code p{mov(5,193),read_count,wait,0xbe86047eu};
    const U entry=p.size();
    p.insert(p.end(),{nop,mov(6,128),move_s(2,128),0xbe8a047eu,
                      0xbefe040au,cmp(214,128,6),nop});
    const U guard=p.size();
    const auto table=Sample();
    p.insert(p.end(),table.begin()+Cmp,table.begin()+Drain+1);
    p.push_back(mov(7,2));                  // remember the checked index
    p.push_back(scalar(2,2,2,129));
    p.push_back(branch(5,entry+4-p.size()-1));
    const U candidate=p.size();
    p.insert(p.end(),{nop,mov(5,263),cmp(133,193,5),0xbe86246au,nop,
                      move_s(8,0),move_s(9,1),move_s(10,193),move_s(11,255),0x2000c004u,
                      mov(8,261),0xbe9e246au,nop});
    const U next=p.size();
    // A = selected + 1. B = min(count-1,A). Enter while count > A.
    p.insert(p.end(),{vector(34,9,129,5),scalar(2,5,4,193),vector(17,8,5,9),
                      cmp(212,4,9),nop,vector(26,4,134,9)});
    const auto fields=[&] {
        for (U j=0;j<4;++j) {
            p.push_back(0xe0381000u|j*16);
            p.push_back(0x80020004u|((12+j*4)<<8));
        }
        p.push_back(wait);
    };
    fields();
    p.push_back(nop);                       // optional temporary before the guarded assignment
    const U update=p.size();
    p.push_back(mov(8,265));                // B = A after proving A < count
    p.push_back(vector(37,9,129,9));
    p.push_back(branch(5,next+3-p.size()-1));
    const U restore=p.size();
    p.insert(p.end(),{0xbefe041eu,vector(26,4,134,8)});
    fields();
    const U finish=p.size();
    p.insert(p.end(),{0xf800180fu,0x1814100cu,0xbf810000u});
    for (U j:{entry+6,guard+(Skip-Cmp)}) p[j]=branch(8,candidate-j-1);
    for (U j:{entry,candidate,candidate+4}) p[j]=branch(8,finish-j-1);
    for (U j:{candidate+12,next+4}) p[j]=branch(8,restore-j-1);
    auto state=State();
    state.vgprs=32;
    const auto off=CompileFragment(p,state);
    assert(off && off.root_bound && !off.root_bound->nonempty_alias && !off.bindings[1].root_alias);
    state.prove_root_alias=true;
    const auto f=CompileFragment(p,state);
    const auto a=air::Build(p,state);
    assert(f && a && a.entries.size()==1 && off.msl==f.msl);
    for (const auto* info:{static_cast<const FragmentInfo*>(&f),static_cast<const FragmentInfo*>(&a.entries[0])}) {
        assert(info->bindings.size()==2 && info->bindings[1].root_alias);
        assert(info->root_bound && info->root_bound->nonempty_alias);
    }
    assert(!f.root_bound->empty_pair_safe);
    // R261: the failed scalar comparison clears the same loop mask that
    // is restored before the exit. Both exits skip the candidate move.
    auto empty=p;
    empty[guard+3]=scalar(15,10,10,106);
    empty.insert(empty.begin()+candidate,{0xbefe040au,cmp(214,131,6)});
    empty[entry]=branch(8,candidate+4-entry-1);
    empty[candidate+2]=branch(8,1);
    const auto safe=CompileFragment(empty,state);
    assert(safe && safe.root_bound && safe.root_bound->empty_pair_safe && safe.bindings[1].root_alias);
    const auto air_safe=air::Build(empty,state);
    assert(air_safe && air_safe.entries[0].root_bound->empty_pair_safe);
    for (auto [pos,word] : {std::pair{candidate,0xbefe0406u},
                           std::pair{guard+3,scalar(15,6,6,106)},
                           std::pair{candidate+2,branch(8,0)}}) {
        auto bad=empty;
        bad[pos]=word;
        const auto result=CompileFragment(bad,state);
        assert(!result.root_bound || !result.root_bound->empty_pair_safe);
    }
    const auto variant=[&](const Code& code,bool valid) {
        const auto result=CompileFragment(code,state);
        assert(result && result.root_bound && result.bindings.size()==2);
        assert(result.root_bound->nonempty_alias==valid && result.bindings[1].root_alias==valid);
        if (valid) {
            const auto lib=air::Build(code,state);
            assert(lib && lib.entries.size()==1 && lib.entries[0].bindings[1].root_alias);
        }
    };
    // The compact compare-and-mask encoding performs the sentinel
    // exclusion without an intervening AND_SAVEEXEC. Preserve both
    // lanes of EXEC and the identity of the lane-selected candidate.
    auto fused=p;
    fused[candidate+2]=cmp(149,193,5);
    fused[candidate+3]=nop;
    variant(fused,true);
    auto fused_empty=empty;
    fused_empty[candidate+4]=cmp(149,193,5);
    fused_empty[candidate+5]=nop;
    variant(fused_empty,true);
    assert(CompileFragment(fused_empty,state).root_bound->empty_pair_safe);
    for (auto word : {cmp(133,193,5),cmp(146,193,5),cmp(149,194,5),cmp(149,193,6)}) {
        auto bad=fused;
        bad[candidate+2]=word;
        variant(bad,false);
    }
    fused[candidate+3]=0xbefe0406u;
    variant(fused,false);
    // The final EXECZ diamond can reuse selected before the candidate
    // replaces it. The skipped path still carries the original sentinel.
    auto scratch=empty;
    scratch.insert(scratch.begin()+candidate+3,{vector(8,5,129,6),nop,vector(3,5,128,5)});
    scratch[entry]=branch(8,candidate+7-entry-1);
    scratch[candidate+2]=branch(8,4);
    variant(scratch,true);
    assert(CompileFragment(scratch,state).root_bound->empty_pair_safe);
    scratch[candidate+4]=0xbefe0406u;           // a different lane mask may survive
    variant(scratch,false);
    scratch[candidate+4]=branch(8,2);           // bypass the final assignment
    variant(scratch,false);
    scratch[candidate+4]=nop;
    scratch[0]=mov(5,194);                    // skipped path no longer a sentinel
    variant(scratch,false);

    // A late scalar load cannot replace the initial zero after the move,
    // even when it has retired by the time of the first comparison.
    auto pending=p;
    pending.insert(pending.begin()+entry+1,load(2,256,0));
    pending.insert(pending.begin()+entry+4,wait);
    pending[entry]=branch(8,finish+2-entry-1);
    variant(pending,false);
    // A scalar join masks the sentinel in the IR. Both incoming paths
    // preserve entry EXEC, unless one of them changes the mask.
    auto joined=p;
    joined.insert(joined.begin(),{0xbefe0a7eu,scalar(2,3,128,128),branch(4,1),nop});
    variant(joined,true);
    joined[3]=0xbefe0480u;
    variant(joined,false);
    joined[3]=nop;
    joined[2]=branch(4,2);                  // skips the sentinel itself
    variant(joined,false);
    // The lanes skipped during unrelated material arithmetic rejoin
    // before restoring EXEC. An unknown source or write to either saved
    // half must invalidate the sentinel proof, as must a pending SMRD.
    auto balanced=p;
    balanced.insert(balanced.begin(),{0xbefe0a7eu,nop,0xbe90246au,branch(8,1),
                                      mov(6,129),nop,0xbefe0410u});
    variant(balanced,true);
    balanced[6]=0xbefe0412u;
    variant(balanced,false);
    balanced[6]=0xbefe0410u;
    for (U r:{16,17}) {
        balanced[4]=move_s(r,128);
        variant(balanced,false);
        balanced[4]=mov(6,129);
        balanced[1]=load(r,256,0);
        variant(balanced,false);
        balanced[1]=nop;
    }
    balanced[3]=branch(8,3);
    variant(balanced,false);

    // A material loop saves full EXEC before its first narrowing compare.
    // Even when the first iteration exits cleanly, a write on the backedge
    // must invalidate the save for all subsequent exits.
    auto loop=p;
    loop.insert(loop.begin(),{0xbefe0a7eu,0xbe90047eu,cmp(149,128,6),branch(8,2),
                              nop,branch(2,-4),0xbefe0410u});
    variant(loop,true);
    for (U r:{16,17}) {
        loop[4]=move_s(r,128);
        variant(loop,false);
        loop[4]=load(r,256,0);
        variant(loop,false);
    }
    loop[4]=nop;
    loop[1]=0xbe900412u; // not a save of entry EXEC
    variant(loop,false);

    // One path skips both masks. The other enters a nested lane branch
    // and restores the outer pair after the inner one has rejoined.
    auto nested=p;
    nested.insert(nested.begin(),{0xbefe0a7eu,scalar(2,3,128,128),branch(4,8),nop,
        0xbe90246au,branch(8,4),0xbe92246au,branch(8,1),mov(6,129),0xbefe0412u,0xbefe0410u});
    variant(nested,true);
    for (U r:{16,17}) {
        nested[8]=move_s(r,128);
        variant(nested,false);
        nested[8]=mov(6,129);
    }
    nested[10]=0xbefe0412u;                 // restored the inner, narrowed mask
    variant(nested,false);
    nested[10]=0xbefe0410u;
    nested[5]=branch(8,5);                  // missed the outer restore
    variant(nested,false);
    auto delayed=p;
    delayed.insert(delayed.begin(),{0xbefe0a7eu,scalar(2,3,128,128),load(16,256,0),
        branch(4,1),wait,0xbe90246au,branch(8,1),mov(6,129),0xbefe0410u});
    variant(delayed,false);                 // a scalar path can bypass the wait
    delayed[3]=nop;
    variant(delayed,true);

    // V_CMP_NE_I32_e64 writes s[28:29]. Keep both halves live until
    // S_AND_SAVEEXEC and require the same source as the narrow form.
    auto wide=p;
    wide[candidate+2]=0xd0000000u|(133u<<17)|28u;
    wide.insert(wide.begin()+candidate+3,{193u|(261u<<9),nop});
    wide[candidate+5]=0xbe86241cu;
    for (U j:{entry,candidate}) wide[j]=branch(8,finish+2-j-1);
    variant(wide,true);
    wide[candidate+4]=move_s(29,128);
    variant(wide,false);
    wide[candidate+4]=move_s(28,128);
    variant(wide,false);
    wide[candidate+4]=nop;
    wide[candidate+3]=193u|(263u<<9);
    variant(wide,false);
    // An unrelated value in B must be overwritten before any exit.
    auto alu=p;
    alu[update-1]=vector(0,8,264,5);
    variant(alu,true);                     // B is overwritten by the proved A
    alu[update]=vector(0,8,264,5);
    variant(alu,false);                    // B is still a floating-point sum
    alu[update]=p[update];
    alu[update+1]=vector(0,8,264,5);
    variant(alu,false);                    // the sum follows the final assignment
    alu[update+1]=p[update+1];
    alu[update-1]=vector(0,9,265,5);
    variant(alu,false);                    // the scratch register clobbers A
    auto temporary=p;
    temporary[update-1]=mov(8,3);
    variant(temporary,true);
    temporary[update]=mov(8,3);
    variant(temporary,false);
    temporary[update]=p[update];
    temporary[update+1]=mov(8,3);
    variant(temporary,false);
    const auto reject=[&](U pos,U word) {
        auto damaged=p;
        damaged.at(pos)=word;
        const auto result=CompileFragment(damaged,state);
        if (result) {
            assert(!result.root_bound || !result.root_bound->nonempty_alias);
            for (const auto& b:result.bindings) assert(!b.root_alias);
        }
    };
    reject(0,mov(5,194));                         // unknown initial row
    reject(entry+1,mov(6,129));                   // first iteration can be skipped
    reject(entry+2,move_s(2,129));                // nonzero first index
    reject(entry+4,0xbefe0406u);                  // restore another mask
    reject(entry+5,cmp(212,128,6));               // strict instead of inclusive
    reject(candidate-3,mov(7,3));                 // unrelated scalar
    reject(candidate+1,mov(5,262));               // wrong candidate
    reject(candidate+2,cmp(130,193,5));           // reversed sentinel condition
    reject(candidate+5,move_s(8,2));              // different table
    reject(candidate+10,mov(8,193));              // invalid default row
    reject(next,vector(34,9,129,6));              // successor of unrelated value
    reject(next+1,scalar(2,5,4,129));             // count + 1
    reject(next+2,vector(18,8,5,9));              // max instead of min
    reject(next+3,cmp(214,4,9));                  // permits equality
    reject(next+3,cmp(212,5,9));                  // wrong count source
    reject(next+5,vector(26,4,133,9));            // wrong stride
    reject(next+8,p[next+6]);                     // duplicate field in first row
    reject(update,mov(8,262));                    // unrelated replacement
    reject(restore,0xbefe0406u);                  // lost mask
    reject(restore+1,vector(26,4,134,9));         // unchecked final successor
    reject(restore+2,0xe0381040u);                // outside final row
    reject(restore+4,p[restore+2]);               // duplicate final field
    reject(restore+5,p[restore+5]^1u);            // changed address
}

void Test() {
    const auto c = Sample(), v = Sample(true);
    Validate(c, true, __LINE__);
    Validate(v, true, __LINE__);
    const auto reject = [](Code code, Pos pos, U value, int line) {
        code[pos] = value;
        Validate(code, false, line);
    };
#define REJECT(code, pos, value) reject(code, pos, value, __LINE__)
    REJECT(c, Entry, load(4, 256 + 12, 0)); // outstanding count register alias
    for (auto reg : {2u, 8u, 9u}) {
        auto pending = c;
        pending.insert(pending.begin() + Save, load(reg, 256 + 12, 0));
        Validate(pending, false, __LINE__);
        pending.insert(pending.begin() + Save + 1, wait);
        Validate(pending, true, __LINE__);
    }
    // Scheduled row loads: prepare the last two offsets together, retire
    // earlier reads and consume their data before reusing the destinations.
    auto scheduled = v;
    scheduled.erase(scheduled.begin()+Add2, scheduled.begin()+Drain);
    scheduled.insert(scheduled.begin()+Add2, {
        scalar(2, 10, 8, 160), scalar(2, 8, 8, 176), wait, mov(6, 12),
        load(12, 10), mov(7, 16), load(16, 8)});
    scheduled[Skip] = branch(8, Export + 3 - Skip - 1);
    Validate(scheduled, true, __LINE__);
    for (U bad : {scalar(2, 10, 8, 144), scalar(2, 8, 8, 144),
                  load(10, 256 + 12, 0), branch(8, 1)}) {
        auto unsafe = scheduled;
        unsafe[Add2+3] = bad;
        Validate(unsafe, false, __LINE__);
    }
    auto alias = c;
    alias[Add1] = scalar(2, 12, 8, 144);
    alias[Read1] = load(16, 12);
    Validate(alias, false, __LINE__); // earlier row load still writing the offset
    REJECT(c, Retire, nop);
    REJECT(c, Retire, wait | 256);
    REJECT(c, Count, read_count | (1u << 9)); // count comes from a different root
    REJECT(c, Cmp, compare ^ (1u << 16));
    REJECT(c, Cmp, compare ^ 1u);
    REJECT(c, Select, scalar(11, 106, 128, 126));
    REJECT(c, Merge, scalar(17, 106, 106, 126));
    REJECT(c, SaveMask, scalar(15, 2, 2, 106));
    REJECT(c, SetExec, scalar(17, 126, 126, 106));
    REJECT(c, Skip, branch(9, Export - Skip - 1));
    REJECT(c, Shift, scalar(30, 8, 3, 134));
    REJECT(c, Shift, scalar(30, 8, 2, 133));
    REJECT(c, Add1, scalar(2, 9, 8, 145));
    REJECT(c, Add2, scalar(2, 9, 8, 161));
    REJECT(c, Add3, scalar(2, 8, 8, 177));
    REJECT(c, Read1, load(16, 8));
    REJECT(c, Read0, load(8, 8));
    REJECT(c, Entry, branch(8, Merge - 1));
    REJECT(c, Entry, branch(8, Retire - 1));
    REJECT(v, Merge, mov(6, 3));
    REJECT(v, SaveMask, mov(6, 3));
    REJECT(v, SetExec, vector_compare ^ (1u << 17));
    REJECT(v, SetExec, vector_compare ^ (2u << 17));
    REJECT(v, SetExec, vector_compare ^ 1u);
    auto extra = c;
    extra.insert(extra.begin() + Export, {load(12, 2), wait});
    Validate(extra, false, __LINE__);
    auto stale = c;
    stale[Save] = 0xbe840380u; // count replaced before the compare
    Validate(stale, false, __LINE__);
    const RootBound narrow{0, 0, 0, 64, 32};
    assert(narrow.Fits(3, 160) && !narrow.Fits(3, 159));
    assert(HasBoundedRoots(FragmentInfo{}));
}
} // namespace

int main() {
    Test();
    CheckAlias();
    CheckPair();
    std::puts("Direct dynamic root guards and count boundaries passed");
}
