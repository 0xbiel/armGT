#pragma once
#include "metal_direct_surface.h"

#include <armgt/direct/quad.hpp>
#include <bitset>

// The packed mesh ABIs have independent position and corner indices. They
// share a four-lane subdivision kernel, but neither the LS row nor its
// corner table is interchangeable with the compact indexed surface.
namespace armgt::metal::surface {
using Mesh = direct::IndexedMesh;

inline bool MeshLocal(const Mesh& m, Words ls, Words fetch, Words controls, Words hs = {}) {
    if (ls.size() != 11 || fetch.size() != 10 || controls.size() != 2) return false;
    const bool narrow = m.local_stride == 24;
    // A narrow output may consume ZW from a four-component local fetch.
    const bool pair = narrow && !Mesh::LocalZW(m.config,hs);
    if (controls[0] != (pair ? 0x2005f22cu : 0x20077facu) || controls[1] != 0x2006f3ac) return false;
    const auto at = [](Words code, U pc, F kind, U opcode, U fields, U mask, U high = 0) {
        const auto i = direct::Decode(code, pc);
        return i && i->format == kind && i->opcode == opcode && (i->lo & mask) == fields && i->hi == high;
    };
    // A float[2 or 4], a float3 and the pre-fetch vertex ID, in that order.
    return at(ls,0,F::Sop1,3,107 << 16 | 255,0x7f00ff,10) && at(ls,2,F::Sop1,33,0,0x7f00ff) &&
           at(ls,3,F::Vop2,narrow ? 11 : 26,1 << 17 | 1 << 9 | (narrow ? 152 : 133),0x1ffffff) &&
           at(ls,4,F::Vop1,1,11 << 17 | 256,0x1fe01ff) &&
           at(ls,5,F::Sop2,36,124 << 16 | 144 << 8 | 129,0x7fffff) &&
           at(ls,6,F::Ds,78,1 << 8,0x3ffff,(narrow ? 8u : 6u) << 16 | (narrow && !pair ? 6 : 4) << 8 | 1) &&
           at(ls,8,F::Ds,narrow ? 77 : 78,narrow ? 16 : 0x302,0x3ffff,
              narrow ? (10 << 8 | 1) : (10 << 16 | 8 << 8 | 1)) &&
           at(ls,10,F::Sopp,1,0,65535) &&
           at(fetch,0,F::Smrd,2,4 << 15 | 3 << 8,0x3fffff) && at(fetch,1,F::Sopp,12,127,65535) &&
           at(fetch,2,F::Mubuf,pair ? 1 : 3,1 << 13,0x3ffff,128u << 24 | 1 << 16 | 4 << 8) &&
           at(fetch,4,F::Smrd,2,4 << 15 | 3 << 8 | 4,0x3fffff) && at(fetch,5,F::Sopp,12,127,65535) &&
           at(fetch,6,F::Mubuf,2,1 << 13,0x3ffff,128u << 24 | 1 << 16 | 8 << 8) &&
           at(fetch,8,F::Sopp,12,0,65535) && at(fetch,9,F::Sop1,32,0,0x7f00ff);
}

class MeshHull {
    struct Shape {
        U lane, patch, block, output, spill, vgprs, block_pc;
        U loop, resume, skip, join, row_address, barrier, active, visible, finish;
        bool short_row = false;
        static std::optional<Shape> Find(const Mesh& mesh, Words hs) {
            const auto words=hs.size();
            if (mesh.Eight() && words==1276)
                return Shape{12,20,21,40,19,56,516,54,104,0xffff,0xffff,574,841,862,953,1249};
            if (mesh.config == 0x1140a && mesh.Extra() && words == 1264)
                return Shape{17,40,55,58,41,72,675,64,127,175,221,677,838,859,951,1237};
            if (mesh.config == 0x1100a && words == 1257)
                return Shape{21,19,22,55,20,68,613,64,127,175,221,616,821,842,934,1230};
            if (mesh.config == 0x1100a && words == 1275)
                return Shape{21,19,22,55,20,68,613,64,127,175,221,616,839,860,952,1248};
            if (mesh.config == 0x11609 && words == 1255)
                return Shape{21,19,24,55,20,68,662,64,127,175,221,664,819,840,932,1228};
            if (mesh.config == 0x11809 && mesh.Extra() && words == 1270)
                return Shape{21,19,22,55,20,72,663,64,127,175,221,665,834,855,947,1243};
            if (mesh.config == 0x1120a && words == 1256)
                return Shape{13,19,21,52,20,72,658,64,127,175,221,660,820,841,933,1229};
            if (mesh.config == 0x1120a && words == 1257 && hs[13]==0xd290000d)
                return Shape{13,19,21,52,20,72,659,64,127,175,221,661,821,842,934,1230};
            if ((mesh.config==0x1120a || mesh.config==0x1140a || mesh.config==0x11609) && mesh.Extra() && words==1257)
                return Shape{23,21,25,57,22,72,657,64,127,175,221,659,821,842,934,1230};
            const auto packed = Mesh::Packed(mesh.config);
            if (packed && words != packed->hull_words) return {};
            if ((packed || mesh.config == 0x1100d || mesh.config == 0x1120d || mesh.config == 0x1140c || mesh.config == 0x1160b) && words == 1223)
                return Shape{15,19,21,11,20,64,43,77,125,614,659,740,788,809,900,1196,true};
            if (mesh.config == 0x1140c && words == 1244)
                return Shape{15,19,21,6,20,64,45,79,127,617,662,750,809,830,921,1217,true};
            if ((packed || mesh.config == 0x1120d || mesh.config == 0x1130d || mesh.config == 0x1160b || Mesh::Packed20(mesh.config)) && words == 1229)
                return Shape{15,19,21,8,20,60,43,77,125,614,659,746,794,815,906,1202};
            if (mesh.config == 0x1120d && words == 1248)
                return Shape{15,19,21,48,20,60,45,79,127,617,662,708,813,834,925,1221};
            if (mesh.config == 0x1140a && words == 1267)
                return Shape{25,22,24,10,23,76,43,86,147,639,688,773,831,852,944,1240};
            if ((mesh.config == 0x1100b || mesh.config == 0x1160a || mesh.config == 0x11809) && words == 1282)
                return Shape{25,22,24,5,23,76,45,88,149,639,685,775,846,867,959,1255};
            if (mesh.config == 0x11809 && words == 1283)
                return Shape{22,19,21,5,20,72,45,88,149,641,690,778,847,868,960,1256};
            return {};
        }
    };
    const Mesh& mesh;
    CommonTable params{};
    Shape q{};
    Text body;
    std::array<int, 128> table{};
    std::bitset<18> saved;
    std::bitset<64> row;
    static constexpr U none = 0xffff;
    DepthSampler sampler;
    U reads{}, stores{}, step{}, control{}, width{};
    bool in_loop{}, synchronized{}, lane_zero{}, active{}, visible{}, tail_tangent{};

    bool eight() const { return mesh.Eight(); }
    U lanePc() const { return eight() ? 15 : extra() ? 13 : mesh.local_stride==24 ? 29 : 25; }
    bool extra() const {return mesh.Extra();}
    bool extra20() const { return extra() && q.block_pc==675; }
    bool wideControl() const { return extra() && q.lane == 21; }
    U blockSeed() const { return mesh.points == 16 ? 2 : mesh.points == 22 ? 55 : 7; }
    U seedPc() const { return mesh.points == 16 ? 592 : mesh.points == 22 ? 659 : 658; }
    bool trim() const {return extra() && params.auxiliary!=0u;}
    U expectedReads() const {return trim()?1023u:extra()?511u:255u;}
    bool Dest(U reg, U pc) const {
        if (reg >= q.vgprs || reg == q.spill) return false;
        if (reg == q.lane && pc <= q.barrier + 1) return pc == lanePc();
        if (reg == q.patch && pc <= q.finish + 4) return pc == lanePc()+2;
        if (eight()) {
            if (reg==q.output && pc<q.barrier) return pc==23 || pc==q.row_address;
            if (reg==q.block && pc>=q.block_pc && pc<q.finish) return pc==q.block_pc;
            if (reg==5 && pc>=506 && pc<=516) return pc==506;
        } else if (extra20()) {
            if (reg==51 && pc<=149) return pc==24;
            if (reg==55 && pc>=657 && pc<=994) return pc==657 || pc==675;
        } else if (wideControl()) {
            if (reg == 16 && pc <= 155) return pc == 24;
            if (reg == blockSeed() && pc >= seedPc() && pc <= q.block_pc) return pc == seedPc();
            if (reg == q.block && pc >= q.block_pc && pc < q.finish) return pc == q.block_pc;
        } else if (trim()) {
            if (reg==21 && pc<=155)return pc==24;
            if (reg==21 && pc>=q.block_pc && pc<q.finish)return pc==q.block_pc;
            if (reg==58 && pc>=q.block_pc-10 && pc<=q.block_pc)return pc==q.block_pc-10;
        } else if(extra()){
            if (reg==16 && pc<=155)return pc==24;
            if (reg==25 && pc>=653 && pc<q.finish)return pc==653 || pc==657;
        }else if (reg == q.block && pc < q.finish) return pc == q.block_pc;
        return reg != q.output || pc <= q.row_address || pc >= q.barrier;
    }

    bool Address(const Op& i, const direct::VectorOp& v) const {
        const auto role = [&](U op, U dst, U a, U b, U c) {
            return i.format == F::Vop3 && i.opcode == op && v.dst == dst + 256 &&
                   v.src[0] == a && v.src[1] == b && v.src[2] == c &&
                   !(i.lo & 0x7f00u) && !(i.hi & 0xf8000000u);
        };
        const U lane_pc = lanePc();
        if (i.pc == 2) return role(349,0,6,128,256);
        if (i.pc == lane_pc) return role(328,q.lane,257,136,133);
        if (i.pc == lane_pc + 2) return role(328,q.patch,257,128,136);
        if (eight()) {
            if (i.pc==23) return role(363,40,106,276,0);
            if (i.pc==506) return i.format==F::Vop1 && i.opcode==1 && v.dst==261 && v.src[0]==6;
            if (i.pc==516) return role(323,21,14,276,261);
            if (i.pc==574) return role(323,40,268,106,277);
            return true;
        }
        if (wideControl()) {
            const bool small=mesh.points==16;
            if (i.pc==24) return role(363,16,106,256+q.patch,0);
            if (i.pc==seedPc()) return i.format==F::Vop1 && i.opcode==1 &&
                v.dst==blockSeed()+256 && v.src[0]==(small?67:106);
            if (i.pc==q.block_pc) return role(323,q.block,small?32:107,256+q.patch,256+blockSeed());
            if (i.pc==q.row_address) return role(323,q.output,256+q.lane,small?32:106,256+q.block);
            return true;
        }
        if (extra20()) {
            const bool a=extra20();
            if(i.pc==24) return role(363,a?51:16,106,256+q.patch,0);
            if(i.pc==(a?657:658)) return i.format==F::Vop1 && i.opcode==1 && v.dst==(a?311:263) && v.src[0]==106;
            if(i.pc==q.block_pc) return role(323,q.block,107,256+q.patch,a?311:263);
            if(i.pc==q.row_address) return role(323,q.output,256+q.lane,106,256+q.block);
            return true;
        }
        if(trim()) {
            if(i.pc==24) return role(363,21,106,275,0);
            if(i.pc==q.block_pc-10) return i.format==F::Vop1&&i.opcode==1&&v.dst==314&&v.src[0]==106;
            if(i.pc==q.block_pc) return role(323,21,107,275,314);
            if(i.pc==q.row_address) return role(323,52,269,106,277);
            if(i.pc==q.block_pc+115) return role(328,6,267,143,131);
            return true;
        }
        if(extra()){
            if(i.pc==24)return role(363,16,106,277,0);
            if(i.pc==653)return i.format==F::Vop1&&i.opcode==1&&v.dst==281&&v.src[0]==106;
            if(i.pc==657)return role(323,25,107,277,281);
            if(i.pc==659)return role(323,57,279,106,281);
            return true;
        }
        if (i.pc + 3 == q.block_pc) return i.format == F::Vop1 && i.opcode == 1 && v.dst == 256 && v.src[0] == 106;
        if (i.pc == q.block_pc) return role(323,q.block,14,q.patch+256,256);
        if (i.pc == q.row_address) return role(323,q.output,q.lane+256,106,q.block+256);
        return true;
    }

    bool Vector(const Op& i) {
        const auto v = direct::DecodeVector(i);
        if (!v || !Address(i, *v)) return false;
        const auto& a = v->src;
        using Form = direct::VectorForm;
        if (v->form == Form::WriteLane || v->form == Form::ReadLane) {
            // The guest uses a single VGPR as a bank of uniform spills.
            // A spilled wave predicate is kept per invocation, not broadcast.
            if (a[1] < 128 || a[1] >= 128 + saved.size()) return false;
            const U idx = a[1] - 128;
            if (v->form == Form::WriteLane) {
                if (v->dst != q.spill + 256 || (a[0] != 6 && a[0] != 7 && a[0] != 15)) return false;
                body += Reg('b',idx) + "=" + S(a[0]) + ";\n";
                saved.set(idx);
            } else {
                if (!saved[idx] || a[0] != q.spill + 256 || v->dst >= 104) return false;
                table[v->dst] = -1;
                body += S(v->dst) + "=" + Reg('b',idx) + ";\n";
            }
            return true;
        }
        if (v->form != Form::Normal || (v->dst != none && (v->dst < 256 || !Dest(v->dst-256,i.pc))) ||
            (v->mask_dst != none && v->mask_dst >= 126) || (v->mask_src != none && v->mask_src >= 126))
            return false;
        std::array<Text,3> input;
        for (U k=0; k<v->count; ++k) {
            if (a[k] == q.spill + 256 || a[k] >= q.vgprs + 256) return false;
            input[k] = a[k] >= 256 ? V(a[k]-256) : Selector(a[k], i.hi);
            if (input[k].empty()) return false;
        }
        const auto mask = v->mask_src == none ? Text{} : "(" + S(v->mask_src) + "!=0u)";
        const auto expr = direct::EmitVector(i,input,mask);
        if (expr.value.empty() != (v->dst == none) || expr.mask.empty() != (v->mask_dst == none)) return false;
        body += "{";
        if (v->dst != none) body += "uint x=" + expr.value + ";";
        if (v->mask_dst != none) body += "bool y=" + expr.mask + ";";
        if (v->dst != none) body += V(v->dst-256) + "=x;";
        if (v->mask_dst != none) {
            table[v->mask_dst] = table[v->mask_dst+1] = -1;
            body += S(v->mask_dst) + "=uint(y);";
        }
        body += "}\n";
        if (v->writes_exec) {
            if (v->mask_dst != 106) return false;
            if (i.pc+1 == q.resume && in_loop && i.opcode == 149 && a[0] == 129 &&
                a[1] == (eight()?297:trim()||extra20()?309:extra()?274:mesh.local_stride == 24 ? 269 : 271))
                body += "if(!s[106])break;\n";
            else if (i.pc == q.barrier+1 && synchronized && i.opcode == 212 && a[0] == 129 && a[1] == 256+q.lane)
                lane_zero = true;
            else if (i.pc+1 == q.visible && active && i.opcode == 30 && a[0] == 242 && a[1] == 260)
                visible = true;
            else return false;
            ++control;
        }
        return true;
    }

    bool Scalar(const Op& i) {
        const U x=i.lo & 255, y=i.lo >> 8 & 255, dst=i.lo >> 16 & 127;
        const U op=i.opcode;
        const auto a=Selector(x,i.hi), b=Selector(y,i.hi);
        if (i.format == F::Sopc) {
            if (a.empty() || b.empty()) return false;
            if (op == 7) body += "cc=" + a + "!=" + b + ";\n";
            else if (op == 13) body += "cc=((" + a + ">>(" + b + "&31u))&1u)!=0u;\n";
            else return false;
            return true;
        }
        table[dst] = -1;
        if (i.format == F::Sopk) {
            if (op) return false;
            body += S(dst) + "=" + Number(U(std::int16_t(i.lo))) + ";\n";
            return true;
        }
        if (a.empty()) return false;
        if (i.format == F::Sop1) {
            if (op == 3) {
                body += S(dst) + "=" + a + ";\n";
                return true;
            }
            // No wave state escapes these structured control regions.
            return (op==4 && ((dst==((extra()||eight())?8:80) && x==126 && i.pc+6==q.loop) ||
                             (dst==126 && x==((extra()||eight())?8:80) && i.pc==q.resume+(eight()?3:extra()?4:1)) ||
                             (dst==126 && x==2 && i.pc==q.finish+3))) ||
                   (op==36 && dst==2 && x==106 && i.pc+1==q.active);
        }
        if (b.empty()) return false;
        Text value;
        switch (op) {
        case 2:
            // S_ADD_I32. Compute both values before overwriting a source.
            body += "{uint sum=" + a + "+" + b + ";cc=((" + a + "^sum)&(" + b +
                    "^sum)&0x80000000u)!=0u;" + S(dst) + "=sum;}\n";
            return true;
        case 10: value = "cc?" + a + ":" + b; break;
        case 11:
            if (x != 126 || y != 128 || dst != 106) return false;
            value = "uint(cc)";
            break;
        case 14: case 15: value = a + "&" + b; break;
        case 17: value = a + "|" + b; break;
        case 30:
            value = a + "<<(" + b + "&31u)";
            break;
        case 36:
            value = "((1u<<(" + a + "&31u))-1u)<<(" + b + "&31u)";
            break;
        case 38: value = a + "*" + b; break;
        case 39:
            if (y != 255 || (i.hi >> 16)>31) return false;
            value = "(" + a + ">>" + Number(i.hi&31) + ")&" + Number((1u << (i.hi>>16))-1);
            break;
        default: return false;
        }
        body += S(dst) + "=" + value + ";\n";
        if (op==14 || op==15 || op==17 || op==30 || op==39)
            body += "cc=" + S(dst) + "!=0u;\n";
        return true;
    }

    bool Uniform(const Op& i) {
        const U op=i.opcode, dst=i.lo>>15&127, base=i.lo>>8&126;
        const U off=(i.lo&256)?i.lo&255:(i.lo&255)==255 ? i.hi : ~0u;
        const U layout_pc=extra()?9:mesh.local_stride==24 ? 12 : 10;
        if (op==8 && base==20 && ((i.pc==layout_pc && dst==((extra()||eight())?6:10) && off==0) ||
                                  (i.pc==layout_pc+1 && dst==((extra()||eight())?10:6) && off==2))) {
            body += S(dst) + "=" + Number(off ? mesh.capacity : mesh.local_stride) + ";\n";
            return true;
        }
        // An unindexed S_BUFFER_LOAD_DWORDX16 supplies the entire
        // transform on this variant. It does not use the MUBUF path.
        if (eight() && i.pc==590) {
            if (op!=12 || dst!=32 || base!=76 || off) return false;
            for (U j=0;j<4;++j) if (table[76+j]!=int(512+params.matrices+j)) return false;
            for (U j=0;j<16;++j) {
                table[dst+j]=-1;
                body+=S(dst+j)+"=d[d[4]+"+Number(j)+"];\n";
            }
            reads|=4;
            return true;
        }
        if (op > 4 || dst+(1u<<op) > 104 || off > Input::draw-Input::common-(1u<<op)) return false;
        for (U j=0; j<(1u<<op); ++j) {
            const U idx=off+j;
            auto& tag=table[dst+j];
            tag=-1;
            if (base==2 && tail_tangent && idx>=12) {
                if (idx<16 || idx>=24) return false;
                tag=int(idx-4);
            } else if (base==2 && idx<(extra()?24:20)) tag=int(idx);
            else if (base==0 && params.Descriptor(idx)) {
                tag=int(idx+512);
                if (idx==params.pyramid+2) body += S(dst+j) + "=d[" + Number(Input::common+idx) + "];\n";
            } else if ((base==0 && params.Uniform(idx)) ||
                       (base==4 && (idx==0 || (idx>=20 && idx<52)))) {
                body += S(dst+j) + "=d[" + Number((base?Input::draw:Input::common)+idx) + "];\n";
            } else return false;
        }
        return true;
    }

    bool Buffer(const Op& i) {
        const U op=i.opcode, reg=(i.hi>>16&31)*4, addr=i.hi&255, dst=i.hi>>8&255, off=i.lo&4095;
        const int shape=table[reg];
        if (shape<0 || addr>=q.vgprs || dst>=q.vgprs || (i.hi&0x00e00000u)) return false;
        for (int j=1; j<4; ++j) if (table[reg+j]!=shape+j) return false;
        if (op==30 || op==29) {
            if (!lane_zero || shape!=512+36 || i.hi>>24!=13 || addr!=4 ||
                (i.lo&0x3f000)!=0x5000 || off!=(op==30?0u:16u) || dst!=(op==30?0u:extra20()?8u:9u)) return false;
            for (U j=0; j<(op==30?4u:2u); ++j)
                body += "factors[6*pid+" + Number(off/4+j) + "]=half(as_type<float>(" + V(dst+j) + "));\n";
            stores |= op==30 ? 1 : 2;
            return true;
        }
        if (i.hi>>24!=128 || (i.lo&0x3f000)!=0x2000 || synchronized) return false;
        const U count=op<=3 ? op+1 : op==14 ? 4 : op==13 ? 2 : op==12 ? 1 : 0;
        if (!count) return false;
        for (U j=0;j<count;++j) if (!Dest(dst+j,i.pc)) return false;
        if (shape==(extra()?20:16) && op==1 && !off && dst==3 && !addr) {
            body += "{uint range=d[d[2]+pid];v[3]=range&65535u;v[4]=range>>16;}\n";
            reads |= 1;
            return true;
        }
        // Freeze addresses before writing any destination: some instructions
        // use the first result register as the index for the entire load.
        body += "{uint ix=" + V(addr) + ";";
        if(trim() && shape==int(512+params.auxiliary)) {
            if(i.pc!=q.block_pc+117 || op!=12 || addr!=6 || dst!=18 || off || in_loop) return false;
            body+="v[18]=ix<8u?d["+Number(Input::aux)+"+ix]:0u;";
            reads|=512;
        }else if (shape==int(512+params.weights) || shape==int(512+params.matrices)) {
            const bool weight=shape==int(512+params.weights);
            if (weight!=in_loop || !((op==14 && !off) || (op==13 && off==16) ||
                                      (!weight && op==12 && off==20))) return false;
            for (U j=0;j<count;++j)
                body += V(dst+j) + "=ix<d[" + Number(weight?7:8) + "]?d[d[" +
                        Number(weight?3:4) + "]+" + Number(weight?6:8) + "*ix+" + Number(off/4+j) + "]:0u;";
            reads |= weight ? 2 : 4;
        } else {
            if (shape>(extra()?16:12) || (shape&3) || off || in_loop) return false;
            constexpr U slots[]{0,1,3,4,5}, components[]{1,3,1,4,4};
            const U col=U(shape)/4;
            if (op+1!=(eight() && col ? 4 : components[col])) return false;
            body += "uint at=d[1]+"+Number(mesh.AttributeWords())+"*ix+" + Number(slots[col]) + ";";
            for (U j=0;j<count;++j) {
                Text expr;
                if (!col) expr="as_type<uint>(float(d[at]&255u)/255.0f)";
                else if (col==1) expr="as_type<uint>(float(as_type<half2>(d[at+"+
                                      Number(j/2)+"])["+Number(j&1)+"]))";
                else if (col==2 && !eight()) expr="d[at]";
                else expr="as_type<uint>(max(-1.0f,float(as_type<char4>(d[at])["+Number(j)+"])/127.0f))";
                body += V(dst+j)+"=ix<d[10]?"+expr+":0u;";
            }
            reads |= col==4 ? 256u : (8u<<col);
        }
        body += "}\n";
        return true;
    }

    bool Shared(const Op& i) {
        const U op=i.opcode, base=i.hi&255, x=i.hi>>8&255, y=i.hi>>16&255;
        const U dst=i.hi>>24, a=i.lo&255, b=i.lo>>8&255;
        if (i.lo&0x30000) return false;
        if ((op==14 || op==13) && !synchronized) {
            if (base!=q.output || i.pc<=q.row_address || x>=q.vgprs || y>=q.vgprs || dst) return false;
            const auto write = [&](U col, U src) {
                if (col>=width || row[col] || src==q.spill) return false;
                row.set(col);
                body += "groupData[W*lane+" + Number(col) + "]=" + V(src) + ";\n";
                return true;
            };
            if (op==13) return !y && !b && !(a&3) && write(a/4,x);
            return write(a,x) && write(b,y);
        }
        if (op==14 && lane_zero && base==5 && !dst) {
            // Only the six mirrored factors follow the control block.
            // The DS address proof forbids reading any of them.
            if (!a && b==4 && x==(extra20()?8u:9u) && y==x+1) stores |= 4;
            else if (a==8 && b==12 && !x && y==1) stores |= 8;
            else if (a==16 && b==20 && x==2 && y==3) stores |= 16;
            else return false;
            return true;
        }
        if (x || y || (op!=54 && op!=55) || !Dest(dst,i.pc) || (op==55 && !Dest(dst+1,i.pc)))
            return false;
        if (synchronized) {
            if (!lane_zero || op!=55 || base!=q.block || (extra20() && i.pc>994) || a>=4*width || b>=4*width ||
                !row[a%width] || !row[b%width]) return false;
            body += V(dst) + "=groupData[" + Number(a) + "];" +
                    V(dst+1) + "=groupData[" + Number(b) + "];\n";
            return true;
        }
        const bool control_point = extra20() ? (base==7 && (i.pc==149||i.pc==151)) :
                wideControl() ? (base==3 && (i.pc==153||i.pc==155)) :
                (base==6 && (i.pc==143||i.pc==155));
        const bool id=eight() && i.pc==567;
        if ((id ? base!=2 : extra() && i.pc>=143 ? !control_point : base!=0) ||
            (op==54 && (b || a!=mesh.local_stride-(id?4:8))) ||
            (op==55 && ((a&1) || b!=a+1 || 4*b>=mesh.local_stride))) return false;
        body += "{uint address="+V(base)+"-localPatch*" + Number(mesh.points * mesh.local_stride) + ";";
        const auto read=[&](U vg,U off) {
            body += V(vg) + "=point(d,pid,address," + Number(off) + ");";
        };
        read(dst,op==54 ? a : a*4);
        if (op==55) read(dst+1,b*4);
        body += "}\n";
        return true;
    }

    bool Image(const Op& i) {
        const U texture=(mesh.local_stride==24 && !eight()) ? 48 : 56;
        if (!active || !sampler.Consume(i, texture)) return false;
        for (U j=0; j<8; ++j) if (table[texture+j]!=int(512+params.pyramid+j)) return false;
        body += DepthSampler::read;
        reads |= 128;
        return true;
    }

    bool Branch(const Op& i, U end) {
        const U op=i.opcode, pc=i.pc, target=pc+1+std::int16_t(i.lo);
        if (op==12) return true;
        if (step==0 && pc==q.resume && op==9 && target==q.loop && in_loop && control==1) {
            body += "}\n";
            in_loop=false;
            if (eight()) ++step; // no optional matrix-load branch
        } else if (step==1 && pc==q.skip && op==6 && target==q.join) {
            body += "if(simd_any(s[106]!=0u)){\n";
        } else if (step==2 && pc==q.barrier && op==10) {
            // Only the trailing padding may be absent. Leave it unobservable:
            // check every HS read and every DS row read against this mask.
            const bool rows_match = q.short_row ? row.count()==41 : row.count()>=width-2 && row.count()<=width;
            if (!rows_match || row.to_ullong()!=((1ull<<row.count())-1))
                return false;
            body += "for(uint col=0;col<"+Number(U(row.count()))+
                    ";++col)rows[4*W*pid+W*lane+col]=groupData[W*lane+col];\n";
            body += "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
            synchronized=true;
        } else if (step==3 && pc==q.barrier+2 && op==8 && target==end && lane_zero && control==2) {
            body += "if(lane!=0)return;\n";
        } else if (step==4 && pc==q.active && op==8 && target==q.finish && lane_zero) {
            active=true;
            body += "if(s[106]){\n";
        } else if (step==5 && pc==q.visible && op==8 && target==q.finish && visible && control==3) {
            body += "if(s[106]){\n";
        } else if (step!=6 || pc!=end || op!=1 || stores!=31 || reads!=expectedReads()) return false;
        ++step;
        return true;
    }

    bool Lower(const Op& i, U end) {
        if (i.format != F::Mimg) sampler.Observe(i);
        switch (i.format) {
        case F::Vop1: case F::Vop2: case F::Vop3: case F::Vopc: return Vector(i);
        case F::Sop1: case F::Sop2: case F::Sopk: case F::Sopc: return Scalar(i);
        case F::Smrd: return Uniform(i);
        case F::Sopp: return Branch(i,end);
        case F::Ds: return Shared(i);
        case F::Mubuf: return Buffer(i);
        case F::Mimg: return Image(i);
        default: return false;
        }
    }

public:
    explicit MeshHull(const Mesh& layout):mesh(layout) {}

    Text Build(Words code, const direct::QuadAccess& domain, U& failure) {
        failure=0;
        const auto profile=Shape::Find(mesh,code);
        const auto roots=CommonTable::For(mesh.config,code);
        if (!profile || !roots || domain.words.empty()) return {};
        tail_tangent=Mesh::TailTangent(mesh.config,code);
        params=*roots;
        q=*profile;
        width=mesh.row_bytes/4;
        const bool narrow=mesh.local_stride==24;
        // A 16-control-point block uses shift-by-four instead of multiply.
        const U block_base=mesh.points==16 ? 0x8f6a846au : (0x936a806au | mesh.points<<8);
        const U block_step=mesh.points==16 ? 0x8f6b840au : (0x936b800au | mesh.points<<8);
        if(eight()) {
            if(code[22]!=0x8f6a8306 || code[474]!=0x936a0a06 || code[475]!=0x8f06836a ||
               code[515]!=0xb00e0300 || code[571]!=0xb06a00c0) return {};
        }else if(extra20()) {
            if(code[23]!=0x936a9406 || code[651]!=0x936a0a02 || code[654]!=0x936a946a ||
               code[655]!=0xb06b0380 || code[658]!=0xb06a00e0) return {};
        }else if (wideControl() && mesh.points==16) {
            if (code[23]!=0x8f6a8406 || code[567]!=0x936a0a06 || code[579]!=0x8f43846a ||
                code[600]!=0xb0200380 || code[615]!=0xb02000e0) return {};
        }else if (wideControl() && mesh.points==22) {
            if (code[23]!=0x936a9606 || code[657]!=0x936a0a06 || code[658]!=block_base ||
                code[660]!=0xb06a00e0 || code[661]!=0xb06b0380) return {};
        }else if (wideControl()) {
            if(code[23]!=0x936a9806 || code[646]!=0x936a0a06 || code[647]!=0x936a986a ||
               code[656]!=0xb06b0380 || code[660]!=0xb06a00e0) return {};
        }else if(trim()){
            if(code[23]!=0x936a9206 || code[643]!=0x936a0a02 || code[646]!=0x936a926a || code[q.block_pc-9]!=0xb06a00e0 || code[q.block_pc-8]!=0xb06b0380)return {};
        }else if(extra()){
            if(code[23]!=(0x936a8006u|mesh.points<<8)||code[647]!=0x936a0a02||code[650]!=block_base||code[651]!=0xb06b0380||code[654]!=0xb06a00e0)return {};
        }else if (code[narrow?33:29]!=(0xb00e0000u|mesh.PatchBytes()) || code[narrow?36:q.block_pc-5]!=0x936a060a ||
            code[q.block_pc-4]!=block_base || code[q.block_pc-2]!=block_step) return {};
        // Pair the static base derivation with actual decoded addresses.
        // No input or output transfer can observe another patch.
        table.fill(-1);
        body.reserve(140000);
        for (U pc=0; pc<code.size();) {
            failure=pc;
            const auto op=direct::Decode(code,pc);
            if (!op) return {};
            if (pc==q.loop) {
                in_loop=true;
                body+="for(uint iteration=0;iteration<"+Number(Input::max_neighbors)+";++iteration){\n";
            }
            if (pc==q.join) body+="}\n";
            if (pc==q.finish) body+="}}\n";
            if (!Lower(*op,U(code.size()-1))) return {};
            pc+=op->words;
        }
        if (step!=7 || stores!=31 || reads!=expectedReads() || !visible) return {};
        for (const auto& read:domain.words)
            if (read.op!=direct::QuadOp::RowLoad || read.byte_offset>=mesh.PatchBytes() ||
                (read.byte_offset&3) || !row[read.byte_offset/4%width]) return {};
        return "#include <metal_stdlib>\nusing namespace metal;\n"+direct::VectorHelpers()+
            "\nconstant uint W="+Number(width)+", P="+Number(mesh.points)+
            ", S="+Number(mesh.local_stride)+", N="+Number(mesh.capacity)+R"MSL(;
inline uint point(device const uint* d,uint pid,uint address,uint offset) {
    if(address>=P*S || (address%S) || offset>=S) return 0u;
    uint id=d[d[5]+P*pid+address/S];
    return id<d[6]?d[d[0]+id*(S/4)+offset/4]:0u;
}
kernel void indexed_surface(device const uint* d [[buffer(0)]],
                            device uint* rows [[buffer(29)]],
                            device half* factors [[buffer(30)]],
                            texture2d<float,access::read> z [[texture(0)]],
                            uint lane [[thread_index_in_threadgroup]],
                            uint3 grid [[threadgroup_position_in_grid]]) {
    uint pid=grid.x;
    if(pid>=d[9])return;
    uint localPatch=pid%N;
    threadgroup uint groupData[4*W];
    uint s[128]={}, v[76]={}, b[18]={};
    bool cc=false;
    v[0]=pid; v[1]=localPatch|(lane<<8);
)MSL" + body + "}\n";
    }
};
} // namespace armgt::metal::surface


