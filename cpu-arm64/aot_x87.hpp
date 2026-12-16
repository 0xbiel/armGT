#pragma once
// Helpers for generated x87 lowerings (see aot_x87.py).
// Loads, stores, exchanges, sign operations, integer conversions, and the four basic
// arithmetic operations are exact on the raw 80-bit encoding and honour the rounding and
// precision controls. Transcendental operations round their arguments through double.

#include "aot_vex.hpp"

#include <bit>
#include <cfenv>

static constexpr X87Register kX87Indefinite{0xC000000000000000ull, 0xFFFF, {}};

static inline X87Register& x87_st(ThreadState* s, int i) { return s->x87.physical[(s->x87.top + i) & 7]; }

static inline void x87_push(ThreadState* s, X87Register value) {
    s->x87.top = (s->x87.top - 1) & 7;
    s->x87.physical[s->x87.top] = value;
    s->x87.valid |= 1u << s->x87.top;
}

static inline void x87_pop(ThreadState* s) {
    s->x87.valid &= ~(1u << s->x87.top);
    s->x87.top = (s->x87.top + 1) & 7;
}

static inline bool x87_sign(X87Register r) { return r.sign_exponent >> 15; }
static inline int x87_exponent(X87Register r) { return r.sign_exponent & 0x7fff; }
static inline bool x87_nan(X87Register r) { return x87_exponent(r) == 0x7fff && (r.mantissa << 1); }
static inline bool x87_zero(X87Register r) { return x87_exponent(r) != 0x7fff && !r.mantissa; }

static inline int x87_bit_length(unsigned __int128 v) {
    uint64_t high = uint64_t(v >> 64);
    return high ? 128 - std::countl_zero(high) : 64 - std::countl_zero(uint64_t(v));
}

// Round the magnitude sig * 2^exp (plus a nonzero tail below it when `sticky`) to m * 2^q
// with m < 2^bits and q >= qmin (gradual underflow), using x87 rounding mode `mode`.
static inline unsigned __int128 x87_round_magnitude(unsigned __int128 sig, long exp, bool sticky, unsigned mode,
                                                    bool negative, int bits, long qmin, long& q) {
    auto away = [&](unsigned __int128 rest, long drop, bool odd) {
        bool tail = rest || sticky;
        switch (mode & 3) {
        case 0: {
            if (drop > 128) return false;
            unsigned __int128 half = static_cast<unsigned __int128>(1) << (drop - 1);
            return rest > half || (rest == half && (sticky || odd));
        }
        case 1: return negative && tail;
        case 2: return !negative && tail;
        default: return false;
        }
    };
    if (!sig) {
        q = qmin;
        return away(0, 129, false) ? 1 : 0;  // only a sticky tail: directed modes round to the quantum
    }
    long drop = long(x87_bit_length(sig)) - bits;
    if (exp + drop < qmin) drop = qmin - exp;
    if (drop <= 0) {
        q = exp + drop;
        return sig << -drop;
    }
    unsigned __int128 m = drop >= 128 ? 0 : sig >> drop;
    unsigned __int128 rest = drop >= 128 ? sig : sig - (m << drop);
    m += away(rest, drop, m & 1);
    q = exp + drop;
    if (m >> bits) {
        m >>= 1;
        ++q;
    }
    return m;
}

struct X87Unpacked {
    bool negative;
    long exp;  // value = mantissa * 2^exp
    uint64_t mantissa;
};

static inline X87Unpacked x87_unpack(X87Register r) {
    uint64_t m = r.mantissa;
    long e = long(x87_exponent(r) ? x87_exponent(r) : 1) - 16383 - 63;
    if (m) {
        int shift = std::countl_zero(m);
        m <<= shift;
        e -= shift;
    }
    return {x87_sign(r), e, m};
}

// Overflow result for a rounding mode: infinity, or the largest finite magnitude.
static inline bool x87_overflow_infinite(unsigned mode, bool negative) {
    return (mode & 3) == 0 || ((mode & 3) == 1 && negative) || ((mode & 3) == 2 && !negative);
}

static inline X87Register x87_pack(bool negative, unsigned __int128 sig, long exp, bool sticky, unsigned mode,
                                   int bits = 64) {
    uint16_t sign = negative ? 0x8000 : 0;
    long q;
    unsigned __int128 m = x87_round_magnitude(sig, exp, sticky, mode, negative, bits, -16445, q);
    if (!m) return {0, sign, {}};
    int length = x87_bit_length(m);
    long top = q + length - 1;
    long biased = top + 16383;
    if (biased >= 0x7fff) {
        if (x87_overflow_infinite(mode, negative)) return {0x8000000000000000ull, uint16_t(sign | 0x7fff), {}};
        uint64_t largest = bits >= 64 ? ~0ull : ~0ull << (64 - bits);
        return {largest, uint16_t(sign | 0x7ffe), {}};
    }
    if (biased >= 1) return {uint64_t(m) << (64 - length), uint16_t(sign | biased), {}};
    return {uint64_t(m) << (q + 16445), sign, {}};
}

// Round a finite register to an IEEE format with `bits` significand bits.
static inline double x87_round_ieee(X87Register r, unsigned mode, int bits, long qmin, int emax, double largest) {
    X87Unpacked u = x87_unpack(r);
    if (!u.mantissa) return u.negative ? -0.0 : 0.0;
    long q;
    unsigned __int128 m = x87_round_magnitude(u.mantissa, u.exp, false, mode, u.negative, bits, qmin, q);
    double magnitude;
    if (!m) magnitude = 0;
    else if (q + x87_bit_length(m) - 1 > emax) magnitude = x87_overflow_infinite(mode, u.negative) ? INFINITY : largest;
    else magnitude = std::ldexp(static_cast<double>(uint64_t(m)), int(q));
    return u.negative ? -magnitude : magnitude;
}

static inline double x87_to_double(X87Register r, unsigned mode = 0) {
    uint64_t sign = uint64_t(x87_sign(r)) << 63;
    int e = x87_exponent(r);
    if (e == 0x7fff) {
        if (!(r.mantissa << 1)) return std::bit_cast<double>(sign | 0x7ff0000000000000ull);
        return std::bit_cast<double>(sign | 0x7ff8000000000000ull | ((r.mantissa >> 11) & 0xfffffffffffffull));
    }
    if (e != 0 && !(r.mantissa >> 63)) return std::bit_cast<double>(sign | 0x7ff8000000000000ull);  // unnormal
    return x87_round_ieee(r, mode, 53, -1074, 1023, 0x1.fffffffffffffp1023);
}

static inline X87Register x87_from_double(double value) {
    uint64_t bits = std::bit_cast<uint64_t>(value);
    uint16_t sign = (bits >> 48) & 0x8000;
    int e = (bits >> 52) & 0x7ff;
    uint64_t fraction = bits & 0xfffffffffffffull;
    if (e == 0x7ff) {
        // A signaling NaN is quieted when it enters the stack.
        uint64_t mantissa = fraction ? 0xC000000000000000ull | (fraction << 11) : 0x8000000000000000ull;
        return {mantissa, uint16_t(sign | 0x7fff), {}};
    }
    if (e == 0) {
        if (!fraction) return {0, sign, {}};
        int shift = std::countl_zero(fraction);
        return {fraction << shift, uint16_t(sign | (16383 - 1074 + 63 - shift)), {}};
    }
    return {0x8000000000000000ull | (fraction << 11), uint16_t(sign | (e - 1023 + 16383)), {}};
}

static inline X87Register x87_from_int(int64_t value) {
    if (!value) return {0, 0, {}};
    uint16_t sign = value < 0 ? 0x8000 : 0;
    uint64_t magnitude = value < 0 ? 0 - uint64_t(value) : uint64_t(value);
    int shift = std::countl_zero(magnitude);
    return {magnitude << shift, uint16_t(sign | (16383 + 63 - shift)), {}};
}

// Round to an integer with an x87 rounding-control mode (0 nearest, 1 down, 2 up, 3 toward zero).
// Returns false when the value is NaN, infinite, or outside the signed range of `bits`.
static inline bool x87_integer(X87Register r, unsigned mode, unsigned bits, int64_t& out) {
    int e = x87_exponent(r);
    bool negative = x87_sign(r);
    if (e == 0x7fff) return false;
    if (!r.mantissa) {
        out = 0;
        return true;
    }
    int shift = (e ? e : 1) - 16383 - 63;
    unsigned __int128 magnitude;
    if (shift > 0) return false;
    if (shift == 0) {
        magnitude = r.mantissa;
    } else {
        int right = -shift;
        unsigned __int128 full = r.mantissa;
        unsigned __int128 whole = right >= 128 ? 0 : full >> right;
        unsigned __int128 rest = right >= 128 ? full : full - (whole << right);
        bool up = false;
        if (rest) {
            switch (mode & 3) {
            case 0: {
                if (right >= 128) break;
                unsigned __int128 half = static_cast<unsigned __int128>(1) << (right - 1);
                up = rest > half || (rest == half && (whole & 1));
                break;
            }
            case 1: up = negative; break;
            case 2: up = !negative; break;
            default: break;
            }
        }
        magnitude = whole + up;
    }
    unsigned __int128 limit = static_cast<unsigned __int128>(1) << (bits - 1);
    if (negative ? magnitude > limit : magnitude >= limit) return false;
    out = negative ? int64_t(0 - uint64_t(magnitude)) : int64_t(uint64_t(magnitude));
    return true;
}

static inline int64_t x87_to_int(X87Register r, unsigned mode, unsigned bits) {
    int64_t value;
    if (!x87_integer(r, mode, bits, value)) return bits == 64 ? INT64_MIN : -(int64_t(1) << (bits - 1));
    return value;
}

static inline unsigned x87_rounding(const ThreadState* s) { return (s->x87.control >> 10) & 3; }

// Host rounding follows the guest control word while an x87 operation rounds.
struct X87Rounding {
    int saved;
    explicit X87Rounding(const ThreadState* s) : saved(std::fegetround()) {
        static constexpr int modes[] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
        unsigned mode = x87_rounding(s);
        if (mode) std::fesetround(modes[mode]);
    }
    ~X87Rounding() { std::fesetround(saved); }
};

// Reserved control bits: bit 6 reads as one; bits 7 and 13..15 read as zero.
static inline uint16_t x87_canonical_control(uint16_t control) { return uint16_t((control & 0x1f3f) | 0x40); }

// Comparison: -1 less, 0 equal, 1 greater, 2 unordered.
static inline int x87_compare(X87Register a, X87Register b) {
    if (x87_nan(a) || x87_nan(b)) return 2;
    bool za = x87_zero(a), zb = x87_zero(b);
    if (za && zb) return 0;
    if (za) return x87_sign(b) ? 1 : -1;
    if (zb) return x87_sign(a) ? -1 : 1;
    if (x87_sign(a) != x87_sign(b)) return x87_sign(a) ? -1 : 1;
    auto key = [](X87Register r) {
        return (static_cast<unsigned __int128>(x87_exponent(r)) << 64) | r.mantissa;
    };
    auto ka = key(a), kb = key(b);
    int magnitude = ka < kb ? -1 : ka > kb ? 1 : 0;
    return x87_sign(a) ? -magnitude : magnitude;
}

static inline void x87_condition(ThreadState* s, bool c3, bool c2, bool c1, bool c0) {
    s->x87.status = uint16_t((s->x87.status & ~0x4700) | (c0 << 8) | (c1 << 9) | (c2 << 10) | (c3 << 14));
}

static inline void x87_compare_status(ThreadState* s, X87Register a, X87Register b) {
    int r = x87_compare(a, b);
    x87_condition(s, r == 0 || r == 2, r == 2, false, r == -1 || r == 2);
}

// FCOMI/FUCOMI: ZF, PF, CF carry the relation; OF, SF, AF are cleared.
static inline void x87_compare_flags(ThreadState* s, X87Register a, X87Register b) {
    int r = x87_compare(a, b);
    auto* f = reinterpret_cast<uint8_t*>(&s->flags);
    f[0] = r == 0 || r == 2;
    f[1] = 0;
    f[2] = r == 2 ? 0 : 1;  // Rellume stores PF as a byte whose odd parity means PF=0
    f[3] = r == -1 || r == 2;
    f[4] = 0;
    f[5] = 0;
    x87_condition(s, (s->x87.status >> 14) & 1, (s->x87.status >> 10) & 1, false, (s->x87.status >> 8) & 1);
}

// Store a double-precision result; an invalid operation on non-NaN inputs yields the x87 indefinite.
static inline X87Register x87_result(double value, X87Register a, X87Register b) {
    if (std::isnan(value) && !x87_nan(a) && !x87_nan(b)) return kX87Indefinite;
    return x87_from_double(value);
}

enum X87Op { X87_ADD = 0, X87_MUL = 1, X87_SUB = 4, X87_DIV = 6 };

// Finite nonzero values as a double significand in [1, 2) and an unbounded exponent, so
// arithmetic keeps the full extended exponent range (with 53-bit significand precision).
static inline double x87_split(X87Register r, int& exponent) {
    uint64_t mantissa = r.mantissa;
    int e = (x87_exponent(r) ? x87_exponent(r) : 1) - 16383;
    int shift = std::countl_zero(mantissa);
    mantissa <<= shift;
    exponent = e - shift;
    double significand = std::ldexp(static_cast<double>(mantissa), -63);
    if (significand == 2.0) {  // rounding carried out of the significand
        significand = 1.0;
        ++exponent;
    }
    return x87_sign(r) ? -significand : significand;
}

static inline bool x87_infinite(X87Register r) { return x87_exponent(r) == 0x7fff && !(r.mantissa << 1); }

// Precision control (FCW bits 9:8): 24, reserved, 53, or 64 significand bits.
static inline int x87_precision(const ThreadState* s) {
    static constexpr int bits[] = {24, 64, 53, 64};
    return bits[(s->x87.control >> 8) & 3];
}

static inline X87Register x87_apply(int op, X87Register a, X87Register b, unsigned mode = 0, int bits = 64) {
    if (x87_nan(a) || x87_nan(b)) {
        double x = x87_to_double(a), y = x87_to_double(b);
        return x87_result(op == X87_ADD ? x + y : op == X87_MUL ? x * y : op == X87_SUB ? x - y : x / y, a, b);
    }
    bool special = x87_zero(a) || x87_zero(b) || x87_infinite(a) || x87_infinite(b);
    if (special) {
        if ((op == X87_ADD || op == X87_SUB) && !x87_infinite(a) && !x87_infinite(b)) {
            if (x87_zero(b) && !x87_zero(a)) return a;
            if (x87_zero(a) && !x87_zero(b)) {
                X87Register r = b;
                if (op == X87_SUB) r.sign_exponent ^= 0x8000;
                return r;
            }
        }
        // Only the sign and class of a finite nonzero operand matter here.
        auto proxy = [](X87Register r) {
            return x87_zero(r) || x87_infinite(r) ? x87_to_double(r) : (x87_sign(r) ? -1.0 : 1.0);
        };
        double x = proxy(a), y = proxy(b);
        return x87_result(op == X87_ADD ? x + y : op == X87_MUL ? x * y : op == X87_SUB ? x - y : x / y, a, b);
    }
    X87Unpacked x = x87_unpack(a), y = x87_unpack(b);
    switch (op) {
    case X87_MUL:
        return x87_pack(x.negative != y.negative, static_cast<unsigned __int128>(x.mantissa) * y.mantissa,
                        x.exp + y.exp, false, mode, bits);
    case X87_DIV: {
        unsigned __int128 dividend = static_cast<unsigned __int128>(x.mantissa) << 64;
        unsigned __int128 quotient = dividend / y.mantissa;
        bool sticky = dividend % y.mantissa != 0;
        return x87_pack(x.negative != y.negative, quotient, x.exp - y.exp - 64, sticky, mode, bits);
    }
    default: {
        if (op == X87_SUB) y.negative = !y.negative;
        if (x.exp < y.exp || (x.exp == y.exp && x.mantissa < y.mantissa)) std::swap(x, y);
        // 62 guard bits; a shifted-out tail becomes the sticky bit.
        unsigned __int128 big = static_cast<unsigned __int128>(x.mantissa) << 62;
        unsigned __int128 small = static_cast<unsigned __int128>(y.mantissa) << 62;
        long shift = x.exp - y.exp;
        bool sticky = false;
        if (shift >= 128) {
            sticky = true;
            small = 0;
        } else if (shift) {
            sticky = (small & ((static_cast<unsigned __int128>(1) << shift) - 1)) != 0;
            small >>= shift;
        }
        unsigned __int128 sum;
        if (x.negative == y.negative) {
            sum = big + small;
        } else {
            sum = big - small;
            if (sticky) --sum;  // the true difference lies strictly between sum and sum + 1
            if (!sum && !sticky) return {0, uint16_t((mode & 3) == 1 ? 0x8000 : 0), {}};
        }
        return x87_pack(x.negative, sum, x.exp - 62, sticky, mode, bits);
    }
    }
}

// log2 over the full extended range (exponent and significand handled separately).
static inline X87Register x87_log2(X87Register r) {
    if (x87_nan(r) || x87_zero(r) || x87_infinite(r) || x87_sign(r)) return x87_result(std::log2(x87_to_double(r)), r, r);
    int exponent;
    double significand = x87_split(r, exponent);
    return x87_from_double(std::log2(significand) + exponent);
}

// ST(dst) = reverse ? other OP ST(dst) : ST(dst) OP other, then pop when requested.
static inline void x87_binary(ThreadState* s, int op, int dst, X87Register other, bool reverse, bool pop) {
    X87Rounding rounding(s);
    X87Register& target = x87_st(s, dst);
    unsigned mode = x87_rounding(s);
    int bits = x87_precision(s);
    target = reverse ? x87_apply(op, other, target, mode, bits) : x87_apply(op, target, other, mode, bits);
    x87_condition(s, (s->x87.status >> 14) & 1, (s->x87.status >> 10) & 1, false, (s->x87.status >> 8) & 1);
    if (pop) x87_pop(s);
}

static inline X87Register x87_load80(Address address) {
    X87Register r{};
    std::memcpy(&r.mantissa, reinterpret_cast<const void*>(address), 8);
    std::memcpy(&r.sign_exponent, reinterpret_cast<const void*>(address + 8), 2);
    return r;
}

static inline void x87_store80(Address address, X87Register r) {
    std::memcpy(reinterpret_cast<void*>(address), &r.mantissa, 8);
    std::memcpy(reinterpret_cast<void*>(address + 8), &r.sign_exponent, 2);
}

static inline X87Register x87_load_float(Address address) {
    float value;
    std::memcpy(&value, reinterpret_cast<const void*>(address), 4);
    uint32_t bits = std::bit_cast<uint32_t>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x7fffff)) {
        // Keep the NaN payload; float-to-double conversion on arm64 would also quiet it.
        uint64_t mantissa = 0xC000000000000000ull | (uint64_t(bits & 0x7fffff) << 40);
        return {mantissa, uint16_t(((bits >> 16) & 0x8000) | 0x7fff), {}};
    }
    return x87_from_double(value);
}

static inline X87Register x87_load_double(Address address) {
    double value;
    std::memcpy(&value, reinterpret_cast<const void*>(address), 8);
    return x87_from_double(value);
}

template <class I>
static inline X87Register x87_load_int(Address address) {
    I value;
    std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(I));
    return x87_from_int(value);
}

static inline void x87_store_float(Address address, X87Register r, unsigned mode = 0) {
    float value;
    if (x87_nan(r)) {
        uint32_t bits = (uint32_t(x87_sign(r)) << 31) | 0x7fc00000u | uint32_t((r.mantissa >> 40) & 0x3fffff);
        value = std::bit_cast<float>(bits);
    } else if (x87_exponent(r) == 0x7fff || (x87_exponent(r) && !(r.mantissa >> 63))) {
        value = static_cast<float>(x87_to_double(r));
    } else {
        value = static_cast<float>(x87_round_ieee(r, mode, 24, -149, 127, 0x1.fffffep127));  // exact in float
    }
    std::memcpy(reinterpret_cast<void*>(address), &value, 4);
}

static inline void x87_store_double(Address address, X87Register r, unsigned mode = 0) {
    double value = x87_to_double(r, mode);
    std::memcpy(reinterpret_cast<void*>(address), &value, 8);
}

template <class I>
static inline void x87_store_int(Address address, X87Register r, unsigned mode) {
    I value = static_cast<I>(x87_to_int(r, mode, sizeof(I) * 8));
    std::memcpy(reinterpret_cast<void*>(address), &value, sizeof(I));
}

static inline uint16_t x87_status_word(const ThreadState* s) {
    return uint16_t((s->x87.status & ~0x3800) | ((s->x87.top & 7) << 11));
}

static inline uint16_t x87_tag_word(const ThreadState* s) {
    uint16_t tags = 0;
    for (int i = 0; i < 8; ++i) {
        X87Register r = s->x87.physical[i];
        unsigned tag;
        if (!(s->x87.valid >> i & 1)) tag = 3;
        else if (x87_zero(r) && !x87_exponent(r)) tag = 1;
        else if (x87_exponent(r) == 0x7fff || !x87_exponent(r) || !(r.mantissa >> 63)) tag = 2;
        else tag = 0;
        tags |= tag << (2 * i);
    }
    return tags;
}

// 32-bit protected-mode environment image (28 bytes), as written in 64-bit mode without REX.W.
static inline void x87_store_environment(ThreadState* s, Address address) {
    uint32_t image[7] = {s->x87.control, x87_status_word(s), x87_tag_word(s), 0, 0, 0, 0};
    std::memcpy(reinterpret_cast<void*>(address), image, sizeof(image));
    s->x87.control |= 0x3f;  // FNSTENV masks all exceptions
}

static inline void x87_load_environment(ThreadState* s, Address address) {
    uint32_t image[7];
    std::memcpy(image, reinterpret_cast<const void*>(address), sizeof(image));
    s->x87.control = x87_canonical_control(uint16_t(image[0]));
    s->x87.status = uint16_t(image[1]) & ~0x3800;
    s->x87.top = (image[1] >> 11) & 7;
    s->x87.valid = 0;
    for (int i = 0; i < 8; ++i) {
        if (((image[2] >> (2 * i)) & 3) != 3) s->x87.valid |= 1u << i;
    }
}

static inline void x87_init(ThreadState* s) {
    s->x87.control = 0x037f;
    s->x87.status = 0;
    s->x87.top = 0;
    s->x87.valid = 0;
}

// FNSAVE/FRSTOR: environment followed by ST(0)..ST(7) in stack order (108 bytes).
static inline void x87_save(ThreadState* s, Address address) {
    uint16_t control = s->x87.control;
    x87_store_environment(s, address);
    for (int i = 0; i < 8; ++i) x87_store80(address + 28 + 10 * i, x87_st(s, i));
    s->x87.control = control;
    x87_init(s);
}

static inline void x87_restore(ThreadState* s, Address address) {
    x87_load_environment(s, address);
    for (int i = 0; i < 8; ++i) x87_st(s, i) = x87_load80(address + 28 + 10 * i);
}

static inline void x87_examine(ThreadState* s) {
    X87Register r = x87_st(s, 0);
    bool sign = x87_sign(r);
    int e = x87_exponent(r);
    if (!(s->x87.valid >> (s->x87.top & 7) & 1)) return x87_condition(s, true, false, sign, true);
    if (e == 0x7fff) return x87_condition(s, false, !(r.mantissa << 1), sign, true);
    if (!r.mantissa) return x87_condition(s, true, false, sign, false);
    if (!e) return x87_condition(s, true, true, sign, false);
    if (!(r.mantissa >> 63)) return x87_condition(s, false, false, sign, false);
    x87_condition(s, false, true, sign, false);
}

static inline void x87_round_to_integer(ThreadState* s) {
    X87Register& r = x87_st(s, 0);
    if (x87_exponent(r) == 0x7fff || x87_exponent(r) >= 16383 + 63) return;
    int64_t value;
    x87_integer(r, x87_rounding(s), 64, value);
    X87Register rounded = x87_from_int(value);
    if (!value) rounded.sign_exponent = r.sign_exponent & 0x8000;
    r = rounded;
}

static inline void x87_scale(ThreadState* s) {
    X87Register& r = x87_st(s, 0);
    X87Register scale = x87_st(s, 1);
    double count = std::trunc(x87_to_double(scale));
    if (x87_nan(r) || x87_nan(scale)) {
        r = x87_nan(r) ? r : scale;
        r.mantissa |= 0x4000000000000000ull;  // quiet
        return;
    }
    if ((x87_zero(r) && count == INFINITY) || (x87_infinite(r) && count == -INFINITY)) {
        r = kX87Indefinite;
        return;
    }
    if (x87_zero(r) || x87_infinite(r)) return;
    if (std::isinf(count)) {
        r = count > 0 ? X87Register{0x8000000000000000ull, uint16_t((r.sign_exponent & 0x8000) | 0x7fff), {}}
                      : X87Register{0, uint16_t(r.sign_exponent & 0x8000), {}};
        return;
    }
    long shift = long(std::fmax(-100000, std::fmin(100000, count)));
    X87Unpacked u = x87_unpack(r);
    r = x87_pack(u.negative, u.mantissa, u.exp + shift, false, x87_rounding(s));
}

// FPREM/FPREM1 complete in one step: C2 = 0 and C0, C3, C1 hold quotient bits 2, 1, 0.
// The remainder is exact (computed on the 64-bit significands).
static inline void x87_remainder(ThreadState* s, bool ieee) {
    X87Register& r = x87_st(s, 0);
    X87Register divisor = x87_st(s, 1);
    if (x87_nan(r) || x87_nan(divisor) || x87_infinite(r) || x87_zero(divisor)) {
        if (x87_nan(r) || x87_nan(divisor)) r = x87_nan(r) ? r : divisor;
        else r = kX87Indefinite;
        return x87_condition(s, false, false, false, false);
    }
    if (x87_zero(r) || x87_infinite(divisor)) return x87_condition(s, false, false, false, false);
    auto normalize = [](X87Register v, int& exponent) {
        uint64_t m = v.mantissa;
        int shift = std::countl_zero(m);
        exponent = (x87_exponent(v) ? x87_exponent(v) : 1) - shift;
        return m << shift;
    };
    int ea, eb;
    unsigned __int128 a = normalize(r, ea), b = normalize(divisor, eb);
    uint64_t quotient = 0;
    unsigned __int128 rest;
    int exponent;
    if (ea < eb) {
        rest = a;
        exponent = ea;
        if (ieee && ea == eb - 1 && a > b) {  // |x| > |y| / 2: round the quotient to one
            rest = 2 * b - a;
            quotient = 1;
            r.sign_exponent ^= 0x8000;
        }
    } else {
        rest = a;
        for (int i = 0; i <= ea - eb; ++i) {
            if (i) rest <<= 1;
            quotient <<= 1;
            if (rest >= b) {
                rest -= b;
                quotient |= 1;
            }
        }
        exponent = eb;
        if (ieee && (2 * rest > b || (2 * rest == b && (quotient & 1)))) {
            rest = b - rest;
            ++quotient;
            r.sign_exponent ^= 0x8000;
        }
    }
    uint16_t sign = r.sign_exponent & 0x8000;
    if (!rest) {
        r = {0, sign, {}};
    } else {
        uint64_t m = uint64_t(rest);
        int shift = std::countl_zero(m);
        long biased = long(exponent) - shift;
        m <<= shift;
        if (biased <= 0) {
            m = 1 - biased >= 64 ? 0 : m >> (1 - biased);
            biased = 0;
        }
        r = {m, uint16_t(sign | biased), {}};
    }
    x87_condition(s, (quotient >> 1) & 1, false, quotient & 1, (quotient >> 2) & 1);
}

static inline void x87_extract(ThreadState* s) {
    X87Register r = x87_st(s, 0);
    if (x87_zero(r) || x87_nan(r) || x87_exponent(r) == 0x7fff) {
        double v = x87_to_double(r);
        x87_st(s, 0) = x87_zero(r) ? x87_from_double(-INFINITY) : x87_from_double(x87_exponent(r) == 0x7fff && !x87_nan(r) ? INFINITY : v);
        x87_push(s, r);
        return;
    }
    int e = x87_exponent(r);
    uint64_t mantissa = r.mantissa;
    if (!e) {
        int shift = std::countl_zero(mantissa);
        mantissa <<= shift;
        e = 1 - shift;
    }
    x87_st(s, 0) = x87_from_int(e - 16383);
    x87_push(s, X87Register{mantissa, uint16_t((r.sign_exponent & 0x8000) | 16383), {}});
}
