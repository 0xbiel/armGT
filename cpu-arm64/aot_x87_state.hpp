#pragma once
// x87 register stack kept beside the Rellume CPU state (Rellume does not lift x87).
// Registers hold their raw 80-bit encoding so loads, stores, and exchanges are exact.

#include <cstdint>

struct X87Register {
    uint64_t mantissa;
    uint16_t sign_exponent;
    uint16_t pad[3];
};
static_assert(sizeof(X87Register) == 16);

struct X87State {
    X87Register physical[8]{};
    uint16_t control = 0x037f;  // FNINIT default: all exceptions masked, 64-bit precision, round to nearest
    uint16_t status = 0;        // TOP (bits 13:11) is kept separately in `top`
    uint8_t top = 0;
    uint8_t valid = 0;          // bit n set when physical register n is not empty
    uint8_t pad[10]{};
};
static_assert(sizeof(X87State) % 16 == 0);
