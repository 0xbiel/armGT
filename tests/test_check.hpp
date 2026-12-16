#pragma once

#include <cstdio>
#include <cstdlib>

// Always-evaluated test assertion (never compiled out under Release -DNDEBUG).
#define ARMGT_CHECK(expr)                                                                         \
    do {                                                                                          \
        if (!(expr)) {                                                                            \
            std::fprintf(stderr, "[ARMGT_CHECK FAILED] %s:%d: %s\n", __FILE__, __LINE__, #expr);  \
            std::fflush(stderr);                                                                  \
            std::abort();                                                                         \
        }                                                                                         \
    } while (0)
