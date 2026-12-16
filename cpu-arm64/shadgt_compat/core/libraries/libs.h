#pragma once
// Arm64 macOS override of shadGT core/libraries/libs.h:
// Automatically wraps every LIB_FUNCTION with a System V -> arm64 trampoline
// and registers it directly by NID into armgt::aot.

#include "aot_sysv_bridge.hpp"
#include "core/loader/symbols_resolver.h"

#define LIB_FUNCTION(nid, lib, libversion, mod, function) \
    ::armgt::aot::register_sysv_nid<&function>(nid)

#define LIB_OBJ(nid, lib, libversion, mod, obj) ((void)0)

namespace Libraries {
void InitHLELibs(Core::Loader::SymbolsResolver* sym);
}  // namespace Libraries
