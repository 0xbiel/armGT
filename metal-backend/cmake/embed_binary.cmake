# Generates a C++ header containing a binary file as an unsigned char array.
# Usage: cmake -DINPUT_FILE=<path> -DOUTPUT_FILE=<path> -DSYMBOL_NAME=<name> -P embed_binary.cmake

if(NOT DEFINED INPUT_FILE OR NOT DEFINED OUTPUT_FILE OR NOT DEFINED SYMBOL_NAME)
    message(FATAL_ERROR "INPUT_FILE, OUTPUT_FILE, and SYMBOL_NAME must be defined")
endif()

file(READ "${INPUT_FILE}" HEX_CONTENT HEX)
string(LENGTH "${HEX_CONTENT}" HEX_LEN)
math(EXPR BYTE_LEN "${HEX_LEN} / 2")

string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," C_BYTES "${HEX_CONTENT}")

get_filename_component(OUT_DIR "${OUTPUT_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${OUT_DIR}")

file(WRITE "${OUTPUT_FILE}"
"#pragma once\n"
"#include <cstddef>\n"
"namespace armgt {\n"
"inline constexpr unsigned char ${SYMBOL_NAME}[] = {\n"
"${C_BYTES}\n"
"};\n"
"inline constexpr std::size_t ${SYMBOL_NAME}_size = ${BYTE_LEN}u;\n"
"} // namespace armgt\n"
)
