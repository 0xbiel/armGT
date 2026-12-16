add_library(armgt_protocol INTERFACE)
target_include_directories(armgt_protocol INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_features(armgt_protocol INTERFACE cxx_std_20)
