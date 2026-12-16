add_library(armgt_client STATIC
    src/client.cpp
)

target_include_directories(armgt_client PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(armgt_client PUBLIC
    armgt_protocol
)

target_compile_features(armgt_client PUBLIC cxx_std_20)
