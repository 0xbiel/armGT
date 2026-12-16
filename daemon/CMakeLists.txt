add_library(armgt_daemon_core STATIC
    src/guest_memory_map.cpp
    src/renderer_bridge.cpp
    src/timeline_trace.cpp
)

target_include_directories(armgt_daemon_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(armgt_daemon_core PUBLIC armgt_protocol)

if(ARMGT_BUILD_SHADGT_RENDERER)
    target_sources(armgt_daemon_core PRIVATE src/vulkan_context.cpp)
    target_include_directories(armgt_daemon_core PRIVATE "${ARMGT_VULKAN_HEADERS_DIR}")
    target_link_libraries(armgt_daemon_core PRIVATE ${CMAKE_DL_LIBS})
    target_compile_definitions(armgt_daemon_core PUBLIC ARMGT_HAS_LEGACY_VULKAN=1)
endif()

target_compile_features(armgt_daemon_core PUBLIC cxx_std_20)

add_executable(armgt-daemon
    src/main.cpp
    src/self_profiler.cpp
)

target_link_libraries(armgt-daemon PRIVATE
    armgt_daemon_core
)

option(ARMGT_DAEMON_INFO_PLIST "Embed daemon/Info.plist (games category for macOS Game Mode; new Metal cache identity)" ON)
if(APPLE AND ARMGT_DAEMON_INFO_PLIST)
    # Embedded Info.plist: the daemon is the foreground app that owns the game window.
    target_link_options(armgt-daemon PRIVATE
        "LINKER:-sectcreate,__TEXT,__info_plist,${CMAKE_CURRENT_SOURCE_DIR}/Info.plist")
    set_property(TARGET armgt-daemon APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist")

    # Keep the CLI executable intact. Launch Services requires an application
    # bundle to associate the Metal window with the games category.
    set(renderer_app "${CMAKE_CURRENT_BINARY_DIR}/armGT Renderer.app")
    add_custom_target(armgt-daemon-app
        COMMAND ${CMAKE_COMMAND} -E make_directory "${renderer_app}/Contents/MacOS"
        COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist"
                "${renderer_app}/Contents/Info.plist"
        COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:armgt-daemon>"
                "${renderer_app}/Contents/MacOS/armgt-daemon"
        COMMAND /usr/bin/codesign --force --sign - --timestamp=none "${renderer_app}"
        COMMAND /usr/bin/codesign --verify --strict "${renderer_app}"
        DEPENDS armgt-daemon
        VERBATIM)
endif()
