# The Qwen4-35B-A3B kernel for NVIDIA's Blackwell chips with unified memory (N1X, GB10). Built as part of Nibbler,
# from kernels/<this folder> (its docs/write-a-kernel.md). Every folder is a library; #include paths start here.
#
# The tests are not part of the default build: the target qwen4_tests builds them all.
if(NIBBLER_X64)
    message(STATUS "kernels/qwen4 is left out: the chips it runs on have Arm processors")
    return()
endif()
nibbler_needs_cuda()
set(QWEN4_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(CMAKE_CUDA_ARCHITECTURES "121a-real")
include_directories(BEFORE ${QWEN4_DIR})

# another SM count (gpu/chip.h)
set(QWEN4_SMS "" CACHE STRING "Qwen4: the SM count of the GPU to build for; empty: 48")
if(QWEN4_SMS)
    add_compile_definitions(QWEN4_SMS=${QWEN4_SMS})
endif()

foreach(part gpu text chat model load kern/prod kern/gdn kern/qsa kern/moe kern/head kern/hc kern/ple kern/draft media vision engine)
    add_subdirectory(${part})
endforeach()

set(tests "")
foreach(part run kernel text chat media load kern/prod kern/gdn kern/qsa kern/moe kern/head kern/hc kern/ple kern/draft vision engine
             forward forward/long forward/vision gate)
    add_subdirectory(tests/${part} EXCLUDE_FROM_ALL)
    get_property(found DIRECTORY tests/${part} PROPERTY BUILDSYSTEM_TARGETS)
    list(APPEND tests ${found})
endforeach()
add_custom_target(qwen4_tests DEPENDS ${tests})

# The version in the server's status; asked again after every commit.
execute_process(COMMAND git -C ${QWEN4_DIR} rev-parse --short HEAD
                OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE failed)
if(NOT failed)
    execute_process(COMMAND git -C ${QWEN4_DIR} rev-parse --path-format=absolute --git-path logs/HEAD
                    OUTPUT_VARIABLE log OUTPUT_STRIP_TRAILING_WHITESPACE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${log})
endif()

nibbler_kernel(qwen4
    SOURCES kernel/kernel.cpp kernel/settings.cpp kernel/front.cpp kernel/engine.cpp kernel/vision.cpp kernel/encoder.cpp
            kernel/cache_trace.cpp kernel/cache_trace.h kernel/settings.h kernel/front.h kernel/engine.h kernel/vision.h kernel/version.h
    LIBRARIES qwen4_engine qwen4_media qwen4_vision)
if(NOT failed)
    target_compile_definitions(kernel_qwen4 PRIVATE QWEN4_COMMIT="${commit}")
endif()
