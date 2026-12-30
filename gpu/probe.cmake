# probe.cmake - a bound-probe build (gpu/probe.h): deliberately broken kernel forms compiled in, switched at run time
# (batch_probe rounds probes=...). Never for serving. Use:
#   set NIBBLER_CMAKE_ARGS=-DCMAKE_PROJECT_INCLUDE=<tree>/gpu/probe.cmake
#   build.cmd <name> all
add_compile_definitions(QWEN4_PROBE)
