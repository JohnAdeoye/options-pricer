cmake_minimum_required(VERSION 3.20)
project(options_pricer VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Header-only library. Nothing to compile, nothing to link, no dependencies —
# which is the point: dropping include/op into another project is the whole
# integration story.
add_library(op INTERFACE)
target_include_directories(op INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(op INTERFACE cxx_std_20)

if(MSVC)
  add_compile_options(/W4 /permissive-)
else()
  add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion)
  # -ffast-math is deliberately NOT used. It permits reassociation, which breaks
  # the cancellation-sensitive parts of this code (Welford's algorithm, the
  # erfc-based normal CDF), and it flushes denormals, which silently changes
  # deep-tail option prices. The speed is not worth a wrong number.
endif()

option(OP_BUILD_TESTS "Build the test suite" ON)
option(OP_BUILD_BENCH "Build the benchmarks" ON)
option(OP_SANITIZE "Build with address and UB sanitizers" OFF)

if(OP_SANITIZE AND NOT MSVC)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()

add_executable(op_cli src/cli.cpp)
target_link_libraries(op_cli PRIVATE op)
set_target_properties(op_cli PROPERTIES OUTPUT_NAME opricer)

if(OP_BUILD_TESTS)
  enable_testing()
  add_executable(op_tests
    tests/main.cpp
    tests/test_black_scholes.cpp
    tests/test_monte_carlo.cpp
    tests/test_finite_difference.cpp
    tests/test_math.cpp)
  target_link_libraries(op_tests PRIVATE op)
  target_include_directories(op_tests PRIVATE tests)
  add_test(NAME unit COMMAND op_tests)
endif()

if(OP_BUILD_BENCH)
  add_executable(op_bench bench/bench.cpp)
  target_link_libraries(op_bench PRIVATE op)
endif()

install(DIRECTORY include/ DESTINATION include)
install(TARGETS op_cli RUNTIME DESTINATION bin)
