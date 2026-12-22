cmake_minimum_required(VERSION 3.16)
project(generalized_assignment CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# -O2 without NDEBUG, the flags of the experiments of the report
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

find_package(Threads REQUIRED)

# The heuristics, the Lagrangian bound, the variable fixing and the bundle method need no solver.
add_library(gap
  src/instance.cpp
  src/constructive_heuristics.cpp
  src/local_search.cpp
  src/metaheuristics.cpp
  src/ejection_chains.cpp
  src/knapsack.cpp
  src/lagrangian_bound.cpp
  src/variable_fixing.cpp
  src/bundle.cpp
  src/location_cuts.cpp)
target_include_directories(gap PUBLIC include)
target_compile_options(gap PRIVATE -Wall -Wextra)
target_link_libraries(gap PUBLIC Threads::Threads)

foreach(app gap_simulator gap_experiments)
  add_executable(${app} apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE gap)
  target_compile_options(${app} PRIVATE -Wall -Wextra)
endforeach()

enable_testing()
add_executable(test_heuristics tests/test_heuristics.cpp)
target_link_libraries(test_heuristics PRIVATE gap)
target_compile_options(test_heuristics PRIVATE -Wall -Wextra)
add_test(NAME heuristics COMMAND test_heuristics WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# The exact methods need SCIP 10 and HiGHS, which `pixi install` puts in .pixi/envs/default.
# Without them the heuristics, their experiments and their tests are built as usual.
list(APPEND CMAKE_PREFIX_PATH ${CMAKE_SOURCE_DIR}/.pixi/envs/default)
find_package(SCIP CONFIG QUIET)
find_package(HIGHS CONFIG QUIET)
if(SCIP_FOUND AND HIGHS_FOUND)
  add_library(gap_mip
    src/mip_model.cpp
    src/matheuristic.cpp
    src/branch_and_price.cpp
    src/column_generation.cpp)
  target_link_libraries(gap_mip PUBLIC gap libscip highs::highs)
  target_compile_options(gap_mip PRIVATE -Wall -Wextra)

  foreach(app gap_exact gap_exact_experiments)
    add_executable(${app} apps/${app}.cpp)
    target_link_libraries(${app} PRIVATE gap_mip)
    target_compile_options(${app} PRIVATE -Wall -Wextra)
  endforeach()

  add_executable(test_exact tests/test_exact.cpp)
  target_link_libraries(test_exact PRIVATE gap_mip)
  target_compile_options(test_exact PRIVATE -Wall -Wextra)
  add_test(NAME exact COMMAND test_exact WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(exact PROPERTIES TIMEOUT 3600)
else()
  message(STATUS "SCIP or HiGHS not found: building only the heuristics (run `pixi install` for the rest)")
endif()
