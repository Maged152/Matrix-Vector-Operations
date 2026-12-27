cmake_minimum_required(VERSION 3.18)

set(BENCH_COMMON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/common")

function(add_benchmarks prefix)
    foreach(case_name ${ARGN})
        set(target "${prefix}_${case_name}")
        add_executable(${target} run.cpp)
        target_compile_definitions(${target} PRIVATE BENCH_CASE=${case_name})
        target_link_libraries(${target} PRIVATE ${PARENT_PROJECT_NAME} reference)
        target_include_directories(${target} PRIVATE
                                   ${CMAKE_CURRENT_SOURCE_DIR}
                                   ${BENCH_COMMON_INCLUDE_DIR})
        set_target_properties(${target} PROPERTIES
                              CXX_STANDARD 20
                              CXX_STANDARD_REQUIRED ON
                              CXX_EXTENSIONS OFF)
        set_property(GLOBAL APPEND PROPERTY BENCHMARK_TARGETS ${target})
    endforeach()
endfunction()

foreach(bench_group IN ITEMS vector matrix)
    file(GLOB bench_dirs LIST_DIRECTORIES true CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/${bench_group}/*")
    foreach(bench_dir IN LISTS bench_dirs)
        if(IS_DIRECTORY "${bench_dir}" AND EXISTS "${bench_dir}/CMakeLists.txt")
            file(RELATIVE_PATH bench_subdir "${CMAKE_CURRENT_SOURCE_DIR}" "${bench_dir}")
            add_subdirectory("${bench_subdir}")
        endif()
    endforeach()
endforeach()

get_property(BENCH_TARGETS GLOBAL PROPERTY BENCHMARK_TARGETS)
add_custom_target(benchmarks DEPENDS ${BENCH_TARGETS})
