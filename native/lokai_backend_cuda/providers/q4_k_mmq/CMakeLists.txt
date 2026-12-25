cmake_minimum_required(VERSION 3.24)

project(lokai_q4_k_mmq LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(LOKAI_LLAMA_CPP_ROOT "" CACHE PATH "Pinned llama.cpp source root")
set(LOKAI_MMQ_TAB_ROOT "" CACHE PATH "Optional pinned pointer-table MMQ source root")
option(LOKAI_MMQ_WHOLE_K "Use a complete reduction per grouped tile, independent of grid occupancy" OFF)
if(LOKAI_MMQ_WHOLE_K AND NOT LOKAI_MMQ_TAB_ROOT)
  message(FATAL_ERROR "Whole-K MMQ requires the pinned pointer-table scheduler")
endif()
if(NOT LOKAI_LLAMA_CPP_ROOT)
  message(FATAL_ERROR "LOKAI_LLAMA_CPP_ROOT must point to a pinned llama.cpp checkout")
endif()

set(_lokai_ggml "${LOKAI_LLAMA_CPP_ROOT}/ggml")
set(_lokai_mmq "${_lokai_ggml}/src/ggml-cuda")
foreach(_required
    "${_lokai_ggml}/CMakeLists.txt"
    "${_lokai_mmq}/common.cuh"
    "${_lokai_mmq}/mmq.cuh"
    "${_lokai_mmq}/quantize.cu"
    "${_lokai_mmq}/template-instances/mmq-instance-q2_0.cu"
    "${_lokai_mmq}/template-instances/mmq-instance-q4_k.cu")
  if(NOT EXISTS "${_required}")
    message(FATAL_ERROR "Pinned ggml MMQ source is missing: ${_required}")
  endif()
endforeach()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
add_subdirectory("${_lokai_ggml}" "${CMAKE_CURRENT_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)

find_package(CUDAToolkit REQUIRED)

# The grouped schedulers stage a complete tile of output IDs before limiting
# the writeback to this expert. Stream-K fixup may even visit a wholly empty
# tile of a short expert. Guard the loads, keeping all lanes at the barrier.
# Build private headers so that the source fingerprints below still describe
# the unmodified dependencies.
set(_lokai_mmq_generated "${CMAKE_CURRENT_BINARY_DIR}/bounded_mmq")
function(lokai_bound_grouped_ids input name expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
  file(READ "${input}" source)
  set(width J)
  if(source MATCHES "jt\\*mmq_x \\+ j\\]")
    set(width mmq_x)
  endif()
  set(load "ids_dst[col_low + jt*${width} + j]")
  string(REGEX MATCHALL "ids_dst_shared\\[j\\] = ids_dst\\[col_low \\+ jt\\*${width} \\+ j\\]" sites "${source}")
  list(LENGTH sites count)
  if(NOT count EQUAL expected)
    message(FATAL_ERROR "Unexpected grouped ID loads in ${name}: ${count} instead of ${expected}")
  endif()
  string(REPLACE "ids_dst_shared[j] = ${load}"
    "ids_dst_shared[j] = j < col_diff - jt*${width} ? ${load} : 0" bounded "${source}")
  if(LOKAI_MMQ_WHOLE_K AND name STREQUAL "moe_mmq_tab.cuh")
    # Assign a whole K interval to every CTA. Only the pinned private build
    # copy changes. No SM-count split or differently rounded partial sums.
    set(grid "GGML_CUDA_CC_IS_NVIDIA(cc) && tiles_efficiency_percent >= 90 ? ntiles_dst : nsm")
    string(FIND "${bounded}" "${grid}" found)
    if(found LESS 0)
      message(FATAL_ERROR "Whole-K pointer-group grid not recognized")
    endif()
    string(REPLACE "${grid}" "ntiles_dst" bounded "${bounded}")
  endif()
  file(CONFIGURE OUTPUT "${_lokai_mmq_generated}/${name}" CONTENT "${bounded}" @ONLY)
endfunction()

# Quoted includes in these files must all resolve to the same guarded header,
# including the template instances that include ../mmq.cuh.
lokai_bound_grouped_ids("${_lokai_mmq}/mmq.cuh" mmq.cuh 3)
foreach(_file quantize.cu quantize.cuh mmq-load-tiles.cuh mmq-vec-dot.cuh
    template-instances/mmq-instance-q2_0.cu template-instances/mmq-instance-q4_k.cu)
  if(EXISTS "${_lokai_mmq}/${_file}")
    configure_file("${_lokai_mmq}/${_file}" "${_lokai_mmq_generated}/${_file}" COPYONLY)
  endif()
endforeach()

set(_lokai_q4_k_mmq_sources
  src/lokai_q4_k_mmq_provider.cu
  src/ggml_cuda_host.cu
  "${_lokai_mmq_generated}/quantize.cu"
  "${_lokai_mmq_generated}/template-instances/mmq-instance-q2_0.cu"
  "${_lokai_mmq_generated}/template-instances/mmq-instance-q4_k.cu"
)
set(_lokai_q2_mmq_tab_enabled OFF)
if(LOKAI_MMQ_TAB_ROOT)
  foreach(_required
      "${LOKAI_MMQ_TAB_ROOT}/moe_mmq_tab.cuh"
      "${LOKAI_MMQ_TAB_ROOT}/moe_mmq_tab.hpp")
    if(NOT EXISTS "${_required}")
      message(FATAL_ERROR "Pinned pointer-table MMQ source is missing: ${_required}")
    endif()
  endforeach()
  file(SHA256 "${LOKAI_MMQ_TAB_ROOT}/moe_mmq_tab.cuh" _lokai_mmq_tab_cuh_sha256)
  file(SHA256 "${LOKAI_MMQ_TAB_ROOT}/moe_mmq_tab.hpp" _lokai_mmq_tab_hpp_sha256)
  if(NOT _lokai_mmq_tab_cuh_sha256 STREQUAL
      "f16389e04b659126ec776778d224f582d8e0fb09a95e0a1fb59ab252196fe53f" OR
     NOT _lokai_mmq_tab_hpp_sha256 STREQUAL
      "05bae82cb2cf5f0ff088b624b53644894a98d08f826c9e73d7d91a7a26f64287")
    message(FATAL_ERROR
      "Pointer-table MMQ source fingerprint changed; requalify before compiling")
  endif()
  file(READ "${_lokai_mmq}/mmq.cuh" _lokai_mmq_source)
  string(REPLACE "\r\n" "\n" _lokai_mmq_source "${_lokai_mmq_source}")
  string(FIND "${_lokai_mmq_source}"
    "static __device__ __forceinline__ void mul_mat_q_process_tile" _lokai_mmq_tab_begin)
  string(FIND "${_lokai_mmq_source}" "#define DECL_MMQ_CASE" _lokai_mmq_tab_end)
  if(_lokai_mmq_tab_begin LESS 0 OR _lokai_mmq_tab_end LESS_EQUAL _lokai_mmq_tab_begin)
    message(FATAL_ERROR "Pinned MMQ scheduler fingerprint region is unavailable")
  endif()
  math(EXPR _lokai_mmq_tab_length "${_lokai_mmq_tab_end} - ${_lokai_mmq_tab_begin}")
  string(SUBSTRING "${_lokai_mmq_source}" ${_lokai_mmq_tab_begin}
    ${_lokai_mmq_tab_length} _lokai_mmq_tab_region)
  string(SHA256 _lokai_mmq_scheduler_sha256 "${_lokai_mmq_tab_region}")
  if(NOT _lokai_mmq_scheduler_sha256 STREQUAL
      "36e4dc716c504470ec09cc0852d29a6ac5eace257f6e5e72db3805ca4f043eb0")
    message(FATAL_ERROR
      "Pinned llama.cpp MMQ scheduler changed; pointer-table mirror is not admitted")
  endif()
  lokai_bound_grouped_ids("${LOKAI_MMQ_TAB_ROOT}/moe_mmq_tab.cuh" moe_mmq_tab.cuh 2)
  configure_file("${LOKAI_MMQ_TAB_ROOT}/moe_mmq_tab.hpp"
    "${_lokai_mmq_generated}/moe_mmq_tab.hpp" COPYONLY)
  list(APPEND _lokai_q4_k_mmq_sources src/lokai_q2_mmq_tab_instance.cu)
  set(_lokai_q2_mmq_tab_enabled ON)
endif()

add_library(lokai_q4_k_mmq SHARED ${_lokai_q4_k_mmq_sources})
target_include_directories(lokai_q4_k_mmq PRIVATE
  include
  "${_lokai_mmq_generated}"
  "${_lokai_ggml}/include"
  "${_lokai_ggml}/src"
  "${_lokai_mmq}"
)
if(_lokai_q2_mmq_tab_enabled)
  target_include_directories(lokai_q4_k_mmq PRIVATE "${LOKAI_MMQ_TAB_ROOT}")
  target_compile_definitions(lokai_q4_k_mmq PRIVATE LOKAI_Q2_MMQ_TAB=1)
  file(STRINGS "${_lokai_mmq}/quantize.cuh" _lokai_mmq_scatter
    REGEX "^void quantize_scatter_mmq_q8_1_cuda")
  if(_lokai_mmq_scatter)
    target_compile_definitions(lokai_q4_k_mmq PRIVATE LOKAI_MMQ_SCATTER=1)
  endif()
endif()
target_compile_options(lokai_q4_k_mmq PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>
)
set_target_properties(lokai_q4_k_mmq PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
)
set_target_properties(ggml-base PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(lokai_q4_k_mmq PRIVATE ggml-base CUDA::cuda_driver)
if(UNIX AND NOT APPLE)
  target_link_options(lokai_q4_k_mmq PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/lokai_q4_k_mmq.exports"
  )
endif()

install(TARGETS lokai_q4_k_mmq
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
