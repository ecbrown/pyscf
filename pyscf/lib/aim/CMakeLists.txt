# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

find_package(Threads REQUIRED)
find_package(LAPACK QUIET)
find_package(HDF5 QUIET COMPONENTS C)

set(AIM_AMALGAMATION_DIR "" CACHE PATH "Directory containing an external hosted AIM C17 source and header")
set(_aim_source_dir "${CMAKE_CURRENT_SOURCE_DIR}")
if(AIM_AMALGAMATION_DIR)
  set(_aim_source_dir "${AIM_AMALGAMATION_DIR}")
  if(NOT EXISTS "${_aim_source_dir}/aim.c" OR NOT EXISTS "${_aim_source_dir}/aim.h")
    message(FATAL_ERROR "AIM_AMALGAMATION_DIR must contain aim.c and aim.h")
  endif()
endif()

set(CMAKE_INCLUDE_CURRENT_DIR OFF)
add_library(aim SHARED "${_aim_source_dir}/aim.c" aim_host_basins.c)

set_target_properties(aim PROPERTIES
  C_STANDARD 17
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR})

target_include_directories(aim BEFORE PUBLIC "${_aim_source_dir}")

if(CMAKE_C_COMPILER_ID STREQUAL "IntelLLVM")
  # icx uses a fast floating-point model unless told otherwise, and aim.h refuses it
  target_compile_options(aim PRIVATE -Werror=vla -Werror -fp-model=precise -ffp-contract=off -Wno-overriding-option)
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(aim PRIVATE -Werror=vla -Werror -ffp-contract=off)
endif()

set(AIM_LINK_LIBS ${BLAS_LIBRARIES} ${OPENMP_C_PROPERTIES} Threads::Threads)
if(UNIX AND NOT APPLE)
  list(APPEND AIM_LINK_LIBS m ${CMAKE_DL_LIBS})
endif()

if(LAPACK_FOUND)
  target_compile_definitions(aim PRIVATE AIM_HAVE_SYSTEM_BLAS_LAPACK=1)
  list(APPEND AIM_LINK_LIBS ${LAPACK_LIBRARIES})
else()
  include(CheckFunctionExists)
  set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
  check_function_exists(dsyev_ AIM_BLAS_HAS_DSYEV)
  unset(CMAKE_REQUIRED_LIBRARIES)
  if(AIM_BLAS_HAS_DSYEV)
    target_compile_definitions(aim PRIVATE AIM_HAVE_SYSTEM_BLAS_LAPACK=1)
  endif()
endif()

if(LAPACK_FOUND AND "${BLAS_LIBRARIES}" MATCHES "libmkl_(intel|gf)_(lp64|ilp64)")
  set(_aim_mkl_int "${CMAKE_MATCH_2}")
  find_path(AIM_MKL_CBLAS_INCLUDE_DIR mkl_cblas.h
    HINTS "$ENV{MKLROOT}" /opt/intel/oneapi/mkl/latest PATH_SUFFIXES include)
  if(AIM_MKL_CBLAS_INCLUDE_DIR)
    include(CheckCSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_INCLUDES "${AIM_MKL_CBLAS_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_LIBRARIES ${AIM_LINK_LIBS})
    if(_aim_mkl_int STREQUAL "ilp64")
      set(CMAKE_REQUIRED_DEFINITIONS -DMKL_ILP64)
    endif()
    unset(AIM_PYSCF_HAS_MKL_BATCH CACHE)
    check_c_source_compiles("#include <mkl_cblas.h>
      int main(void) {
        cblas_dgemm_batch(CblasRowMajor, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        return 0;
      }" AIM_PYSCF_HAS_MKL_BATCH)
    cmake_pop_check_state()
    if(AIM_PYSCF_HAS_MKL_BATCH)
      target_include_directories(aim SYSTEM PRIVATE "${AIM_MKL_CBLAS_INCLUDE_DIR}")
      target_compile_definitions(aim PRIVATE AIM_HAVE_MKL=1 AIM_HAVE_CBLAS_DGEMM_BATCH=1)
      if(_aim_mkl_int STREQUAL "ilp64")
        target_compile_definitions(aim PRIVATE MKL_ILP64 AIM_BLAS_ILP64=1)
      else()
        target_compile_definitions(aim PRIVATE AIM_BLAS_LP64=1)
      endif()
    endif()
  endif()
endif()

if(HDF5_FOUND)
  target_compile_definitions(aim PRIVATE AIM_HAVE_HDF5=1)
  if(HDF5_INCLUDE_DIRS)
    target_include_directories(aim SYSTEM PRIVATE ${HDF5_INCLUDE_DIRS})
  endif()
  if(TARGET HDF5::HDF5)
    list(APPEND AIM_LINK_LIBS HDF5::HDF5)
  else()
    list(APPEND AIM_LINK_LIBS ${HDF5_C_LIBRARIES} ${HDF5_LIBRARIES})
  endif()
endif()

target_link_libraries(aim ${AIM_LINK_LIBS})
