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

add_library(qtaim SHARED QTAIM.c qtaim_host_basins.c)

set_target_properties(qtaim PROPERTIES
  C_STANDARD 17
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR})

target_include_directories(qtaim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  target_compile_options(qtaim PRIVATE -Werror=vla)
endif()

set(QTAIM_LINK_LIBS ${BLAS_LIBRARIES} ${OPENMP_C_PROPERTIES} Threads::Threads)
if(UNIX AND NOT APPLE)
  list(APPEND QTAIM_LINK_LIBS m)
endif()

if(LAPACK_FOUND)
  target_compile_definitions(qtaim PRIVATE QTAIM_HAVE_SYSTEM_BLAS_LAPACK=1)
  list(APPEND QTAIM_LINK_LIBS ${LAPACK_LIBRARIES})
else()
  include(CheckFunctionExists)
  set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
  check_function_exists(dsyev_ QTAIM_BLAS_HAS_DSYEV)
  unset(CMAKE_REQUIRED_LIBRARIES)
  if(QTAIM_BLAS_HAS_DSYEV)
    target_compile_definitions(qtaim PRIVATE QTAIM_HAVE_SYSTEM_BLAS_LAPACK=1)
  endif()
endif()

target_link_libraries(qtaim ${QTAIM_LINK_LIBS})
