cmake_minimum_required(VERSION 3.12)


# VERSION SETTING

if (NOT DEFINED HECATE_VERSION_MAJOR)
  set(HECATE_VERSION_MAJOR 0)
endif ()

if (NOT DEFINED HECATE_VERSION_MINOR)
  set(HECATE_VERSION_MINOR 1)
endif ()

if (NOT DEFINED HECATE_VERSION_PATCH)
  set(HECATE_VERSION_PATCH 0)
endif ()

if (NOT DEFINED HECATE_VERSION_SUFFIX)
  set(HECATE_VERSION_SUFFIX git)
endif ()

if (NOT PACKAGE_VERSION)
  set(PACKAGE_VERSION
    "${HECATE_VERSION_MAJOR}.${HECATE_VERSION_MINOR}.${HECATE_VERSION_PATCH}${HECATE_VERSION_SUFFIX}")
endif()

# PROJECT SETTING

project(HECATE
  VERSION ${HECATE_VERSION_MAJOR}.${HECATE_VERSION_MINOR}.${HECATE_VERSION_PATCH}
  LANGUAGES CXX C CUDA)


# CXX BUILD SETTING

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_SHARED_LINKER_FLAGS "-Wl,--no-undefined")

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "No build type selected, default to Release")
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (default Release)" FORCE)
endif()

string(TOUPPER "${CMAKE_BUILD_TYPE}" uppercase_CMAKE_BUILD_TYPE)

if (CMAKE_BUILD_TYPE AND
    NOT uppercase_CMAKE_BUILD_TYPE MATCHES "^(DEBUG|RELEASE|RELWITHDEBINFO|MINSIZEREL)$")
  message(FATAL_ERROR "Invalid value for CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")
endif()

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# set(CMAKE_BUILD_TYPE Debug)

#CUDA setting
#
# This distribution SPLITS the CUDA toolkit: nvcc lives in
# /usr/lib/nvidia-cuda-toolkit/bin while the headers are packaged into
# /usr/include. FindCUDAToolkit derives the include directory as <nvcc>/../include,
# which therefore does not exist, and the configure dies with
# "Could NOT find CUDAToolkit (missing: CUDAToolkit_INCLUDE_DIRECTORIES)".
#
# The module only GUESSES that directory `if(NOT CUDAToolkit_INCLUDE_DIRECTORIES)`,
# so locating the header ourselves and pre-seeding the variable makes it skip the
# guess. Library discovery is untouched -- only the header path was wrong.
# CUDAToolkit_TARGET_DIR is the lever: the module defaults it to the directory
# above nvcc `if(NOT CUDAToolkit_TARGET_DIR)`, then looks for
# <TARGET_DIR>/include/cuda_runtime.h. Point it at the prefix that actually holds
# the header and the module's own logic does the rest. (Pre-seeding
# CUDAToolkit_INCLUDE_DIRECTORIES instead does not work -- the module unsets it.)
if(NOT CUDAToolkit_TARGET_DIR)
  find_path(VFHE_CUDA_INCLUDE_DIR cuda_runtime.h
            HINTS ${CUDAToolkit_ROOT} $ENV{CUDA_PATH} /usr/local/cuda
            PATH_SUFFIXES include)
  if(VFHE_CUDA_INCLUDE_DIR)
    get_filename_component(CUDAToolkit_TARGET_DIR "${VFHE_CUDA_INCLUDE_DIR}" DIRECTORY)
    message(STATUS "CUDA headers: ${VFHE_CUDA_INCLUDE_DIR} "
                   "(toolkit target dir: ${CUDAToolkit_TARGET_DIR})")
  endif()
endif()
find_package(CUDAToolkit REQUIRED)

# PACKAGE SETTING
find_package(MLIR REQUIRED CONFIG)
find_package(SEAL 4.1 QUIET CONFIG)
# find_package(HEaaN REQUIRED CONFIG)
find_package(HEaaN)
find_package(HEonGPU)
find_package(OpenMP)

# ---- GMP ------------------------------------------------------------------
#
# libff's bigint.hpp includes <gmp.h>, so every target that touches the lattice
# prover needs it. On a host where the compiler is a self-contained toolchain
# rather than the distribution's, GMP lives in that toolchain's sysroot and is on
# NO default search path -- so the build only worked if CPATH and LIBRARY_PATH
# happened to be exported in the shell. That is not a build configuration: a fresh
# shell, an IDE, or CI would each fail on `gmp.h: No such file`, and the failure
# points at libff rather than at the missing environment.
#
# Discovered here instead, and carried by an INTERFACE target so every consumer
# picks up the include directory and the absolute library paths together. On a
# machine with a system GMP the find_* calls resolve without any hint and this is
# a no-op. Seeded from SYSROOT -- the same env var the README already has callers
# export for stage 2a -- so there is exactly one sysroot variable in this build,
# not two.
set(VFHE_SYSROOT "$ENV{SYSROOT}" CACHE PATH
    "Sysroot to search for GMP/OpenSSL/procps when not on a default path")

find_path(VFHE_GMP_INCLUDE_DIR gmp.h
  HINTS ${VFHE_SYSROOT}
  PATH_SUFFIXES usr/include/${CMAKE_LIBRARY_ARCHITECTURE} usr/include include)
find_library(VFHE_GMP_LIBRARY NAMES gmp
  HINTS ${VFHE_SYSROOT}
  PATH_SUFFIXES usr/lib/${CMAKE_LIBRARY_ARCHITECTURE} usr/lib lib lib64)
find_library(VFHE_GMPXX_LIBRARY NAMES gmpxx
  HINTS ${VFHE_SYSROOT}
  PATH_SUFFIXES usr/lib/${CMAKE_LIBRARY_ARCHITECTURE} usr/lib lib lib64)

if(NOT VFHE_GMP_INCLUDE_DIR OR NOT VFHE_GMP_LIBRARY OR NOT VFHE_GMPXX_LIBRARY)
  message(FATAL_ERROR
    "gmp/gmpxx not found (VFHE_SYSROOT='${VFHE_SYSROOT}'; searched "
    "usr/include(/${CMAKE_LIBRARY_ARCHITECTURE}), include, and "
    "usr/lib(/${CMAKE_LIBRARY_ARCHITECTURE}), lib, lib64 under it, plus the "
    "default system paths). Export SYSROOT to the prefix that contains gmp.h "
    "and libgmp*.so before running cmake, or install gmp/gmpxx into a default "
    "system path.")
endif()

# The same sysroot holds the other libraries the prover links by bare name --
# libcrypto and libprocps -- and they are equally invisible without
# LIBRARY_PATH. Resolved to absolute paths for the same reason: a link line that
# depends on the caller's environment is not a build configuration. Required --
# no silent bare-name fallback -- because a bare fallback is what turned this
# exact problem into a late, confusing link-time error the first time around.
foreach(_vfhe_lib crypto procps)
  string(TOUPPER "${_vfhe_lib}" _vfhe_LIB)
  find_library(VFHE_${_vfhe_LIB}_LIBRARY NAMES ${_vfhe_lib}
    HINTS ${VFHE_SYSROOT}
    PATH_SUFFIXES usr/lib/${CMAKE_LIBRARY_ARCHITECTURE} usr/lib lib lib64)
  if(NOT VFHE_${_vfhe_LIB}_LIBRARY)
    message(FATAL_ERROR
      "lib${_vfhe_lib} not found (VFHE_SYSROOT='${VFHE_SYSROOT}'; searched "
      "usr/lib(/${CMAKE_LIBRARY_ARCHITECTURE}), lib, lib64 under it, plus the "
      "default system paths). Export SYSROOT to the prefix that contains "
      "lib${_vfhe_lib}.so before running cmake, or install it into a default "
      "system path.")
  endif()
endforeach()

# libgomp is deliberately exempt from the hard failure above: it is not
# supposed to live under a sysroot at all. A GCC install's own internal lib
# directory (e.g. /usr/lib/gcc/x86_64-linux-gnu/13/libgomp.so) carries the
# unversioned dev symlink, and the compiler driver puts that directory on its
# own implicit search path -- clang and gcc both resolve a bare -lgomp from
# there without any help from CMAKE_LIBRARY_PATH or VFHE_SYSROOT. The system
# runtime package typically installs only the versioned libgomp.so.1 (no
# unversioned symlink), which find_library() will not match by design, so
# *not* finding it here is the expected, common case, not a misconfiguration.
find_library(VFHE_GOMP_LIBRARY NAMES gomp
  HINTS ${VFHE_SYSROOT}
  PATH_SUFFIXES usr/lib/${CMAKE_LIBRARY_ARCHITECTURE} usr/lib lib lib64)
if(NOT VFHE_GOMP_LIBRARY)
  message(STATUS "libgomp not found under VFHE_SYSROOT/default paths as "
                 "libgomp.so (expected -- it normally has no unversioned dev "
                 "symlink there); linking bare -lgomp and relying on the "
                 "compiler driver's own runtime search path to resolve it")
  set(VFHE_GOMP_LIBRARY "gomp" CACHE STRING
      "Fallback bare link name for gomp -- resolved by the compiler driver, not VFHE_SYSROOT" FORCE)
endif()

add_library(vfhe_gmp INTERFACE)
message(STATUS "GMP: ${VFHE_GMP_LIBRARY} (headers: ${VFHE_GMP_INCLUDE_DIR})")
target_include_directories(vfhe_gmp INTERFACE ${VFHE_GMP_INCLUDE_DIR})
target_link_libraries(vfhe_gmp INTERFACE ${VFHE_GMP_LIBRARY} ${VFHE_GMPXX_LIBRARY})
# The shared objects live beside the archives and are equally off the default
# path, so record an RPATH; otherwise the binaries build and then fail to start
# on libgmpxx.so.
get_filename_component(_vfhe_gmp_libdir "${VFHE_GMP_LIBRARY}" DIRECTORY)
target_link_options(vfhe_gmp INTERFACE
                    "LINKER:-rpath,${_vfhe_gmp_libdir}")
# Hand the sysroot's own search directory to the linker as well, so any library
# still referenced by bare name resolves without LIBRARY_PATH.
target_link_directories(vfhe_gmp INTERFACE ${_vfhe_gmp_libdir})

# MLIR SETTING

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/modules")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(AddHecate)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)
include_directories(${PROTOBUF_INCLUDE_DIR})
# include_directories(${HEAAN_INCLUDE_DIR})

link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

# HECATE DIRECTORY

add_compile_options(-fno-rtti)
add_compile_options(-fno-exceptions)
add_compile_options(-fPIC)
add_definitions (-DMEM_CHECK)

add_subdirectory (include/hecate)
add_subdirectory (lib)
add_subdirectory (tools)
add_subdirectory (tests)

# get_target_property(HEAAN_INCLUDE_DIR HEaaN::HEaaN INTERFACE_INCLUDE_DIRECTORIES)

enable_testing()

# Set LLVM_EXTERNAL_LIT if using installed MLIR
if(NOT LLVM_EXTERNAL_LIT)
  find_program(LLVM_EXTERNAL_LIT "llvm-lit"
    HINTS "${MLIR_ROOT}/bin"
          ENV PATH
    NO_DEFAULT_PATH
  )
  if(NOT LLVM_EXTERNAL_LIT)
    message(WARNING "llvm-lit not found, attempting to use lit")
    find_program(LLVM_EXTERNAL_LIT "lit" REQUIRED)
  endif()
endif()

# Find FileCheck
find_program(FILECHECK_EXE FileCheck
  HINTS "${MLIR_ROOT}/bin"
        ENV PATH
  NO_DEFAULT_PATH
)
if(NOT FILECHECK_EXE)
  message(FATAL_ERROR "FileCheck not found. Please ensure it is installed and in your PATH.")
endif()
