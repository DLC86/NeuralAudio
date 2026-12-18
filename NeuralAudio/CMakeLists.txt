set(CMAKE_CXX_STANDARD 20)

add_definitions(-DNAM_SAMPLE_FLOAT)
add_definitions(-DDSP_SAMPLE_FLOAT)

option(BUILD_RTNEURAL "Build RTNeural" ON)
if(BUILD_RTNEURAL)
    message(STATUS "Building RTNeural models")
    add_definitions(-DBUILD_RTNEURAL)

	option(BUILD_STATIC_RTNEURAL "Build Static RTNeural" OFF)
	if(BUILD_STATIC_RTNEURAL)
		message(STATUS "Building static RTNeural models")
		add_definitions(-DBUILD_STATIC_RTNEURAL)
	else()
		message(STATUS "NOT Building static RTNeural models")
	endif()
else()
	message(STATUS "NOT Building RTNeural models")
endif()

option(BUILD_NAMCORE "Build NAM Core" ON)
if(BUILD_NAMCORE)
	message(STATUS "Building NAM Core implementation")
	add_definitions(-DBUILD_NAMCORE)

	option(NAM_USE_INLINE_GEMM "Use inline matrix multiplications in NAM Core" OFF)
	if(NAM_USE_INLINE_GEMM)
		message(STATUS "Using NAM Core inline matrix multiplications")
		add_definitions(-DNAM_USE_INLINE_GEMM)
	else()
		message(STATUS "NOT using NAM Core inline matrix multiplications")
	endif()

	option(NAM_ENABLE_A2_FAST "Use NAM A2 fast-path WaveNet" ON)
	if(NAM_ENABLE_A2_FAST)
		message(STATUS "Using NAM A2 fast-path WaveNet")
		add_definitions(-DNAM_ENABLE_A2_FAST)

		set(NAM_A2_RING_MODE "1" CACHE STRING "Ring-buffer strategy")
		add_definitions(-DNAM_A2_RING_MODE=${NAM_A2_RING_MODE})
		message(STATUS "Ring-buffer strategy is: ${NAM_A2_RING_MODE}")
	else()
		message(STATUS "NOT using NAM A2 fast-path WaveNet")
	endif()
else()
	message(STATUS "NOT Building NAM Core implementation")
endif()

option(BUILD_INTERNAL_STATIC_WAVENET "Build Internal static WaveNet models" ON)
if(BUILD_INTERNAL_STATIC_WAVENET)
    message(STATUS "Building Internal static WaveNet models")
    add_definitions(-DBUILD_INTERNAL_STATIC_WAVENET)
else()
    message(STATUS "NOT building Internal static WaveNet models")
endif()

# Compile the new internal static A2 engine alongside the shared Core.
# Hosts can explicitly select NAMCore, or build without the static engine.
option(DEFAULT_STANDARD_A2_NAMCORE "Prefer the shared NAM Core for standard A2 unless the host explicitly selects the internal backend" ON)
if(BUILD_NAMCORE AND DEFAULT_STANDARD_A2_NAMCORE)
    add_definitions(-DDEFAULT_STANDARD_A2_NAMCORE)
endif()
option(BUILD_STATIC_INTERNAL_NAMA2 "Build Internal static A2 WaveNet models" ON)
if(BUILD_STATIC_INTERNAL_NAMA2)
    message(STATUS "Building Internal static A2 WaveNet models")
    add_definitions(-DBUILD_STATIC_INTERNAL_NAMA2)
else()
    message(STATUS "NOT building Internal static A2 WaveNet models")
endif()

if(MSVC)
	set(MULTIFRAME_8X8_CONVOLUTION "8" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")
else()
	if (CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|arm64)")
		if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "15.0")
			set(MULTIFRAME_8X8_CONVOLUTION "4" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")
		elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL  "21.0")
			set(MULTIFRAME_8X8_CONVOLUTION "4" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")
		endif()
	else()
		if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "16.0")
			set(MULTIFRAME_8X8_CONVOLUTION "4" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")
		elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL  "21.0")
			set(MULTIFRAME_8X8_CONVOLUTION "8" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")
		endif()
	endif()
endif()

# Set default to 0 (automatic) if it isn't already set
set(MULTIFRAME_8X8_CONVOLUTION "0" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")

if(MULTIFRAME_8X8_CONVOLUTION GREATER 0)
    message(STATUS "Multi-frame convolution frames: ${MULTIFRAME_8X8_CONVOLUTION}")
    add_definitions(-DMULTIFRAME_8X8_CONVOLUTION=${MULTIFRAME_8X8_CONVOLUTION})
else()
    message(STATUS "Multi-frame convolution frames: automatic (8 with AVX, otherwise 4)")
endif()

set(WAVENET_MATH "FastMath" CACHE STRING "WaveNet math functions")
add_definitions(-DWAVENET_MATH=${WAVENET_MATH})
message(STATUS "WaveNet math is: ${WAVENET_MATH}")

option(BUILD_INTERNAL_STATIC_LSTM "Build Internal static LSTM models" OFF)
if(BUILD_INTERNAL_STATIC_LSTM)
    message(STATUS "Building Internal static LSTM models")
    add_definitions(-DBUILD_INTERNAL_STATIC_LSTM)
else()
    message(STATUS "NOT building Internal static LSTM models")
endif()

set(LSTM_MATH "FastMath" CACHE STRING "LSTM math functions")
add_definitions(-DLSTM_MATH=${LSTM_MATH})
message(STATUS "LSTM math is: ${LSTM_MATH}")

set(DEFAULT_QUALITY_SCALE "1.0" CACHE STRING "Default model quality scale factor")

add_definitions(-DDEFAULT_QUALITY_SCALE=${DEFAULT_QUALITY_SCALE})

message(STATUS "Default model quality scale factor is: ${DEFAULT_QUALITY_SCALE}")

set(DEFAULT_INPUT_DBU "12" CACHE STRING "Default dBu level for input scaling")

add_definitions(-DDEFAULT_INPUT_DBU=${DEFAULT_INPUT_DBU})

message(STATUS "Default input dBu is: ${DEFAULT_INPUT_DBU}")

set(WAVENET_FRAMES "64" CACHE STRING "WaveNet frame size")

add_definitions(-DWAVENET_MAX_NUM_FRAMES=${WAVENET_FRAMES})

message(STATUS "WaveNet frame size is: ${WAVENET_FRAMES}")

set(BUFFER_PADDING "24" CACHE STRING "Convolution buffer padding size")

add_definitions(-DLAYER_ARRAY_BUFFER_PADDING=${BUFFER_PADDING})

message(STATUS "Convolution buffer padding size: ${BUFFER_PADDING}")

if (MSVC)
	set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /bigobj")
endif()

set(SOURCES
	NeuralModel.h
	NeuralModel.cpp
	NeuralModelImpl.h
	NAMModel.h
	RTNeuralModel.h
	RTNeuralLoader.cpp
	RTNeuralLoader.h
	Activation.h
	ChannelBuffer.h
	MatMul.h
	Conv1D.h
	Conv1DDynamic.h
	Dense.h
	DenseDynamic.h
	WaveNet.h
	WaveNetDynamic.h
	LSTM.h
	LSTMDynamic.h
	InternalModel.h
	LinearModel.h
	CompositeModel.h
	SequentialModel.h
	TemplateHelper.h)

# PNAM uses one patched NAM Core instance. These upstream-pinned patches
# install per-sample coefficient interpolation within the existing convolutions.
option(BUILD_PNAM "Build portable PNAM runtime" ON)
if(BUILD_NAMCORE AND BUILD_PNAM)
    set(PNAM_CORE_PATH "${CMAKE_CURRENT_LIST_DIR}/../deps/NeuralAmpModelerCore")
    set(PNAM_SMOOTH_PATCH "${CMAKE_CURRENT_LIST_DIR}/../patches/core-hyperwavenet-single-weight-smoothing.patch")
    if(NOT EXISTS "${PNAM_CORE_PATH}/NAM/kernel_weight_smoothing.h")
        execute_process(
            COMMAND git -C "${PNAM_CORE_PATH}" apply --reverse --check "${PNAM_SMOOTH_PATCH}"
            RESULT_VARIABLE PNAM_SMOOTH_INSTALLED OUTPUT_QUIET ERROR_QUIET)
        if(NOT PNAM_SMOOTH_INSTALLED EQUAL 0)
            execute_process(
                COMMAND git -C "${PNAM_CORE_PATH}" apply --check "${PNAM_SMOOTH_PATCH}"
                RESULT_VARIABLE PNAM_PATCH_OK ERROR_VARIABLE PNAM_PATCH_ERROR)
            if(NOT PNAM_PATCH_OK EQUAL 0)
                message(FATAL_ERROR "PNAM smoothing baseline patch cannot apply: ${PNAM_PATCH_ERROR}")
            endif()
            execute_process(
                COMMAND git -C "${PNAM_CORE_PATH}" apply "${PNAM_SMOOTH_PATCH}"
                RESULT_VARIABLE PNAM_APPLY_OK)
            if(NOT PNAM_APPLY_OK EQUAL 0)
                message(FATAL_ERROR "PNAM smoothing baseline patch failed")
            endif()
        endif()
    endif()

    # PNAM patch scripts execute on the build host, not on the target.
    # Cross toolchains may restrict program searches to the target sysroot.
    if(CMAKE_CROSSCOMPILING AND NOT Python3_EXECUTABLE)
        find_program(PNAM_HOST_PYTHON NAMES python3 NO_CMAKE_FIND_ROOT_PATH REQUIRED)
        set(Python3_EXECUTABLE "${PNAM_HOST_PYTHON}")
    endif()
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/../patches/apply-direct-kernel-smoothing.py"
                "${PNAM_CORE_PATH}"
        RESULT_VARIABLE PNAM_DIRECT_RESULT
        OUTPUT_VARIABLE PNAM_DIRECT_OUTPUT ERROR_VARIABLE PNAM_DIRECT_ERROR)
    if(NOT PNAM_DIRECT_RESULT EQUAL 0)
        message(FATAL_ERROR "PNAM direct-kernel patch failed: ${PNAM_DIRECT_ERROR}")
    endif()
    message(STATUS "${PNAM_DIRECT_OUTPUT}")
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/../patches/apply-neuralaudio-fast-smoothing.py"
                "${PNAM_CORE_PATH}"
        RESULT_VARIABLE PNAM_A2_RESULT
        OUTPUT_VARIABLE PNAM_A2_OUTPUT ERROR_VARIABLE PNAM_A2_ERROR)
    if(NOT PNAM_A2_RESULT EQUAL 0)
        message(FATAL_ERROR "PNAM A2 fast-kernel smoothing patch failed: ${PNAM_A2_ERROR}")
    endif()
    message(STATUS "${PNAM_A2_OUTPUT}")
    # Optional, off by default: ParametricModel::PrepareControlValues/CommitPrepared, for hosts
    # that run the hypernetwork on a control thread (PNAM.md). Off, nothing is patched or compiled.
    option(PNAM_PRECOMPUTED_CONDITIONING "Let hosts run the PNAM hypernetwork off the audio thread" OFF)
    if(PNAM_PRECOMPUTED_CONDITIONING)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/../patches/apply-precomputed-conditioning.py"
                    "${PNAM_CORE_PATH}"
            RESULT_VARIABLE PNAM_PRE_RESULT
            OUTPUT_VARIABLE PNAM_PRE_OUTPUT ERROR_VARIABLE PNAM_PRE_ERROR)
        if(NOT PNAM_PRE_RESULT EQUAL 0)
            message(FATAL_ERROR "PNAM precomputed-conditioning patch failed: ${PNAM_PRE_ERROR}")
        endif()
        message(STATUS "${PNAM_PRE_OUTPUT}")
    endif()
endif()

# Clang in the MSVC ABI defines _MSC_VER but, unlike cl.exe, requires the
# AVX2/FMA target attribute on each intrinsic-using function. Keep the CPU
# detection and scalar/NEON paths at the baseline ISA: enabling /arch:AVX2
# globally would defeat the core's runtime dispatch on older x86 CPUs.
# Apply this compatibility fix to the pinned core even when PNAM is disabled.
if(BUILD_NAMCORE AND NAM_ENABLE_A2_FAST AND MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(A2_SIMD_HEADER "${CMAKE_CURRENT_LIST_DIR}/../deps/NeuralAmpModelerCore/NAM/wavenet/a2_simd.h")
    if(EXISTS "${A2_SIMD_HEADER}")
        file(READ "${A2_SIMD_HEADER}" A2_SIMD_SOURCE)
        set(A2_SIMD_OLD [=[#include <intrin.h>
#define NAM_A2_TURBO_TARGET __declspec(noinline)]=])
        set(A2_SIMD_NEW [=[#include <intrin.h>
#if defined(__clang__)
#define NAM_A2_TURBO_TARGET __attribute__((target("avx2,fma"), noinline))
#else
#define NAM_A2_TURBO_TARGET __declspec(noinline)
#endif]=])
        string(FIND "${A2_SIMD_SOURCE}" "${A2_SIMD_OLD}" A2_SIMD_OFFSET)
        if(NOT A2_SIMD_OFFSET EQUAL -1)
            string(REPLACE "${A2_SIMD_OLD}" "${A2_SIMD_NEW}" A2_SIMD_SOURCE "${A2_SIMD_SOURCE}")
            file(WRITE "${A2_SIMD_HEADER}" "${A2_SIMD_SOURCE}")
            message(STATUS "Fixed A2 AVX2/FMA function attributes for ClangCL")
        endif()
    endif()
endif()

if(BUILD_NAMCORE)
    file(GLOB NAM_SOURCES CONFIGURE_DEPENDS
        ../deps/NeuralAmpModelerCore/NAM/*.cpp
        ../deps/NeuralAmpModelerCore/NAM/*/*.cpp)
endif()

option(BUILD_PNAM "Build portable PNAM runtime" ON)
if(BUILD_PNAM)
    if(NOT BUILD_NAMCORE OR NOT NAM_ENABLE_A2_FAST)
        message(FATAL_ERROR "BUILD_PNAM requires BUILD_NAMCORE and NAM_ENABLE_A2_FAST")
    endif()
    list(APPEND SOURCES ParametricModel.cpp ParametricModel.h)
    add_definitions(-DBUILD_PNAM)
endif()

add_library(NeuralAudio OBJECT ${SOURCES} ${NAM_SOURCES})
target_compile_features(NeuralAudio PUBLIC cxx_std_20)
target_compile_definitions(NeuralAudio PRIVATE EIGEN_MPL2_ONLY=1 EIGEN_NO_DEBUG=1)
if(BUILD_PNAM)
    target_compile_definitions(NeuralAudio PUBLIC BUILD_PNAM=1)
    if(PNAM_PRECOMPUTED_CONDITIONING)
        target_compile_definitions(NeuralAudio PUBLIC PNAM_PRECOMPUTED_CONDITIONING=1)
    endif()
endif()

# From project() in the top-level CMakeLists.txt. Not CMAKE_PROJECT_VERSION, which is the including project's version.
if(NeuralAudio_VERSION)
	target_compile_definitions(NeuralAudio PRIVATE NEURALAUDIO_VERSION="${NeuralAudio_VERSION}")
endif()

target_include_directories(NeuralAudio PUBLIC ..)
target_include_directories(NeuralAudio SYSTEM PRIVATE ../deps/NeuralAmpModelerCore)
target_include_directories(NeuralAudio SYSTEM PRIVATE ../deps/RTNeural)
target_include_directories(NeuralAudio SYSTEM PRIVATE ../deps/math_approx)
target_include_directories(NeuralAudio SYSTEM PUBLIC ../deps/eigen)

# Not SYSTEM, since that would make the compiler prefer the older copy of json that RTNeural adds to the include path
target_include_directories(NeuralAudio PUBLIC ../deps/json)

set_property(TARGET NeuralAudio PROPERTY POSITION_INDEPENDENT_CODE ON)

if(BUILD_RTNEURAL)
	# RTNeural asks for CMake 3.5, which CMake 3.31+ warns about. Treat it as 3.10 for RTNeural only (CMake 4.0+).
	function(neuralaudio_add_rtneural)
		set(CMAKE_POLICY_VERSION_MINIMUM 3.10)
		add_subdirectory(../deps/RTNeural RTNeural)
	endfunction()
	neuralaudio_add_rtneural()

	target_link_libraries(NeuralAudio LINK_PUBLIC RTNeural)

	# RTNeural includes its own copy of json by relative path. Including ours first makes it use that instead.
	target_precompile_headers(RTNeural PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../deps/json/json.hpp)

	# Replace RTNeural's own copy of Eigen with ours, so that everything is built with the same version
	foreach(INCLUDE_PROPERTY INCLUDE_DIRECTORIES INTERFACE_INCLUDE_DIRECTORIES)
		get_target_property(RTNEURAL_INCLUDES RTNeural ${INCLUDE_PROPERTY})
		list(FILTER RTNEURAL_INCLUDES EXCLUDE REGEX "modules/Eigen")
		set_target_properties(RTNeural PROPERTIES ${INCLUDE_PROPERTY} "${RTNEURAL_INCLUDES}")
	endforeach()

	target_include_directories(RTNeural SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../deps/eigen)
endif()
add_subdirectory(../deps/math_approx math_approx)
target_link_libraries(NeuralAudio LINK_PUBLIC math_approx)

# The shared core uses std::thread even when precomputed PNAM conditioning
# is disabled. Publish the thread dependency to every consumer of this
# OBJECT library (ModelTest, PNAM tests, C API and downstream hosts).
function(neuralaudio_configure_threads)
    # Some cross-toolchains use static-library try_compile checks; those
    # cannot prove that the target linker actually resolves pthread symbols.
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(THREADS_PREFER_PTHREAD_FLAG TRUE)
    find_package(Threads REQUIRED)
    target_link_libraries(NeuralAudio LINK_PUBLIC Threads::Threads)
    if(CMAKE_CROSSCOMPILING)
        include(CheckCXXSourceCompiles)
        list(APPEND CMAKE_REQUIRED_LIBRARIES Threads::Threads)
        check_cxx_source_compiles([=[
            #include <thread>
            int main() {
                std::thread worker([] {});
                worker.join();
                return 0;
            }
        ]=] NEURALAUDIO_TARGET_THREAD_LINK_OK)
        if(NOT NEURALAUDIO_TARGET_THREAD_LINK_OK)
            message(FATAL_ERROR "The target toolchain cannot link std::thread with Threads::Threads")
        endif()
    endif()
endfunction()
neuralaudio_configure_threads()

# Convolution, for Linear models. Public, so that projects using NeuralAudio can use AudioDsp too. Skipped if the including
# project has already added it.
if(NOT TARGET AudioDsp)
	add_subdirectory(../deps/AudioDsp AudioDsp)
endif()
target_link_libraries(NeuralAudio LINK_PUBLIC AudioDsp)

source_group(NeuralAudio FILES ${SOURCES})
source_group(NAM FILES ${NAM_SOURCES})

