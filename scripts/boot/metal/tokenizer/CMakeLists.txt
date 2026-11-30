cmake_minimum_required(VERSION 3.16)
project(aiah_metal_tokenizer LANGUAGES C CXX)

if(NOT DEFINED LLAMA_CPP_SOURCE OR NOT EXISTS "${LLAMA_CPP_SOURCE}/CMakeLists.txt")
    message(FATAL_ERROR "Set LLAMA_CPP_SOURCE to the patched llama.cpp runtime source tree")
endif()

# Build llama.cpp as a subproject so this helper links the exact runtime's
# vocab and common-chat implementations instead of maintaining a parallel
# tokenizer or template engine.
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
add_subdirectory("${LLAMA_CPP_SOURCE}" llama-runtime)

add_executable(aiah-metal-tokenizer main.cpp)
target_link_libraries(aiah-metal-tokenizer PRIVATE llama-common llama)
target_compile_features(aiah-metal-tokenizer PRIVATE cxx_std_17)
set_target_properties(aiah-metal-tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
