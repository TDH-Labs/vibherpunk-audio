cmake_minimum_required(VERSION 3.22.1)
project(vibherpunk_opus C)

include(FetchContent)

set(OPUS_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(OPUS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(OPUS_BUILD_SHARED_LIBRARY OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    opus
    URL https://downloads.xiph.org/releases/opus/opus-1.5.2.tar.gz
    URL_HASH SHA256=65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1
)
FetchContent_MakeAvailable(opus)

add_library(vibherpunk_opus SHARED opus_jni.c)

target_include_directories(vibherpunk_opus PRIVATE
    ${opus_SOURCE_DIR}/include
)

target_link_libraries(vibherpunk_opus PRIVATE
    opus
    log
)
