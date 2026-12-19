cmake_minimum_required(VERSION 3.16)
project(groundingvln_rtabmap_rgbd_server LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_executable(rtabmap_rgbd_server main.cpp)
target_link_libraries(rtabmap_rgbd_server PRIVATE Threads::Threads)
set(RGBD_INCLUDE_DIRS "" CACHE STRING "Include paths for a relocated dependency bundle")
set(RGBD_LIBRARIES "" CACHE STRING "Libraries for a relocated dependency bundle")
if(RGBD_INCLUDE_DIRS OR RGBD_LIBRARIES)
    if(NOT RGBD_INCLUDE_DIRS OR NOT RGBD_LIBRARIES)
        message(FATAL_ERROR "Set both RGBD_INCLUDE_DIRS and RGBD_LIBRARIES")
    endif()
    target_include_directories(rtabmap_rgbd_server SYSTEM PRIVATE ${RGBD_INCLUDE_DIRS})
    target_link_libraries(rtabmap_rgbd_server PRIVATE ${RGBD_LIBRARIES})
else()
    find_package(RTABMap REQUIRED COMPONENTS core utilite)
    find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)
    find_package(nlohmann_json REQUIRED)
    target_link_libraries(rtabmap_rgbd_server PRIVATE
        rtabmap::core rtabmap::utilite ${OpenCV_LIBS} nlohmann_json::nlohmann_json)
endif()
target_compile_options(rtabmap_rgbd_server PRIVATE -Wall -Wextra -Wpedantic)

install(TARGETS rtabmap_rgbd_server RUNTIME DESTINATION bin)
