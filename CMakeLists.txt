cmake_minimum_required(VERSION 3.10)
project(icbk_vision LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
message(STATUS "OpenCV version: ${OpenCV_VERSION}")

add_executable(ball_counter src/main.cpp)
target_include_directories(ball_counter PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ball_counter PRIVATE ${OpenCV_LIBS})
