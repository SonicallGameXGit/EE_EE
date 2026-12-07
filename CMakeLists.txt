cmake_minimum_required(VERSION 3.10)
project(EEEE VERSION 1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(libs/raylib)
add_subdirectory(libs/GLM)

add_executable(${PROJECT_NAME}
    src/main.cpp
    # tests/mnist/mnist_training.cpp
    # tests/mnist/mnist_drawing_test.cpp
)

target_link_libraries(${PROJECT_NAME} PRIVATE raylib glm::glm)
target_include_directories(${PROJECT_NAME} PRIVATE include/ libs/raylib/src libs/GLM)
