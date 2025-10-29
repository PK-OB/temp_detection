cmake_minimum_required(VERSION 3.10)
project(repellent)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CSS_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# opencv lib
find_package(OpenCV REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})

#  utils lib
add_library(drivers
    src/drivers/camera.cpp
)

target_link_libraries(drivers ${OpenCV_LIBS})

add_library(detect
    src/detect/detector.cpp
)
target_link_libraries(detect drivers ${OpenCV_LIBS})

# execute files
add_executable(app src/main.cpp)
target_link_libraries(app detect)

add_executable(test_image_app src/test_image.cpp)
target_link_libraries(test_image_app ${OpenCV_LIBS})