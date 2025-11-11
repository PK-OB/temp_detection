cmake_minimum_required(VERSION 3.10)
project(WCD_Detection)

# C++17 versiyasidan foydalanish
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenCV kutubxonasini topish
find_package(OpenCV REQUIRED)

# GStreamer (Jetson qurilmasida OpenCV ichida allaqachon mavjud, ammo aniq qo‘shib qo‘yamiz)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GSTREAMER REQUIRED gstreamer-1.0)

# include kataloglarini ro‘yxatga olish
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${GSTREAMER_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/detect
    ${CMAKE_SOURCE_DIR}/src/utils
)

# Manba fayllarni avtomatik yig‘ish
file(GLOB_RECURSE SRC_FILES
    detection.cpp
    src/*.cpp
    src/detect/*.cpp
)

# Bajariladigan fayl (ijro fayl) yaratish
add_executable(detect_cam 
    src/main.cpp
    src/detect/detector.cpp
    src/drivers/camera.cpp
    ${WCD_ADDITIONAL_SRC}
)

# Kutubxonalarni bog‘lash
target_link_libraries(detect_cam
    ${OpenCV_LIBS}
    ${GSTREAMER_LIBRARIES}
    pthread
    gpiod
)

# Xabar chiqarish (diagnostika uchun)
message(STATUS "OpenCV include yo‘llari: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "GStreamer include yo‘llari: ${GSTREAMER_INCLUDE_DIRS}")
message(STATUS "Manba fayllar: ${SRC_FILES}")
message(STATUS "WCD modullari: ${WCD_ADDITIONAL_SRC}")
