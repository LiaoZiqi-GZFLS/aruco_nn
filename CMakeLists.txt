cmake_minimum_required(VERSION 3.16)
project(aruco_nn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Standalone mirror of the opencv_contrib module `modules/aruco_nn`.
# Only main-repo OpenCV components are required.
find_package(OpenCV REQUIRED COMPONENTS core geometry imgproc dnn objdetect imgcodecs highgui)

add_library(aruco_nn SHARED
    src/aruco_detector_yn.cpp
    src/detect_stage.cpp
    src/corner_stage.cpp
    src/decode_stage.cpp
    src/refine_stage.cpp
)
target_include_directories(aruco_nn
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(aruco_nn PUBLIC ${OpenCV_LIBS})
# CV_EXPORTS only expands to __declspec(dllexport) when CVAPI_EXPORTS is set,
# as in OpenCV module builds; without it the DLL exports nothing.
target_compile_definitions(aruco_nn PRIVATE CVAPI_EXPORTS)

add_executable(aruco_nn_selfcheck tools/selfcheck.cpp)
target_link_libraries(aruco_nn_selfcheck PRIVATE aruco_nn ${OpenCV_LIBS})

add_executable(detect_aruco_yn samples/detect_aruco_yn.cpp)
target_link_libraries(detect_aruco_yn PRIVATE aruco_nn ${OpenCV_LIBS})

include(GNUInstallDirs)
install(TARGETS aruco_nn
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
