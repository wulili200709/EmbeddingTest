cmake_minimum_required(VERSION 3.20)
project(shape_gradient LANGUAGES CXX)

find_package(Python 3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenCV 4.13.0 EXACT REQUIRED COMPONENTS core imgproc)

pybind11_add_module(shape_gradient NO_EXTRAS bindings.cpp
    upstream/src/shape_match.cpp upstream/src/kernels.cpp upstream/src/kernels_avx2.cpp)
target_compile_features(shape_gradient PRIVATE cxx_std_17)
target_include_directories(shape_gradient PRIVATE upstream/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(shape_gradient PRIVATE ${OpenCV_LIBS})
target_compile_definitions(shape_gradient PRIVATE SM_HAVE_AVX2=1)
if(MSVC)
    target_compile_options(shape_gradient PRIVATE /utf-8 /fp:strict /bigobj)
    set_source_files_properties(upstream/src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
    set_source_files_properties(upstream/src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-ffp-contract=off")
endif()
install(TARGETS shape_gradient LIBRARY DESTINATION . RUNTIME DESTINATION .)
