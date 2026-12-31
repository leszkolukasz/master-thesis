cmake_minimum_required(VERSION 3.18)
project(SpireProjection LANGUAGES C CXX)

# Reuse SPIRE's source lists without building Qt or CGAL surface reconstruction.
set(SPIRE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../external/SPIRE")
set(BUILD_QT_GUI OFF)
set(BUILD_SPIRE_PY OFF)
add_subdirectory("${SPIRE_ROOT}" upstream EXCLUDE_FROM_ALL)
get_directory_property(core DIRECTORY "${SPIRE_ROOT}" DEFINITION SRC_BASE)
get_directory_property(iml DIRECTORY "${SPIRE_ROOT}" DEFINITION SRC_IML)
list(TRANSFORM core PREPEND "${SPIRE_ROOT}/")
list(TRANSFORM iml PREPEND "${SPIRE_ROOT}/")

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(PNG REQUIRED)
find_library(GMP NAMES gmp REQUIRED)
find_library(CBLAS NAMES openblas cblas REQUIRED)
pybind11_add_module(spirepy NO_EXTRAS
    "${SPIRE_ROOT}/src/spirepy.cpp" "${SPIRE_ROOT}/src/generate_spire_image.cpp"
    ${core} ${iml})
target_include_directories(spirepy PRIVATE "${SPIRE_ROOT}/ext_libs/iml-1.0.5/src")
target_compile_definitions(spirepy PRIVATE HAVE_PNG)
target_link_libraries(spirepy PRIVATE PNG::PNG ${GMP} ${CBLAS})
# The bundled IML C sources use free() without including stdlib.h.
target_compile_options(spirepy PRIVATE "$<$<COMPILE_LANGUAGE:C>:-includestdlib.h;-includemath.h;-includestring.h>")
