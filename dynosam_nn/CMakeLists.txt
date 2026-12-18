cmake_minimum_required(VERSION 3.17 FATAL_ERROR)

# project(dynosam_nn LANGUAGES C CXX CUDA)
project(dynosam_nn LANGUAGES C CXX)

set(CMAKE_C_FLAGS "-Wall -Wextra  -O3")
set(CMAKE_CXX_FLAGS "-Wall -Wextra -O3")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
    -O3
  )
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

find_package(MPI REQUIRED)
find_package(dynosam_common REQUIRED)
find_package(dynosam_sensors REQUIRED)
find_package(dynosam_core REQUIRED)
find_package(dynosam_cv REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(pybind11 REQUIRED)
find_package(Python3 3.10 COMPONENTS Interpreter Development REQUIRED)
find_package(Boost REQUIRED python3 numpy3)

find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)


option(DYNOSAM_NN_USE_TRT "Build with TensorRT" ON)

find_package(CUDAToolkit)
find_package(TensorRT COMPONENTS onnxparser infer_plugin)

include(CheckLanguage)

# This was added when testing on ORIN under jp7. For some reason we end up with cuda versions
# 12 (under usr/cuda) and 13 (under usr/local/cuda). We want to compile with 13 (at least on jp7)
# so it matches with the cuda compataible with the actual hardware and below is the temporary solution
# i.e explicitly point it to the user installed cuda. This seems like a pretty silly way to do it.
# but also maybe its better to always use the user installed version?
# Prefer the CUDA toolkit installed under /usr/local/cuda.
if(NOT DEFINED CMAKE_CUDA_COMPILER)
    if(EXISTS "/usr/local/cuda/bin/nvcc")
        set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc"
            CACHE FILEPATH "CUDA compiler")
    endif()
endif()

check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)

    find_package(CUDAToolkit REQUIRED)

    message(WARNING
        "Found CUDA ${CUDAToolkit_VERSION} "
        "at ${CUDAToolkit_ROOT}: ${CMAKE_CUDA_COMPILER}")
endif()

set(ENABLE_TENSORRT_CXX_VALUE 1)
if(DYNOSAM_NN_USE_TRT AND (NOT CUDAToolkit_FOUND OR NOT TensorRT_FOUND))
  message(WARNING "TensorRT is required for inference to run!")
  if(NOT CUDAToolkit_FOUND)
    message(WARNING "Missing CUDAToolkit")
  endif()
  if(NOT TensorRT_FOUND)
    message(WARNING "Missing TensorRT")
  endif()
  set(ENABLE_TENSORRT_CXX_VALUE 0)
elseif(NOT DYNOSAM_NN_USE_TRT)
  message(WARNING "Disabling TensorRT! Inference will not work!")
  set(ENABLE_TENSORRT_CXX_VALUE 0)
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" SYSTEM_ARCH_LOWER)

# set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc"
#     CACHE FILEPATH "CUDA compiler")

enable_language(CUDA)

## --- 1. Detect and Set CUDA Architecture ---
if (SYSTEM_ARCH_LOWER MATCHES "^(x86_64|amd64)$")
    # Case 1: Standard Desktop/Server (x86_64)
    # Use 'all' to target the maximum number of modern GPUs, relying on the user
    # or the CI system to set a more specific list if needed.
    message("Detected x86_64/AMD64. Setting CUDA Architectures to 'all' (flexible build).")
    set(CMAKE_CUDA_ARCHITECTURES all)

elseif (SYSTEM_ARCH_LOWER MATCHES "^(aarch64|arm64)$")
    # Case 2: 64-bit Embedded/ARM (NVIDIA ORIN, Jetson)
    # The NVIDIA ORIN/Jetson series typically uses the Volta (72) or Ampere (87) generation.
    # We will use 72/87 as a robust default.
    # NOTE: Check your specific Jetson model! 75/87 are common targets.
    message("Detected AARCH64/ARM64. Setting CUDA Architectures to 87 (e.g., Orin/Ampere target).")
    set(CMAKE_CUDA_ARCHITECTURES 75 87)

    # Optional: If you support older Jetsons (e.g., Xavier/TX2), you might add:
    # list(APPEND CMAKE_CUDA_ARCHITECTURES 72)

else()
    message(FATAL_ERROR
        "Unsupported System Processor Architecture: ${SYSTEM_ARCH_LOWER}\n"
        "This project only supports x86_64/AMD64 or AARCH64/ARM64. "
        "Please check CMAKE_SYSTEM_PROCESSOR or adjust the build script."
    )

endif()


# --- 2. Final Output ---
message("Final CMAKE_CUDA_ARCHITECTURES set to: ${CMAKE_CUDA_ARCHITECTURES}")

# setup targets
include_directories(
  include
  ${dynosam_common_INCLUDE_DIRS}
  ${dynosam_cv_INCLUDE_DIRS}
  ${dynosam_sensors_INCLUDE_DIRS}
  ${dynosam_core_INCLUDE_DIRS}
  ${ament_index_cpp_INCLUDE_DIRS}
  ${Python3_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
  ${CUDAToolkit_INCLUDE_DIRS}
)

add_library(${PROJECT_NAME} SHARED
  src/PyObjectDetector.cc
  src/ObjectDetectionTracker.cc
  src/TrtUtilities.cc
  src/ModelConfig.cc
  src/YoloV8ObjectDetector.cc

  src/CudaUtils.cc
  src/YoloV8CudaUtils.cu


  src/trackers/byte_tracker/ByteTracker.cc
  src/trackers/byte_tracker/KalmanFilter.cc
  src/trackers/byte_tracker/lapjv.cc
  src/trackers/byte_tracker/Rect.cc
  src/trackers/byte_tracker/STrack.cc
  src/trackers/ByteObjectTracker.cc
  src/trackers/ObjectBoxPredictor.cc
  src/trackers/Byte3DObjectTracker.cc
  src/trackers/FactorGraphAssociation.cc
  src/trackers/FactorGraphObjectTracker.cc

  src/bindings/PyBoostWrapper.cc
)

set_target_properties(${PROJECT_NAME} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

set(nvcc_options --ftz=true --prec-div=false --prec-sqrt=false --fmad=true --default-stream per-thread -O3)
target_compile_options(${PROJECT_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${nvcc_options}>)

target_compile_options(${PROJECT_NAME}
  PRIVATE -O3
  INTERFACE -O3
)


target_link_libraries(${PROJECT_NAME}
PUBLIC
  #  ${Boost_LIBRARIES}
  Boost::python3
  Boost::numpy3
   ${Python3_LIBRARIES}
   ${ament_index_cpp_TARGETS}
  dynosam_common::dynosam_common
  dynosam_sensors::dynosam_sensors
  dynosam_core::dynosam_core
  dynosam_cv::dynosam_cv
PRIVATE
  TensorRT::TensorRT
  CUDA::cudart
)

ament_export_dependencies(
  dynosam_common
  dynosam_sensors
  dynosam_core
  dynosam_cv
)

# Enable separable compilation for CUDA (optional but recommended)
set_target_properties(${PROJECT_NAME} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

target_include_directories(${PROJECT_NAME}
  PRIVATE
    ${TENSORRT_INCLUDE_DIRS}
  PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
    ${Boost_INCLUDE_DIRS}
    ${Python3_INCLUDE_DIRS}
    ${ament_index_cpp_INCLUDE_DIRS}
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)


install(
  DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY
  weights
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY
  resources
  DESTINATION share/${PROJECT_NAME}
)

install(
  TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(Boost Python3)

add_executable(test_nn nodes/test_nn.cc)
target_link_libraries(test_nn
  ${PROJECT_NAME}
)

install(TARGETS
  test_nn
  DESTINATION lib/${PROJECT_NAME})


add_executable(image_segmenter_node nodes/ImageSegmenterNode.cc)
target_link_libraries(image_segmenter_node
  ${PROJECT_NAME}
  rclcpp::rclcpp
  image_transport::image_transport
  sensor_msgs::sensor_msgs_library
  cv_bridge::cv_bridge
  CUDA::cudart
)

install(TARGETS
  image_segmenter_node
  DESTINATION lib/${PROJECT_NAME})

pybind11_add_module(_core MODULE
src/bindings/PyBindings.cc
src/bindings/cvnp.cc
src/bindings/cvnp_synonyms.cc)
target_link_libraries(_core
  PUBLIC
   ${Boost_LIBRARIES}
   ${Python3_LIBRARIES}
   ${PROJECT_NAME}
  dynosam_common::dynosam_common
)

message("${PYTHON_INSTALL_DIR}")

# Install the compiled extension into the Python package folder
install(
  TARGETS _core
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}_py"
)



#install python scripts/modules
ament_python_install_package(${PROJECT_NAME}_py)

# so boost components can be found correctly
# https://robotics.stackexchange.com/questions/93010/ament-export-dependenciesboost-not-working
# TODO: honestly should try and make boost and Python private: there is no need to export them!!
if(BUILD_TESTING)
  find_package(ament_cmake_gmock REQUIRED)
  ament_add_gmock(${PROJECT_NAME}_test
    test/test_main.cc
    test/test_byte_tracker.cc
    test/test_box_predictor.cc
    test/test_byte3d_tracker.cc
    test/test_factor_graph_tracker.cc
  )
  target_link_libraries(${PROJECT_NAME}_test ${PROJECT_NAME})
  install(TARGETS
    ${PROJECT_NAME}_test
    DESTINATION test/)
endif()

ament_package(CONFIG_EXTRAS "cmake/ConfigExtras.cmake")
