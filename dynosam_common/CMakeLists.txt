cmake_minimum_required(VERSION 3.11)

project(dynosam_common)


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

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  add_compile_options(-Wno-psabi)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Must be set **before** find_package(PCL)
list(INSERT CMAKE_MODULE_PATH 0 ${CMAKE_SOURCE_DIR}/cmake)

include(FetchContent)


if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Determine the processor part of the triplet
    if(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
        set(ARCH_TRIPLET "x86_64-linux-gnu")
    elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
        set(ARCH_TRIPLET "aarch64-linux-gnu")
    # Add more architectures (e.g., armv7, ppc64) as needed
    else()
        # Fallback or error if architecture is not explicitly handled
        set(ARCH_TRIPLET "")
        message(WARNING "Unknown processor architecture: ${CMAKE_SYSTEM_PROCESSOR}")
    endif()

    if(ARCH_TRIPLET)
        set(ARCHITECTURE_INCLUDE_PATH "/usr/include/${ARCH_TRIPLET}")
        message("Architecture-specific include path: ${ARCHITECTURE_INCLUDE_PATH}")
    endif()
endif()

include(VerifyGtsamConfig)
option(DYNO_VERIFY_GTSAM_CONFIG "Check that GTSAM was compiled with the right options" ON)
if (DYNO_VERIFY_GTSAM_CONFIG)
    verify_gtsam_config()
endif()

# on some systems it seems that openmpi install path is wrong (or the find_package macro is wrong...)
set(WITH_MPI OFF CACHE BOOL "Disable MPI in PCL")
# set(MPI_INCLUDE_PATH /usr/include/x86_64-linux-gnu/openmpi/)
set(MPI_INCLUDE_PATH ${ARCHITECTURE_INCLUDE_PATH}/openmpi/)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(OpenCV REQUIRED)
find_package(opengv REQUIRED)
find_package(GTSAM REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io filters features)
find_package(TBB REQUIRED) # should be packaged with GTSAM
find_package(nlohmann_json 3.11.3 REQUIRED)
find_package(config_utilities REQUIRED)


find_package(Boost REQUIRED)
if(NOT TARGET Boost::boost)
  add_library(Boost::boost INTERFACE IMPORTED)
  set_target_properties(Boost::boost PROPERTIES
  INTERFACE_LINK_LIBRARIES "${Boost_LIBRARIES}"
  INTERFACE_INCLUDE_DIRECTORIES "${Boost_INCLUDE_DIRS}")
endif()


include(VerifyGtsamConfig)
option(DYNO_VERIFY_GTSAM_CONFIG "Check that GTSAM was compiled with the right options" ON)
if (DYNO_VERIFY_GTSAM_CONFIG)
    verify_gtsam_config()
endif()


# setup targets
include_directories(
  include
  ${EIGEN3_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${GTSAM_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
)

# build library
add_library(${PROJECT_NAME} SHARED
    src/Types.cc

    src/Algorithms.cc
    src/SensorModels.cc
    src/Trajectories.cc
    src/Transforms.cc
    src/StructuredContainers.cc

    src/utils/FileSystem.cc
    src/utils/GtsamUtils.cc
    src/utils/Spinner.cc
    src/utils/Statistics.cc
    src/utils/TimingStats.cc
    src/utils/Metrics.cc
    src/utils/CsvParser.cc
    src/utils/Histogram.cc

    src/logger/Logger.cc

    src/viz/Colour.cc

    src/anms/NonMaximumSupression.cc
    src/anms/anms.cc

)

# was also trying to use -flto
# if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
#   target_compile_options(${PROJECT_NAME}
#     PRIVATE -O3 -march=native
#     # enforces compile options for packages that link against this
#     INTERFACE -O3 -march=native
#   )
# endif()

# target_compile_options(${PROJECT_NAME}
#   PRIVATE -O3 -march=native
#   INTERFACE -O3 -march=native
# )

#INTERFACE means:
#Any target that links against dynosam_common gets these compile options too.
target_compile_options(${PROJECT_NAME}
  PRIVATE -O3
  INTERFACE -O3
)


target_link_libraries(${PROJECT_NAME}
  PUBLIC
  opengv
  nlohmann_json::nlohmann_json
  config_utilities::config_utilities
  glog
  gflags
  gtsam
  gtsam_unstable
  Boost::boost
  png # We need png++ (libpng-dev) for png manipulation in VirtualKittiDatasetLoader
  ${OpenCV_LIBRARIES}
  ${PCL_LIBRARIES}
  TBB::tbb
  TBB::tbbmalloc
  # PRIVATE
)


# ament_export_libraries(${PROJECT_NAME}
#   glog
#   gflags
#   opengv
#   Boost::boost
#   config_utilities::config_utilities
#   nlohmann_json::nlohmann_json
#   gtsam
#   gtsam_unstable
#   # gtsamDebug
#   ${OpenCV_LIBRARIES}
#   ${PCL_LIBRARIES}
#   png
#   TBB::tbb
#   TBB::tbbmalloc
# )


set(DYNO_EXPORT_DEPS
  glog
  gflags
  rclcpp
  std_msgs
  sensor_msgs
  nlohmann_json
  config_utilities
  OpenCV
  opengv
  PCL
  GTSAM
  eigen3_cmake_module
  Eigen3
  Boost
)


ament_export_dependencies(${DYNO_EXPORT_DEPS})


target_include_directories(${PROJECT_NAME}
  PUBLIC
    ${OpenCV_INCLUDE_DIRS}
    ${GFLAGS_INCLUDE_DIRS}
    ${GLOG_INCLUDE_DIRS}
    ${GTSAM_INCLUDE_DIR}
    ${OPENGV_INCLUDE_DIR}
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)


install(
  DIRECTORY include/
  DESTINATION include
)


install(
  TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_include_directories(include  ${GTSAM_INCLUDE_DIR} ${OPENGV_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})

if(BUILD_TESTING)
  # find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_gmock REQUIRED)
  find_package(ament_lint_auto REQUIRED)
    find_package(ament_index_cpp REQUIRED)


  ament_lint_auto_find_test_dependencies()

  # Run all lint tests in package.xml except those listed above
  ament_lint_auto_find_test_dependencies()
  ament_add_gmock(${PROJECT_NAME}_test
    test/test_main.cc
    test/test_trajectories.cc
    test/test_named_id.cc
    test/test_timestamp.cc
)

target_include_directories(${PROJECT_NAME}_test
    PRIVATE
     ${ament_index_cpp_INCLUDE_DIRS}
  )

target_link_libraries(${PROJECT_NAME}_test ${PROJECT_NAME} ${rclcpp_LIBRARIES} ${ament_index_cpp_TARGETS})


  install(TARGETS
  ${PROJECT_NAME}_test
      DESTINATION test/)

endif()


ament_package()
