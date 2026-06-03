cmake_minimum_required(VERSION 3.16)

project(TopCoWPreprocessing)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ITK REQUIRED)
include(${ITK_USE_FILE})

add_executable(prog_topcow
  main.cpp
  general_operations.cpp

  CTAProcessor.h
  CTAParameters.h
  CTAPreprocessing.cpp
  CTAProcessing.cpp
  CTAPostprocessing.cpp

  MRAProcessor.h
  MRAParameters.h
  MRAPreprocessing.cpp
  MRAProcessing.cpp
)

target_link_libraries(prog_topcow
  ${ITK_LIBRARIES}
)

# Needed only for old GCC versions using std::filesystem
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
  target_link_libraries(prog_topcow stdc++fs)
endif()