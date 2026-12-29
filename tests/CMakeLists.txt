# C++ unit tests, run with `ctest` in the build directory.
#
# Each test is a self-contained executable linking the openEMS library that was
# just built. Add a new one to TESTS below, no further wiring needed.

set(TESTS
  test_arraylib
  test_engine_plan
  test_cell_model
  test_gpu_engine
  test_surface_snap
  test_surface_impedance
  test_hdf5_writer
  test_async_dumps
)

foreach(test ${TESTS})
  add_executable(${test} ${test}.cpp)
  # the tests use the headers of the source tree, not the installed ones
  target_include_directories(${test} PRIVATE ${openEMS_SOURCE_DIR})
  if(MSVC)
    # Tests use unexported internals and must share the solver's static HDF5 state.
    target_sources(${test} PRIVATE $<TARGET_OBJECTS:openEMS>)
    target_link_libraries(${test} "$<TARGET_PROPERTY:openEMS,LINK_LIBRARIES>")
  else()
    target_link_libraries(${test} openEMS)
  endif()
  add_test(NAME ${test} COMMAND ${test})
endforeach()

set_tests_properties(test_engine_plan PROPERTIES TIMEOUT 60)

if(APPLE AND ENABLE_METAL)
  add_executable(test_metal_lifetime test_metal_lifetime.mm)
  target_link_libraries(test_metal_lifetime openEMS)
  add_test(NAME test_metal_lifetime COMMAND test_metal_lifetime)
  set_tests_properties(test_metal_lifetime PROPERTIES SKIP_RETURN_CODE 77)
endif()
