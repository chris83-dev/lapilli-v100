# Each dispatch caches BASALT_DRAFT_V70, so run them in separate processes.
string(RANDOM LENGTH 24 ALPHABET 0123456789abcdef suffix)
set(dir "${CMAKE_CURRENT_BINARY_DIR}/qsa-draft-${suffix}")
file(MAKE_DIRECTORY "${dir}")

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env BASALT_DRAFT_V70=1
          "${PARITY_EXE}" --a3b-draft-output "${dir}/native.bin"
  RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
message("${stdout}${stderr}")
if(result STREQUAL "77")
  file(REMOVE_RECURSE "${dir}")
  message("A3B_DIRECT_SKIP_NON_VOLTA")
  return()
endif()
if(NOT result STREQUAL "0")
  file(REMOVE_RECURSE "${dir}")
  message(FATAL_ERROR "Native draft parity process failed: ${result}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env BASALT_DRAFT_V70=0
          "${PARITY_EXE}" --a3b-draft-output "${dir}/fallback.bin"
  RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
message("${stdout}${stderr}")
if(NOT result STREQUAL "0")
  file(REMOVE_RECURSE "${dir}")
  message(FATAL_ERROR "Original draft parity process failed: ${result}")
endif()

execute_process(
  COMMAND "${PARITY_EXE}" --compare-a3b-draft "${dir}/native.bin" "${dir}/fallback.bin"
  RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
file(REMOVE_RECURSE "${dir}")
message("${stdout}${stderr}")
if(NOT result STREQUAL "0")
  message(FATAL_ERROR "Draft output comparison failed: ${result}")
endif()
