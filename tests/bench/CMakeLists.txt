find_program(ARCJET_PYTHON3 python3)
if(ARCJET_PYTHON3)
  add_test(NAME bench.real_chat_selftest
    COMMAND "${ARCJET_PYTHON3}" -I "${CMAKE_SOURCE_DIR}/scripts/real_chat_bench.py" selftest
            --corpus "${CMAKE_CURRENT_SOURCE_DIR}/real_chat")
endif()
