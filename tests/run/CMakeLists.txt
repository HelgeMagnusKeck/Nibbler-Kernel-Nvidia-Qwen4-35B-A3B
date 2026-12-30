# qwen4_nibbler_run: the command-line runner - a prompt in, the written tokens and the timing out, and the profile of one
# pass by kernel family. Loads the model.
add_executable(qwen4_nibbler_run run.cpp)
target_link_libraries(qwen4_nibbler_run PRIVATE qwen4_engine qwen4_text)
