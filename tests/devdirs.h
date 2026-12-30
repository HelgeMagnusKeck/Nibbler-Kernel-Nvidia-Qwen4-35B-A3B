// devdirs.h - where the tests and the command-line runner find the model files: NIBBLER_MODELS names a folder with
// qwen4-nvfp4/ (the checkpoint), dflash2/ (the drafter) and w4/dense-nvfp4.safetensors (the side file);
// NIBBLER_MODEL_DIR another checkpoint. The library never reads either: a server names the folders in its settings.
// Standard library only, so CUDA test files can include it too.
#pragma once

#include <cstdlib>
#include <string>

namespace fp4::model {

// NIBBLER_MODELS + sub; `sub` alone when it is not set, so that an error names what is missing.
inline std::string dev_path(const char* sub) {
    const char* root = std::getenv("NIBBLER_MODELS");
    if (root == nullptr || *root == '\0') return sub;
    std::string s(root);
    if (s.back() != '/' && s.back() != '\\') s += '/';
    return s + sub;
}
inline std::string dev_model_dir() {
    const char* dir = std::getenv("NIBBLER_MODEL_DIR");
    return dir != nullptr && *dir != '\0' ? std::string(dir) : dev_path("qwen4-nvfp4");
}
inline std::string dev_drafter_dir() { return dev_path("dflash2"); }
inline std::string dev_w4_file() { return dev_path("w4/dense-nvfp4.safetensors"); }

// The options of an engine, a load or a vision tower with those folders filled in.
template <class Options>
Options dev_options() {
    Options o{};
    if constexpr (requires { o.model_dir; }) o.model_dir = dev_model_dir();
    if constexpr (requires { o.main_dir; }) o.main_dir = dev_model_dir();
    if constexpr (requires { o.drafter_dir; }) o.drafter_dir = dev_drafter_dir();
    if constexpr (requires { o.w4_file; }) o.w4_file = dev_w4_file();
    if constexpr (requires { o.tables_gpu; }) {   // QWEN4_TABLES_GPU=1: any test as with the option tables-gpu
        const char* e = std::getenv("QWEN4_TABLES_GPU");
        o.tables_gpu = e != nullptr && *e == '1';
    }
    return o;
}

}  // namespace fp4::model
