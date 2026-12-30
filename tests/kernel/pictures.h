// pictures.h - for the tests of pictures through the kernel: the pictures they send and the requests around them.
#pragma once

#include <string>

#include "tests/media/support.h"

namespace mediatest {

// 640 x 400, white: a red circle on the left, a blue square on the right.
inline FakeMedia shapes_media() {
    return {640, 400, 0x418e165af6f8bedaull, [](int64_t) {
                // half of the circle's width in its upper 101 rows
                constexpr int kHalf[] = {9,  17, 22, 26, 29, 32, 35, 37, 40, 42, 44, 46, 48, 50, 51, 53,  55, 56, 57, 59, 60,
                                         61, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77,  78, 78, 79, 80, 81,
                                         81, 82, 83, 84, 84, 85, 85, 86, 87, 87, 88, 88, 89, 89, 90, 90,  91, 91, 92, 92, 92,
                                         93, 93, 94, 94, 94, 95, 95, 95, 96, 96, 96, 97, 97, 97, 97, 98,  98, 98, 98, 98, 99,
                                         99, 99, 99, 99, 99, 99, 99, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100};
                static_assert(std::size(kHalf) == 101);
                std::vector<uint8_t> rgb(640 * 400 * 3, 255);
                const auto line = [&](int y, int x0, int x1, uint8_t r, uint8_t g, uint8_t b) {
                    for (int x = x0; x <= x1; ++x) {
                        uint8_t* p = rgb.data() + (y * 640 + x) * 3;
                        p[0] = r, p[1] = g, p[2] = b;
                    }
                };
                for (int y = 100; y <= 300; ++y) {
                    const int half = kHalf[y <= 200 ? y - 100 : 300 - y];
                    line(y, 160 - half, 160 + half, 220, 20, 20);
                    line(y, 380, 580, 20, 40, 220);
                }
                return rgb;
            }};
}

inline std::string picture_part(int n) {
    return std::format(R"({{"type":"image_url","image_url":{{"url":"media:{}"}}}})", n);
}
inline std::string video_part(int n) {
    return std::format(R"({{"type":"video_url","video_url":{{"url":"media:{}"}}}})", n);
}
inline std::string text_part(std::string_view text) { return std::format(R"({{"type":"text","text":"{}"}})", text); }
inline std::string ask(const std::string& parts, std::string_view more = "") {
    return std::format(R"({{"messages":[{{"role":"user","content":[{}]}}]{}}})", parts, more);
}

}  // namespace mediatest
