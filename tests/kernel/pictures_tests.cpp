// pictures_tests.cpp - prompts with pictures and videos, and the picture cache, without a GPU: the tokens a request
// becomes and what it is cached by against stored values, what is refused and with which sentence, and the way from the
// frames to the rows with an encoder on the processor: cache, eviction, failures, several requests at once.
#include <atomic>
#include <bit>
#include <thread>

#include "chat/hash.h"
#include "kernel/vision.h"
#include "tests/devdirs.h"
#include "tests/kernel/pictures.h"

using namespace nibbler;
using namespace qwen4;
using namespace mediatest;

extern "C" const NibKernel* nibbler_kernel(void);

namespace {

std::string g_folder;
Golden g_golden;

// Rows that follow from the patches, so a wrong place or order shows.
class FakeEncoder final : public PictureEncoder {
public:
    FakeEncoder(int64_t rows, int64_t patches) : memory_(static_cast<size_t>(rows * kRowWidth)), rows_(rows), patches_(patches) {}
    ~FakeEncoder() override { ++closed; }
    uint16_t* memory() const override { return const_cast<uint16_t*>(memory_.data()); }
    int64_t rows() const override { return rows_; }
    int64_t max_patch_rows() const override { return patches_; }
    std::string describe() const override { return "a fake"; }
    Result<> encode(const float* p, std::span<const fp4::media::Grid> grids, std::span<uint16_t* const> out) override {
        ++calls;
        if (fails) return fail("no rows today");
        constexpr int kValues = fp4::media::kRowValues;
        for (size_t i = 0; i < grids.size(); ++i) {
            const int64_t n = int64_t{grids[i].h} * grids[i].w / 4;
            for (int64_t r = 0; r < n; ++r, p += 4 * kValues)
                for (int c = 0; c < kRowWidth; ++c) {
                    const int a = c % kValues, b = (c * 7 + 3) % kValues;
                    const float y = 0.5f * p[a] - 0.25f * p[kValues + b] + 0.125f * p[3 * kValues + a] +
                                    0.001f * static_cast<float>(r % 97);
                    uint32_t u = std::bit_cast<uint32_t>(y);   // to BF16, to the nearest, ties to even
                    u += 0x7FFF + ((u >> 16) & 1);
                    out[i][r * kRowWidth + c] = static_cast<uint16_t>(u >> 16);
                }
        }
        return {};
    }
    static inline std::atomic<int> calls = 0, closed = 0;
    static inline bool fails = false;

private:
    std::vector<uint16_t> memory_;
    int64_t rows_, patches_;
};
std::unique_ptr<Vision> fake_vision(int64_t rows, int64_t patches = 16384) {
    return std::make_unique<Vision>(std::make_unique<FakeEncoder>(rows, patches));
}

std::unique_ptr<QwenFront> open_front(std::initializer_list<std::pair<const char*, const char*>> set = {}) {
    Options o(options());
    for (const auto& [name, value] : set) check(o.set(name, value).has_value(), name);
    auto f = QwenFront::open({.folder = g_folder, .options = &o}, 1048576);
    if (!f) return std::printf("%s\n", f.error().message.c_str()), nullptr;
    return std::move(*f);
}
QwenPrompt& of(const std::unique_ptr<Prompt>& p) { return static_cast<QwenPrompt&>(*p); }

using List = std::vector<const Media*>;
Result<std::unique_ptr<Prompt>> chat(const QwenFront& f, const std::string& request, const List& list) {
    return f.chat(request, {.media = list});
}
// A prompt that must succeed.
std::unique_ptr<Prompt> make(const QwenFront& f, const std::string& request, const List& list) {
    auto p = chat(f, request, list);
    if (check(p.has_value(), "a prompt is made: " + (p ? "" : p.error().message))) return std::move(*p);
    std::exit(1);
}

// What a request must become: its tokens, and for each picture or group of a video its place, what it is cached by, and
// the rows the fake encoder makes of its pixels.
struct Span {
    uint32_t cell;
    int32_t gh, gw;
    uint64_t key, rows;
};
struct Want {
    const char* name;
    std::string request;
    List list;
    size_t tokens;
    uint64_t ids;
    std::vector<Span> spans;
    size_t segments;
    uint64_t segment_hash;
    const char* limit = "4194304";
};

void prompts(const List& media) {
    const Media *a = media[0], *b = media[1], *c = media[2], *d = media[3], *e = media[4], *clip = media[5], *shapes = media[6];
    const Span alone{21, 8, 8, 0xdc0ec7964947f682, 0xd2ba24937ba91096};
    const auto at = [&](uint32_t cell) { return Span{cell, alone.gh, alone.gw, alone.key, alone.rows}; };
    const Span v0{24, 4, 5, 0x1e1ee6a8e4c247e2, 0x9fce136f1a53069b}, v1{52, 4, 5, 0xbec36656a9c5a5ae, 0x2aabfff211bcb5b6},
        v2{80, 4, 5, 0xbf295d94c28113fd, 0x1ab53e391ea8c067};
    const auto then = [](std::string first, std::string_view text) { return ask(first + "," + text_part(text)); };
    const Want wants[] = {
        {"one picture", ask(text_part("What is this?") + "," + picture_part(0)), {a}, 92, 0xb38c1a77051a9acb, {alone}, 9,
         0x879d9d932eeb8cf5},
        {"three pictures",
         R"({"messages":[{"role":"user","content":[)" + picture_part(0) + "," + text_part("and") + "," + picture_part(1) +
             R"(]},{"role":"assistant","content":"Two."},{"role":"user","content":[)" + picture_part(2) + "," +
             text_part("And now?") + "]}]}",
         {b, c, a}, 856, 0x5d99287a4b0c1a60,
         {{17, 8, 8, 0x87fa493a06d31582, 0x6e8954241b8bd94a}, {84, 22, 31, 0x79467be6dba35c65, 0x7b9be565ef76bdfd}, at(782)}, 20,
         0xa1b0caa3c58d2aa6},
        {"a small limit", then(picture_part(0), "Describe it."), {c}, 274, 0xee06a7f1d705997d,
         {{17, 13, 19, 0x79d459eeeb7736b0, 0xf7e51916ddb4f6e2}}, 9, 0x80d3fe8fc36cd017, "262144"},
        {"above the limit", then(picture_part(0), "Describe it."), {d}, 4045, 0x61c0b47d03651476,
         {{17, 49, 82, 0x4d7c236777421c74, 0xbe5956c848143c2b}}, 9, 0xbe3d5d2c49587063},
        {"a narrow picture", then(picture_part(0), "Describe it."), {e}, 119, 0x32d4d05273744536,
         {{17, 46, 2, 0xacb7b3c5ab92b171, 0x9750620033dc4011}}, 9, 0xbf419fb7caf9d004},
        {"a video", then(video_part(0), "What happens?"), {clip}, 111, 0xc11d30c296befbb7, {v0, v1, v2}, 9, 0x930307e4f72dee86},
        {"a video and a picture", ask(video_part(1) + "," + text_part("Is this in it?") + "," + picture_part(0)), {a, clip}, 179,
         0x0ccd4a6e8d8dc914, {v0, v1, v2, at(108)}, 10, 0xb19f967223335a53},
        {"tools, no thinking",
         ask(text_part("1\\tint a;\\n2\\tint b;\\n3\\tint c;") + "," + picture_part(0),
             R"(,"reasoning_effort":"off","tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])"),
         {a}, 229, 0xe51ad16b2f86aea8, {at(157)}, 18, 0xac8d1423a182d861},
        {"shapes",
         ask(picture_part(0) + "," + text_part("Describe the shapes in this picture: their colours and which is on the left."),
             R"(,"max_tokens":120,"seed":42,"temperature":0,"chat_template_kwargs":{"enable_thinking":false})"),
         {shapes}, 281, 0x7bb817595106294d, {{17, 12, 20, 0x109bca8c394e47dd, 0xeb269095aee60a12}}, 10, 0xa8102bba7d6afce7},
    };
    int reads = 0;
    for (const Want& w : wants) {
        const auto front = open_front({{"image-max-pixels", w.limit}});
        const auto before = [&] {
            int n = 0;
            for (const Media* m : media) n += static_cast<const FakeMedia*>(m)->reads;
            return n;
        };
        reads = before();
        const auto p = make(*front, w.request, w.list);
        QwenPrompt& q = of(p);
        check(before() == reads, std::string(w.name) + ": no pixel is read for the tokens");
        check(p->ids.size() == w.tokens && fnv1a(p->ids.data(), p->ids.size_bytes()) == w.ids && std::ranges::equal(p->ids, q.tokens),
              std::format("{}: {} tokens, {:#x}", w.name, p->ids.size(), fnv1a(p->ids.data(), p->ids.size_bytes())));
        uint64_t hash = 0;
        for (const auto& s : q.rendered.segments) {
            const uint32_t words[4] = {s.token_begin, s.token_end, s.special, 0};
            hash = fp4::chat::hash64(words, 16) ^ (hash * 31);
        }
        check(q.rendered.segments.size() == w.segments && hash == w.segment_hash, std::string(w.name) + ": its segments");
        const auto vision = fake_vision(32768);
        const auto r = vision->prepare(q, true);
        if (!check(r && vision->prepared(q) && q.rows.size() == w.spans.size(), std::string(w.name) + ": its rows")) continue;
        for (size_t i = 0; i < w.spans.size(); ++i) {
            const Span& s = w.spans[i];
            const auto& got = q.rows[i];
            check(q.spans[i].cell == s.cell && got.cell == static_cast<int32_t>(s.cell) && got.gh == s.gh && got.gw == s.gw,
                  std::format("{}: the place of {}", w.name, i));
            check(got.key == s.key, std::format("{}: what {} is cached by", w.name, i));
            check(fnv1a(got.rows, static_cast<size_t>(got.gh * got.gw * kRowBytes)) == s.rows, std::format("{}: the rows of {}", w.name, i));
        }
    }
    std::printf("prompts: %zu requests as stored\n", std::size(wants));
}

void refusals(const List& media) {
    const auto front = open_front(), blind = open_front({{"vision", "off"}});
    const auto refused = [&](const QwenFront& f, const std::string& request, const List& list, std::string_view says) {
        const auto p = chat(f, request, list);
        check(!p && p.error().fault == Fault::request && has(p.error().message, says),
              std::format("refused with '{}', not '{}'", says, p ? "" : p.error().message));
    };
    const std::string one = ask(picture_part(0) + "," + text_part("x"));
    refused(*blind, one, {media[0]}, "--no-vision");
    check(blind->chat(ask(text_part("x")), {}).has_value(), "text goes without the tower");
    refused(*front, one, {}, "'media:0' is not one of the 0 pictures and videos");
    refused(*front, ask(picture_part(1) + "," + text_part("x")), {media[0]}, "image 1 of the request: 'media:1' is not one of the 1");
    for (const char* url : {"media:", "media:0x", "media:-1", "media: 0", "data:image/png;base64,AAAABBBBCCCCDDDD", "m",
                            "media:99999999999999999999999"})
        refused(*front, ask(std::format(R"({{"type":"image_url","image_url":{{"url":"{}"}}}},)", url) + text_part("x")), {media[0]},
                "is not one of the 1");
    refused(*front, ask(picture_part(0) + "," + text_part("x")), {media[5]}, "is a video, not a picture");
    refused(*front, ask(video_part(0) + "," + text_part("x")), {media[0]}, "is a picture, not a video");
    const FakeMedia thin = pattern_media(10, 2500, 1, 1);
    refused(*front, one, {&thin}, "10 x 2500");
    const FakeMedia still(100, 100, 1, 1, 25, [](int64_t) { return pattern(100, 100, 1); });
    refused(*front, ask(video_part(0) + "," + text_part("x")), {&still}, "video 1 of the request: ");
    const auto open = [](const char* name, const char* value) {
        Options o(options());
        (void)o.set(name, value);
        const auto f = QwenFront::open({.folder = g_folder, .options = &o}, 1048576);
        return f ? std::string() : f.error().message;
    };
    check(has(open("image-max-pixels", "65535"), "image-max-pixels") && has(open("image-max-pixels", "4194305"), "image-max-pixels") &&
              open("image-max-pixels", "65536").empty() && has(open("image-cache-mib", "15"), "image-cache-mib"),
          "the options' limits");
}

void cache(const List& media) {
    const auto front = open_front();
    const auto one = [&](size_t n) { return make(*front, ask(picture_part(0) + "," + text_part("What is it?")), {media[n]}); };
    const auto pixels = [&](size_t n) { return static_cast<const FakeMedia*>(media[n])->reads; };
    const auto rows = [](const std::unique_ptr<Prompt>& p) { return fnv1a(of(p).rows[0].rows, 64 * kRowBytes); };
    {
        // a and b take 64 rows each, c takes 682
        const auto vision = fake_vision(130);
        auto p = one(0);
        check(!vision->prepared(of(p)), "a prompt is not prepared before prepare()");
        const int before = pixels(0);
        check(vision->prepare(of(p), true) && pixels(0) == before + 1, "the first time its pixels are read");
        const uint64_t first = rows(p);
        auto again = one(0);
        const int calls = FakeEncoder::calls;
        check(vision->prepare(of(again), true) && pixels(0) == before + 1 && FakeEncoder::calls == calls &&
                  of(again).rows[0].rows == of(p).rows[0].rows, "the second time they are not, and the rows are the same ones");
        auto fresh = one(0);
        check(vision->prepare(of(fresh), false) && pixels(0) == before + 2 && of(fresh).rows[0].rows != of(p).rows[0].rows &&
                  rows(fresh) == first, "without the cache everything is made again");
        VisionStats s = vision->stats();
        check(s.prompts == 3 && s.pictures == 3 && s.videos == 0 && s.spans == 3 && s.hits == 1 && s.misses == 2 && s.encoder_calls == 2 &&
                  s.encoder_rows == 128 && s.entries == 1 && s.rows_cached == 64 && s.rows_used == 128 && s.rows == 130 && s.read_ms > 0,
              "the counts");
        // both blocks are held: no room, and nothing of a running request is touched
        auto other = one(1);
        const auto full = vision->prepare(of(other), true);
        check(!full && full.error().fault == Fault::busy && has(full.error().message, "image 1 of the request") &&
                  has(full.error().message, "--image-cache-mib") && !vision->prepared(of(other)), "a full cache asks to try again");
        check(rows(p) == first && vision->stats().full == 1, "and leaves the others' rows alone");
        fresh.reset();   // its rows were in no cache: they are free now
        check(vision->stats().rows_used == 64 && vision->prepare(of(other), true), "then there is room");
        // the cache is full; what nobody holds makes room, the oldest first
        other.reset(), again.reset();
        const auto third = pattern_media(64, 64, 9, 99);
        auto q = make(*front, ask(picture_part(0) + "," + text_part("x")), {&third});
        check(vision->prepare(of(q), true) && vision->stats().evictions == 1 && rows(p) == first, "what a request holds stays");
        q.reset(), p.reset();
        auto b = one(1), a = one(0);
        check(vision->prepare(of(a), true) && vision->stats().hits == 2 && vision->prepare(of(b), true) && vision->stats().misses == 6 &&
                  vision->stats().evictions == 2 && vision->stats().rows_used == 128, "the one not used for longest went");

        const auto large = one(2);
        const auto r = vision->prepare(of(large), true);
        check(!r && r.error().fault == Fault::request && has(r.error().message, "682 tokens") && has(r.error().message, "130 tokens"),
              "a request larger than the whole cache is refused");
    }
    {
        const auto small = fake_vision(32768, 1024);
        const auto large = one(2);
        const auto r = small->prepare(of(large), true);
        check(!r && r.error().fault == Fault::request && has(r.error().message, "--image-max-pixels"), "so is one the tower has no room for");
        // a video's groups go to the tower together as far as they fit: 80 patches each
        const int calls = FakeEncoder::calls;
        const auto pair = fake_vision(32768, 170);
        const auto v = make(*front, ask(video_part(0) + "," + text_part("x")), {media[5]});
        check(pair->prepare(of(v), true) && FakeEncoder::calls == calls + 2 && pair->stats().videos == 1 && pair->stats().encoder_rows == 60,
              "three groups in two calls");
    }
    {
        const auto vision = fake_vision(1000);
        const auto p = one(0);
        FakeEncoder::fails = true;
        const auto r = vision->prepare(of(p), true);
        FakeEncoder::fails = false;
        check(!r && r.error().fault == Fault::broken && has(r.error().message, "no rows today") && vision->stats().rows_used == 0,
              "a tower that fails is the server's fault, and its rows are free again");
        check(vision->prepare(of(p), true) && vision->prepared(of(p)), "the next try works");
        FakeMedia bad = pattern_media(64, 64, 1, 5);
        bad.error = "the file ends early";
        const auto q = make(*front, ask(picture_part(0) + "," + text_part("x")), {&bad});
        const auto e = vision->prepare(of(q), true);
        check(!e && e.error().fault == Fault::request && has(e.error().message, "image 1 of the request") &&
                  has(e.error().message, "the file ends early"), "what the decoder says arrives");
    }
    {   // nothing behind the picture
        const auto p = front->chat(ask(picture_part(0)), {.open_reply = false, .media = {media.data(), 1}});
        const auto vision = fake_vision(1000);
        const int calls = FakeEncoder::calls;
        QwenPrompt& q = of(*p);
        q.tokens.resize(q.spans[0].cell + 64 + 3);
        const auto r = vision->prepare(q, true);
        check(!r && has(r.error().message, "right after a picture") && FakeEncoder::calls == calls, "a prompt needs text at its end");
        q.tokens.push_back(1);
        check(vision->prepare(q, true).has_value(), "four tokens are enough");
    }
    {   // a prompt that outlives the model, and the model loaded again
        const auto p = one(0);
        const int closed = FakeEncoder::closed;
        {
            const auto vision = fake_vision(1000);
            check(vision->prepare(of(p), true).has_value(), "prepared");
        }
        check(FakeEncoder::closed == closed + 1, "the memory goes with the model");
        const auto vision = fake_vision(1000);
        check(!vision->prepared(of(p)) && vision->prepare(of(p), true) && vision->prepared(of(p)), "the new one makes its own rows");
    }
}

void together(const List& media) {
    const auto front = open_front();
    const auto vision = fake_vision(2000);
    std::vector<std::thread> threads;
    std::atomic<int> wrong = 0, busy = 0, done = 0;
    for (size_t t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            // media objects count their reads: every thread has its own
            const FakeMedia own[] = {pattern_media(64, 64, 1, media[0]->content), pattern_media(64, 64, 2, media[1]->content),
                                     pattern_media(1000, 700, 3, media[2]->content)};
            constexpr uint64_t kRows[] = {0xd2ba24937ba91096, 0x6e8954241b8bd94a, 0x7b9be565ef76bdfd};
            for (size_t i = 0; i < 12; ++i) {
                const size_t n = (t + i) % 3;
                const auto p = chat(*front, ask(picture_part(0) + "," + text_part("x")), {&own[n]});
                if (!p) { ++wrong; continue; }
                const auto r = vision->prepare(of(*p), i % 4 != 0);
                if (!r) { ++(r.error().fault == Fault::busy ? busy : wrong); continue; }
                const auto& got = of(*p).rows[0];
                if (fnv1a(got.rows, static_cast<size_t>(got.gh * got.gw * kRowBytes)) != kRows[n]) ++wrong;
                ++done;
            }
        });
    for (auto& t : threads) t.join();
    const VisionStats s = vision->stats();
    check(wrong == 0 && done > 0 && s.rows_used == s.rows_cached, "eight threads: every prompt has its picture's rows, none is lost");
    std::printf("together: 96 prompts on 8 threads, %d prepared, %d found the cache full\n", done.load(), busy.load());
}

// The plan as the server asks for it.
void plans() {
    const std::string drafter = fp4::model::dev_drafter_dir(), w4 = fp4::model::dev_w4_file();
    const auto plan = [&](std::initializer_list<std::pair<std::string_view, std::string_view>> set) {
        std::vector<NibSetting> s{{sizeof(NibSetting), {"drafter", 7}, {drafter.data(), drafter.size()}},
                                  {sizeof(NibSetting), {"w4-file", 7}, {w4.data(), w4.size()}}};
        for (const auto& [name, value] : set) s.push_back({sizeof(NibSetting), {name.data(), name.size()}, {value.data(), value.size()}});
        const NibOpen open{.size = sizeof open, .folder = {g_folder.data(), g_folder.size()}, .settings = s.data(), .setting_count = s.size()};
        NibNeed need{.size = sizeof need};
        const auto drop = [](void*, const char*, size_t) {};
        const auto say = [](void*, int32_t, NibStr s) { std::printf("%.*s\n", static_cast<int>(s.size), s.data); };
        check(nibbler_kernel()->plan(&open, &need, {nullptr, drop}, {nullptr, say}) == 1, "a plan");
        return need;
    };
    const NibNeed with = plan({}), without = plan({{"vision", "off"}}), more = plan({{"image-cache-mib", "1024"}}),
                  less = plan({{"image-max-pixels", "1048576"}});
    constexpr uint32_t kBoth = NIB_PICTURES | NIB_VIDEOS;
    check((with.abilities & kBoth) == kBoth && !(without.abilities & kBoth) && with.abilities - kBoth == without.abilities,
          "the abilities follow --no-vision");
    const uint64_t vision = with.device_fixed - without.device_fixed;
    Options o(options());
    check(vision == vision_settings(o)->device_bytes() && more.device_fixed - with.device_fixed == 512ull << 20 &&
              less.device_fixed < with.device_fixed, "tower and cache are in the plan");
    std::printf("plan: pictures take %.2f GiB of %.2f\n", static_cast<double>(vision) / (1 << 30),
                static_cast<double>(with.device_fixed) / (1 << 30));
}

}  // namespace

int main() {
    g_folder = fp4::model::dev_model_dir();
    if (!g_golden.load(QWEN4_MEDIA_DATA "golden.bin")) return std::printf("cannot read golden.bin\n"), 1;
    if (!open_front()) return 1;
    const FakeMedia a = pattern_media(64, 64, 1, 0xf54031696f6c04cf), b = pattern_media(64, 64, 2, 0x2b2b87aa00604e82),
                    c = pattern_media(1000, 700, 3, 0x7e403c468e45fce7), d = pattern_media(3000, 1800, 4, 0x22aeb95aee7f74aa),
                    e = pattern_media(37, 1200, 5, 0x7969c0cd158cbbe4), clip = clip_media(g_golden, 0x172b3394aa5fb924),
                    shapes = shapes_media();
    const List media{&a, &b, &c, &d, &e, &clip, &shapes};
    prompts(media);
    refusals(media);
    cache(media);
    together(media);
    plans();
    std::printf("pictures_tests: %d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
