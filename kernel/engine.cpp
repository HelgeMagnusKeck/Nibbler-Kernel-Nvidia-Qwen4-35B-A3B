// engine.cpp - the engine for the server (engine.h): requests, replies and status in the interface's words.
#include "kernel/engine.h"

#include <algorithm>

#include "kernel/front.h"
#include "sdk/json/writer.h"

namespace qwen4 {

using namespace nibbler;

namespace {

constexpr int32_t kCloseThinking[] = {kThinkClose};

// The server's grammar as the engine reads it.
class State final : public fp4::grammar::State {
public:
    explicit State(std::unique_ptr<GrammarState> s) : s_(std::move(s)) {}
    bool accept(int32_t id) override { return s_->accept(id); }
    void rollback(int n) override { s_->rollback(n); }
    int fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int cap) override { return s_->fill(bits, list, cap); }
    bool done() const override { return s_->done(); }

private:
    std::unique_ptr<GrammarState> s_;
};
class Program final : public fp4::grammar::Program {
public:
    explicit Program(std::shared_ptr<const Grammar> g) : g_(std::move(g)) {}
    std::unique_ptr<fp4::grammar::State> start() const override { return std::make_unique<State>(g_->start()); }

private:
    std::shared_ptr<const Grammar> g_;
};

// Hands one request's tokens on. It lives from submit() to the end of done(), which deletes it.
class Relay final : public fp4::Sink {
public:
    Relay(nibbler::Sink* to, CacheTrace* trace) : to_(to), trace_(trace) {}
    void progress(const fp4::Progress& p) override { to_->progress({p.total, p.cached, p.processed, p.ms}); }
    void tokens(std::span<const int32_t> ids, std::span<const fp4::TokenInfo> info) override {
        info_.resize(info.size());
        top_.resize(info.size() * fp4::kMaxTopLogprobs);
        for (size_t i = 0; i < info.size(); ++i) {
            const fp4::TokenInfo& from = info[i];
            NibAlternative* top = top_.data() + i * fp4::kMaxTopLogprobs;
            const auto n = static_cast<size_t>(from.n_top);
            for (size_t k = 0; k < n; ++k) top[k] = {from.top_ids[k], from.top_logprobs[k]};
            info_[i] = {from.logprob, {top, n}};
        }
        to_->tokens(ids, info_);
    }
    void done(fp4::Finish f) override {
        if (trace_) trace_->add(f);
        Finish out;
        switch (f.reason) {
        case fp4::FinishReason::stop: out.reason = FinishReason::stop; break;
        case fp4::FinishReason::length: out.reason = FinishReason::length; break;
        case fp4::FinishReason::cancelled: out.reason = FinishReason::cancelled; break;
        case fp4::FinishReason::error: out.reason = FinishReason::failed; break;
        }
        out.slot = f.slot;
        out.prompt_tokens = f.prompt_tokens, out.cached_tokens = f.cached_tokens;
        out.written = f.predicted_n, out.decoded = f.decoded_n;
        out.drafted = f.draft_n, out.drafts_kept = f.draft_accepted, out.prediction_kept = f.prediction_accepted;
        out.prompt_ms = f.prompt_ms, out.write_ms = f.predicted_ms;
        if (f.error) out.error = f.error;
        to_->done(out);
        delete this;
    }

private:
    nibbler::Sink* to_;
    CacheTrace* trace_;
    std::vector<TokenInfo> info_;
    std::vector<NibAlternative> top_;
};

class QwenEngine final : public Engine {
public:
    QwenEngine(std::unique_ptr<fp4::Engine> e, std::unique_ptr<Vision> vision, std::unique_ptr<CacheTrace> trace,
               std::unique_ptr<fp4::LogTo> log, std::span<const int32_t> wrap_up)
        : log_(std::move(log)), trace_(std::move(trace)), vision_(std::move(vision)), e_(std::move(e)),
          wrap_up_(wrap_up.begin(), wrap_up.end()) {}

    Result<> prepare(Prompt& prompt, bool cache) override {
        auto& p = static_cast<QwenPrompt&>(prompt);
        if (p.spans.empty()) return {};
        if (!vision_) return fail("pictures and videos are off: the model was loaded without its vision tower (--no-vision)");
        return vision_->prepare(p, cache);
    }

    Result<uint64_t> submit(const Request& r, Sink* sink) override {
        const auto& p = static_cast<const QwenPrompt&>(*r.prompt);
        std::vector<int32_t> ids;
        fp4::RequestSpec s;
        s.ids = p.tokens;
        if (!r.more.empty()) {
            ids.reserve(p.tokens.size() + r.more.size());
            ids = p.tokens;
            ids.insert(ids.end(), r.more.begin(), r.more.end());
            s.ids = ids;
        }
        s.segments = p.rendered.segments;
        if (!p.spans.empty()) {
            if (!p.rows_from) return fail(Fault::broken, "the request's pictures were not read: prepare() comes before submit()");
            if (!vision_ || !vision_->prepared(p))
                return fail(Fault::busy, "the model was loaded again while the request's pictures were read: send it again");
            s.media = p.rows;
        }
        s.sampling = {.temperature = r.sampling.temperature, .top_p = r.sampling.top_p, .min_p = r.sampling.min_p,
                      .top_k = r.sampling.top_k, .seed = r.sampling.seed,
                      .pen = {r.sampling.presence, r.sampling.frequency, r.sampling.repetition, r.sampling.last_n}};
        s.max_tokens = r.max_tokens;
        s.stop_ids = r.stop_ids;
        s.top_logprobs = r.top_logprobs;
        const bool thinking = p.thinking && std::ranges::find(r.more, kThinkClose) == r.more.end();
        if (thinking) {
            s.think.thinking = true;
            s.think.budget = r.think_budget;
            // without room for the sentence the thinking just ends
            const bool fits = r.think_budget + static_cast<int64_t>(wrap_up_.size()) < r.max_tokens;
            s.think.wrap = fits ? std::span<const int32_t>(wrap_up_) : kCloseThinking;
            s.think.close = kCloseThinking;
            s.think.loop_tokens = r.think_loop;
            s.think.after = p.after_thinking;
        }
        s.cache_salt = r.cache_salt;
        s.cache_prompt = r.cache;
        s.prediction = p.prediction.empty() ? r.prediction : p.prediction;
        s.unnumbered = p.unnumbered, s.views = p.views;
        s.call_names = p.names;
        s.call_names_now = p.names && s.ids.size() >= p.opening.size() &&
                           std::ranges::equal(p.opening, s.ids.last(p.opening.size()));
        if (r.grammar) {
            using From = fp4::RequestSpec::GrammarSpec::Start;
            s.grammar.program = std::make_shared<Program>(r.grammar);
            s.grammar.start = r.grammar_start == GrammarStart::trigger                      ? From::on_trigger
                              : r.grammar_start == GrammarStart::after_thinking && thinking ? From::after_think
                                                                                            : From::now;
            s.grammar.trigger = r.grammar_trigger;
        }
        s.one_call = r.one_call;
        s.watched = r.watched;
        auto relay = std::make_unique<Relay>(sink, trace_.get());
        auto id = e_->submit(s, relay.get());
        if (id) relay.release();   // NOLINT: done() deletes it
        return id;
    }

    void cancel(uint64_t request) override { e_->cancel(request); }

    Status status() const override {
        const fp4::StatusSnapshot from = e_->status();
        Status s;
        s.failed = from.failed;
        s.rounds = from.round, s.context = from.n_ctx, s.queued = from.queued;
        s.slots.resize(static_cast<size_t>(from.total_slots));
        for (size_t i = 0; i < s.slots.size(); ++i) {
            const fp4::SlotStatus& f = from.slots[i];
            Slot& t = s.slots[i];
            t.state = f.state == fp4::SlotState::idle      ? SlotState::idle
                      : f.state == fp4::SlotState::prefill ? SlotState::reading
                                                           : SlotState::writing;
            t.request = f.request;
            t.prompt_tokens = f.prompt_tokens, t.read = f.prefill_done, t.cached = f.reused;
            t.written = f.generated, t.max_tokens = f.max_tokens, t.context_used = f.ctx_used;
            t.drafted = f.drafts_offered, t.drafts_kept = f.drafts_accepted;
            t.first_token_s = f.ttft_s, t.prompt_ms = f.prompt_ms, t.tokens_per_s = f.tok_s;
            t.read_ms = f.read_ms, t.tokens_per_round = f.draft_len;
        }
        const fp4::CacheStatus& c = from.cache;
        s.conversations = c.conversations;
        s.lookups = c.lookups, s.hits = c.hits, s.tokens_reused = c.tokens_reused, s.evictions = c.evictions;
        return s;
    }

    std::string extras() const override {
        const fp4::StatusSnapshot s = e_->status();
        const fp4::CacheStatus& c = s.cache;
        std::string out(4096, '\0');
        json::Writer w(out.data(), out.size());
        w.begin_object().key("dense_w4").boolean(s.dense_w4);
        w.key("cache").begin_object();
        w.key("conversations").integer(c.conversations).key("idle").integer(c.idle);
        w.key("snapshots_used").integer(c.snapshots_used).key("snapshots").integer(c.snapshots);
        w.key("snapshots_taken").integer(c.snapshots_taken).key("snapshots_thinned").integer(c.snapshots_thinned);
        w.key("snapshots_dropped").integer(c.snapshots_dropped);
        w.key("takeovers").integer(c.takeovers).key("forks").integer(c.forks);
        w.key("evictions_snapshots").integer(c.evictions_snapshots).key("evictions_pages").integer(c.evictions_pages);
        w.key("evictions_branched").integer(c.evictions_branched);
        w.key("host_conversations").integer(c.host_conversations);
        w.key("host_saves").integer(c.host_saves).key("host_restores").integer(c.host_restores);
        w.key("divergences").integer(c.divergences).key("divergence_tokens_lost").integer(c.divergence_tokens_lost);
        w.end_object();
        w.key("read_ahead").begin_object();
        w.key("reads").integer(c.ahead_reads).key("tokens").integer(c.ahead_tokens).key("hits").integer(c.ahead_hits);
        w.key("used").integer(c.ahead_used).key("cancelled").integer(c.ahead_cancelled);
        w.key("dropped").integer(c.ahead_dropped).key("ms").number(c.ahead_ms);
        w.end_object();
        if (s.ngram_ssd) {
            w.key("ngram_ssd").begin_object();
            w.key("pages").unsigned_integer(s.ngram_pages).key("hits").unsigned_integer(s.ngram_hits);
            w.key("reads").unsigned_integer(s.ngram_reads).key("us").unsigned_integer(s.ngram_us);
            w.end_object();
        }
        if (vision_) add_vision(w);
        w.end_object();
        out.resize(w.ok() ? w.size() : 0);
        return out.empty() ? "{}" : out;
    }

    uint64_t routes(uint64_t since, size_t most, std::vector<Route>& out) const override {
        std::vector<fp4::RouteRecord> records(std::min<size_t>(most, 4096));
        fp4::RouteRead read;
        // here the number of the last record the caller has, there the first one it wants
        records.resize(e_->routes(since ? since + 1 : 0, records, &read));
        for (const fp4::RouteRecord& r : records) {
            Route& t = out.emplace_back(Route{r.seq, r.request, r.slot, r.token, {}});
            const uint8_t* e = &r.experts[0][0];
            t.experts.assign(e, e + sizeof r.experts);
        }
        return read.next - 1;
    }

private:
    void add_vision(json::Writer& w) const {
        const VisionStats s = vision_->stats();
        w.key("vision").begin_object().key("tower").string(vision_->description());
        w.key("prompts").unsigned_integer(s.prompts).key("pictures").unsigned_integer(s.pictures);
        w.key("videos").unsigned_integer(s.videos).key("spans").unsigned_integer(s.spans);
        w.key("cache_hits").unsigned_integer(s.hits).key("cache_misses").unsigned_integer(s.misses);
        w.key("evictions").unsigned_integer(s.evictions).key("cache_full").unsigned_integer(s.full);
        w.key("tower_calls").unsigned_integer(s.encoder_calls).key("tower_rows").unsigned_integer(s.encoder_rows);
        w.key("tower_ms").number(s.encoder_ms).key("read_ms").number(s.read_ms);
        w.key("cache_entries").unsigned_integer(s.entries).key("cache_rows").unsigned_integer(s.rows_cached);
        w.key("rows_in_use").unsigned_integer(s.rows_used).key("rows_capacity").unsigned_integer(s.rows);
        w.end_object();
    }

    std::unique_ptr<fp4::LogTo> log_;      // goes last: the engine's end has lines too
    std::unique_ptr<CacheTrace> trace_;    // these two go after the engine, which still ends its requests
    std::unique_ptr<Vision> vision_;       // and reads the pictures' rows
    std::unique_ptr<fp4::Engine> e_;
    std::vector<int32_t> wrap_up_;
};

}  // namespace

Result<std::unique_ptr<Engine>> open_engine(const fp4::Settings& settings, const Front& front, std::unique_ptr<Vision> vision,
                                            std::unique_ptr<CacheTrace> trace, std::unique_ptr<fp4::LogTo> log) {
    auto e = fp4::Engine::open(settings);
    if (!e) return std::unexpected(e.error());
    return std::make_unique<QwenEngine>(std::move(*e), std::move(vision), std::move(trace), std::move(log),
                                        front.facts().wrap_up);
}

}  // namespace qwen4
