// engine/src/cascade3/serve/c3_serve_proto.hpp - the Cascade-3 --serve line protocol, header-only.
//
// `strata-cascade3 --serve` speaks the stdin/stdout line protocol the other engine programs speak, with
// Cascade-3's own banner and a 5-field DONE (no drafter, no conversation cache, no expert counts).  The grammar
// is the family's - the one terminal/serve/nemochonk_kind.py documents for the NemoChonk engine, checked against
// its nc_main.cpp run_serve - with these Cascade-3 facts:
//
//   stdout   INFO engine=strata-cascade3-0 arch=nemotron_h_moe backend=<backend> max_ctx=<max_ctx>[ <extra> ...]
//            READY <max_ctx> stop
//            per request:  (PP <done> <total> <ms> <tok_s>)...   prefill progress, one per chunk of 64 prompt
//                          tokens and once when the prompt ends (the family's prompt-progress line; serve's
//                          parser reads it as the live prompt counter and a heartbeat)
//                         (T <id>)...  DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <finish>      ERR <message>
//            finish = stop | length | stopped (a STOP; serve reads `cancel` as the same thing)
//   stdin    GEN <max_new> [temperature=T | temp=T] [top_p=P] [top_k=K] [seed=S] [prefill=1] <id>,<id>,...
//            STOP      QUIT | EXIT
//
// The rules the loop keeps (the family's, byte for byte where the shapes are the same):
//
//   - The engine's sampling defaults are greedy (temperature 0, top_p 1.0, top_k 0, seed 42).  Serve resolves the
//     model card's sampling for a request that names none, so a direct user gets greedy.
//   - A key=value with a malformed value keeps its default; an unknown key=value (min_p=, image=, ...) is ignored
//     with no error.  The ids CSV may sit anywhere after max_new; the last non-key token wins.
//   - The ids are strict ints, comma-separated; empty items are skipped; no item at all, or a malformed one, is
//     ERR empty_prompt.  A prompt longer than max_ctx is ERR prompt_exceeds_ctx; a max_new that is not an int is
//     ERR invalid_max_new (a bare `GEN` included); a negative one is clamped to 0.
//   - prefill=1 (or max_new 0) is a prefill-only request: the prompt is read, no token is made, DONE says
//     `0 <prompt_tokens> <prompt_ms> 0.00 length`.
//   - The EOS token itself is printed (T <id>) and counted in `made`, then the request ends with finish `stop`.
//     Cascade-3 ends on the two ids 2 and 11 (c3_config.hpp's eos_token_ids; configurable below).
//   - finish `length` ends a request that made max_new tokens, or whose context is full (prompt + made >= max_ctx).
//   - A STOP cancels only the request that is running when it arrives (finish `stopped`): a prompt still being
//     read ends at the next chunk of kC3PrefillChunk tokens - the engine's prefill loop polls the stop hook -
//     and says DONE 0 ... stopped; a STOP that arrives between requests is dropped by the next one.  QUIT and
//     EXIT end the session with exit 0, and so does EOF; a bad line only errors, the session never dies of it.
//   - A step that fails prints ERR <message> with no DONE (the family's engines do the same) and the session
//     stays alive for the next request - except the prefill step's reserved kC3StoppedErr, the engine's own
//     "the stop hook fired mid-prompt" answer, which gets the DONE-stopped above, not an ERR.
//
// The engine's own work is one injected callback (C3StepFn): the first call of a request is the prefill - read
// the prompt, sample the first token - and every later call feeds the last generated token and samples the next
// one.  The session owns every line of the protocol, so the CPU test and the future CUDA binary print
// byte-identical output:
//
//   C3SessionOptions o;
//   o.backend = "cuda"; o.max_ctx = eng.max_ctx();
//   o.eos_token_ids.assign(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end());
//   o.extra_info = {"blocks=52", "vocab=131072"};      // INFO fields beyond the four fixed ones
//   C3ServeSession s(std::cin, std::cout, o,
//                    [&](const C3GenRequest& r, const std::vector<int>& gen, int& next, std::string& err) {
//                        return gen.empty() ? eng.prefill_and_sample(r, next, err) : eng.step(r, next, err);
//                    });
//   return s.run();
//
// run() is single-threaded (it reads stdin itself).  A host that learns of a STOP another way (its own reader
// thread) calls request_stop(); the running request sees it before its next step.  A host that wants to feed the
// loop itself (a reader thread owns stdin) drives handle_line() and handle_eof() instead of run().
//
// No dependencies: the engine tickets and the tests include this alone, and it builds on a CPU-only node.
#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <istream>
#include <sstream>
#include <string>
#include <vector>

namespace strata::cascade3::serve {

// ---- the request and the finish reasons ----

enum class C3Finish : uint8_t {
    Stop = 0,     // the model made an end-of-turn token (Cascade-3: ids 2 or 11)
    Length = 1,   // max_new made (or the context is full, or the request asked for prefill only)
    Stopped = 2,  // a STOP ended it; serve reads `stopped` (and `cancel`) as a cancel
};

inline const char* c3_finish_name(C3Finish finish) {
    switch (finish) {
    case C3Finish::Stop: return "stop";
    case C3Finish::Stopped: return "stopped";
    case C3Finish::Length: break;
    }
    return "length";
}

// The prefill's progress cadence: the engine's prefill loop reports the prompt read every this many tokens, and
// once more when the prompt ends.  64, the family's chunk size (serve's PP pacing assumes a chunk of about this).
inline constexpr size_t kC3PrefillChunk = 64;

// The prefill step's reserved error: "the prefill was aborted by the stop hook".  run_gen answers it with the
// finish-stopped DONE (a prompt still being read says DONE 0 ... stopped), not an ERR - only the engine sets it,
// when its own poll fired, so a step that fails for any other reason keeps its own error text and stays an ERR.
inline constexpr const char* kC3StoppedErr = "stopped";

// The two lines one progress point prints: the protocol's PP on stdout (server.py's parser reads it as the live
// prompt counter, the silence heartbeat and the next chunk's allowance) and the [c3] log twin on stderr (where
// the [c3] perf line goes).  ms is elapsed since the prefill started, tok_s the cumulative mean.
inline std::string c3_pp_line(size_t done, size_t total, double ms, double tok_s) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "PP %zu %zu %.0f %.1f", done, total, ms, tok_s);
    return std::string(buf);
}

inline std::string c3_pp_log_line(size_t done, size_t total, double ms, double tok_s) {
    char buf[80];
    std::snprintf(buf, sizeof buf, "[c3] pp: %zu/%zu (%.0f ms, %.1f tok/s)", done, total, ms, tok_s);
    return std::string(buf);
}

struct C3GenRequest {
    int max_new = 128;         // the GEN's first field; a negative one arrives clamped to 0, prefill=1 forces 0
    float temperature = 0.0f;  // 0 is greedy (the engine's default; serve resolves the model card's sampling itself)
    float top_p = 1.0f;        // 1.0 is no cutoff
    int top_k = 0;             // 0 disables the cutoff (the sampler clamps what arrives)
    uint64_t seed = 42;
    bool prefill_only = false;  // prefill=1 arrived; max_new is already 0 then, the flag only tells the engine why
    std::vector<int> prompt;    // the request's token ids, as they arrived
};

struct C3SessionOptions {
    const char* engine_name = "strata-cascade3-0";
    const char* arch = "nemotron_h_moe";
    std::string backend = "cuda";
    int max_ctx = 131072;
    std::vector<int> eos_token_ids{2, 11};  // Cascade-3's two end-of-turn ids (c3_config.hpp's eos_token_ids)
    std::vector<std::string> extra_info;    // INFO fields beyond the four fixed ones ("blocks=52", "vocab=N", ...)

    // Optional: the host's per-GEN hook.  It fires once per GEN that reaches a DONE, right after the DONE line's
    // numbers are known - the tokens made, the prompt tokens, the decode phase's wall time in ms.  A GEN that ends
    // before a DONE (a parse error, an idle stop, a failed step) fires nothing.  Empty by default (no call), which
    // keeps the CPU path's output byte-identical; the CUDA serve uses it for the [c3] perf line on stderr.
    std::function<void(int made, size_t prompt_tokens, double decode_ms)> on_gen_done;
};

// ---- the strict number readers (nc_main.cpp has the same: a value is the whole token or it is no value) ----

inline bool c3_parse_i32(const std::string& s, int& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < INT32_MIN || v > INT32_MAX) return false;
    out = (int)v;
    return true;
}

inline bool c3_parse_u64(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return false;
    out = (uint64_t)v;
    return true;
}

inline bool c3_parse_f32(const std::string& s, float& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

// The ids CSV: every item a whole int; empty items (",,") are skipped; no item at all, or a malformed one, fails
// (the caller's ERR empty_prompt).
inline bool c3_parse_id_csv(const std::string& s, std::vector<int>& out) {
    out.clear();
    if (s.empty()) return false;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int v = 0;
        if (!c3_parse_i32(item, v)) return false;
        out.push_back(v);
    }
    return !out.empty();
}

// One GEN line.  Takes the whole line (it must start with "GEN ", or be the bare word, which is then a GEN with
// no max_new); anything else is the dispatcher's unknown-command error, not this parser's.  False (err set) is
// one of the family's ERR codes: invalid_max_new, empty_prompt, prompt_exceeds_ctx.  Nothing else on the line
// can error: a malformed value keeps its default, an unknown key=value is ignored.
inline bool c3_parse_gen(const std::string& line, const C3SessionOptions& opts, C3GenRequest& req, std::string& err) {
    req = C3GenRequest{};
    const std::string rest = (line.size() >= 4 && line.compare(0, 4, "GEN ") == 0) ? line.substr(4) : std::string();
    std::istringstream iss(rest);

    std::string max_new_str;
    if (!(iss >> max_new_str) || !c3_parse_i32(max_new_str, req.max_new)) {
        err = "invalid_max_new";
        return false;
    }
    if (req.max_new < 0) req.max_new = 0;

    float temp = req.temperature, top_p = req.top_p;
    int top_k = req.top_k, prefill = 0;
    uint64_t seed = req.seed;
    std::string tok, csv;
    while (iss >> tok) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            csv = tok;  // the ids CSV: the last non-key token wins
            continue;
        }
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        if (key == "temperature" || key == "temp") {
            float f = temp;
            if (c3_parse_f32(val, f)) temp = f;
        } else if (key == "top_p") {
            float f = top_p;
            if (c3_parse_f32(val, f)) top_p = f;
        } else if (key == "top_k") {
            int i = top_k;
            if (c3_parse_i32(val, i)) top_k = i;
        } else if (key == "seed") {
            uint64_t u = seed;
            if (c3_parse_u64(val, u)) seed = u;
        } else if (key == "prefill") {
            int i = 0;
            if (c3_parse_i32(val, i) && i != 0) prefill = 1;
        }
        // an unknown key=value is ignored (no error), as the family's engines ignore it
    }

    std::vector<int> ids;
    if (!c3_parse_id_csv(csv, ids)) {
        err = "empty_prompt";
        return false;
    }
    if ((int)ids.size() > opts.max_ctx) {
        err = "prompt_exceeds_ctx";
        return false;
    }
    req.temperature = temp;
    req.top_p = top_p;
    req.top_k = top_k;
    req.seed = seed;
    req.prefill_only = prefill != 0;
    if (req.prefill_only) req.max_new = 0;
    req.prompt = std::move(ids);
    return true;
}

// The engine's decode step, injected so the CPU test and the CUDA binary share this code.  The first call of a
// request (generated empty) is the prefill: read the whole prompt and sample the first token.  Every later call
// feeds the last generated token and samples the next one.  False (err set) fails the request: the session
// prints ERR <message> with no DONE and stays alive.
using C3StepFn = std::function<bool(const C3GenRequest& req, const std::vector<int>& generated, int& next_id,
                                    std::string& err)>;

// One --serve session: the banner, then the line loop.  Lines are read from `in` (one at a time, CRLF tolerated,
// empty lines skipped) and every line the session prints goes to `out` with a flush - the server reads one line
// at a time, so a token must be out before the next step blocks.  run() returns 0 on QUIT, EXIT or EOF; nothing
// else ends the session, and a bad line only errors.
class C3ServeSession {
  public:
    C3ServeSession(std::istream& in, std::ostream& out, C3SessionOptions opts, C3StepFn step)
        : in_(in), out_(out), opts_(std::move(opts)), step_(std::move(step)) {}

    // A STOP the loop has not read itself (a threaded host's reader, a test's callback).  The same flag the STOP
    // line sets: it cancels the request that is running when it arrives; the next request's start drops it.
    void request_stop() { stop_.store(true, std::memory_order_release); }
    bool stop_requested() const { return stop_.load(std::memory_order_acquire); }

    // One input line, no trailing newline.  False when the session is over (QUIT, EXIT).  Public so a host with
    // its own stdin reader can drive the loop itself; run() is the plain single-threaded shape.
    bool handle_line(const std::string& line) {
        if (line.empty()) return true;
        if (line == "STOP") {
            request_stop();
            return true;
        }
        if (line == "QUIT" || line == "EXIT") return false;
        if (line.compare(0, 4, "GEN ") == 0 || line == "GEN") {
            stop_.store(false, std::memory_order_release);  // an idle STOP is dropped: it cancels no future request
            run_gen(line);
            return true;
        }
        say_err("expected GEN, STOP or QUIT");
        return true;
    }

    // Print the startup banner (INFO + READY).  Called by run() and by threaded hosts driving handle_line().
    void print_banner() {
        std::string info = std::string("INFO engine=") + opts_.engine_name + " arch=" + opts_.arch +
                           " backend=" + opts_.backend + " max_ctx=" + std::to_string(opts_.max_ctx);
        for (const std::string& kv : opts_.extra_info) info += " " + kv;
        say(info);
        say("READY " + std::to_string(opts_.max_ctx) + " stop");
    }

    // The client's side of the pipe is gone.  A clean end, like QUIT.
    void handle_eof() {}

    // The banner, then the line loop, to EOF.  0 always (the family's engines end their serve loop with 0).
    int run() {
        print_banner();
        std::string line;
        while (std::getline(in_, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (!handle_line(line)) return 0;
        }
        handle_eof();
        return 0;
    }

  private:
    void run_gen(const std::string& line) {
        C3GenRequest req;
        std::string err;
        if (!c3_parse_gen(line, opts_, req, err)) {
            say_err(err);
            return;
        }
        const size_t pt = req.prompt.size();

        // The prefill: the whole prompt is read and the first token is sampled in the first step call.  A stop
        // that arrived before the step (a host thread's, between the dispatch and the step) ends the request with
        // no token, and so does one that arrives while the step runs.
        if (stop_.load(std::memory_order_acquire)) {
            emit_done(0, pt, C3Finish::Stopped, 0.0, 0.0);
            return;
        }
        int first = 0;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int> generated;
        if (!step_(req, generated, first, err)) {
            if (err == kC3StoppedErr) {  // the engine aborted the prefill on the stop hook: the prompt-stop
                                         // answer, not a failure - the same shape the post-step stop below says
                emit_done(0, pt, C3Finish::Stopped, elapsed_ms(t0), 0.0);
                fire_gen_done(0, pt, 0.0);
                return;
            }
            say_err(err);
            return;
        }
        const double prompt_ms = elapsed_ms(t0);
        if (stop_.load(std::memory_order_acquire)) {
            emit_done(0, pt, C3Finish::Stopped, prompt_ms, 0.0);
            fire_gen_done(0, pt, 0.0);
            return;
        }
        if (req.max_new <= 0) {  // prefill only: the prompt is read, no token is made
            emit_done(0, pt, C3Finish::Length, prompt_ms, 0.0);
            fire_gen_done(0, pt, 0.0);
            return;
        }

        // The decode: every token is printed as it is made, the EOS token included, and the request ends on the
        // first EOS id, at the cap (max_new or a full context) or on a stop.  A step that fails prints ERR with
        // no DONE and the session stays alive.
        const auto t1 = std::chrono::steady_clock::now();
        int made = 0;
        C3Finish finish = C3Finish::Length;
        emit_token(first);
        generated.push_back(first);
        made = 1;
        if (is_eos(first)) {
            finish = C3Finish::Stop;
        } else {
            for (;;) {
                if (made >= req.max_new || pt + (size_t)made >= (size_t)opts_.max_ctx) {
                    finish = C3Finish::Length;
                    break;
                }
                if (stop_.load(std::memory_order_acquire)) {
                    finish = C3Finish::Stopped;
                    break;
                }
                int next = 0;
                if (!step_(req, generated, next, err)) {
                    say_err(err);
                    return;
                }
                emit_token(next);
                generated.push_back(next);
                ++made;
                if (is_eos(next)) {
                    finish = C3Finish::Stop;
                    break;
                }
            }
        }
        const double decode_ms = elapsed_ms(t1);
        emit_done(made, pt, finish, prompt_ms, decode_ms);
        fire_gen_done(made, pt, decode_ms);
    }

    void emit_token(int id) { say("T " + std::to_string(id)); }

    void emit_done(int made, size_t prompt_tokens, C3Finish finish, double prompt_ms, double decode_ms) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "DONE %d %zu %.2f %.2f %s", made, prompt_tokens, prompt_ms, decode_ms,
                      c3_finish_name(finish));
        say(buf);
    }

    // The host's per-GEN hook, once per GEN that reached a DONE (C3SessionOptions.on_gen_done's contract).
    void fire_gen_done(int made, size_t prompt_tokens, double decode_ms) {
        if (opts_.on_gen_done) opts_.on_gen_done(made, prompt_tokens, decode_ms);
    }

    void say(const std::string& s) {
        out_ << s << '\n';
        out_.flush();
    }

    void say_err(const std::string& msg) { say("ERR " + msg); }

    bool is_eos(int id) const {
        for (int e : opts_.eos_token_ids)
            if (e == id) return true;
        return false;
    }

    static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    std::istream& in_;
    std::ostream& out_;
    C3SessionOptions opts_;
    C3StepFn step_;
    std::atomic<bool> stop_{false};
};

}  // namespace strata::cascade3::serve
