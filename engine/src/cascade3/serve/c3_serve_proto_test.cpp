// engine/src/cascade3/serve/c3_serve_proto_test.cpp - the Cascade-3 --serve line protocol, on the CPU (no model, no GPU).
//
// The banner, a GEN's parsing and its ERR codes, the per-token T lines, the EOS stop on Cascade-3's two end-of-turn
// ids, the length cap and the full-context one, a STOP mid-request and an idle one dropped, the prefill-only
// request and the clean QUIT/EXIT/EOF exit - the whole grammar the future strata-cascade3 binary speaks, exercised
// through the same session the engine will use (the step callback stands in for the engine).
#include "c3_serve_proto.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace strata::cascade3::serve;

static int g_failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

static std::vector<std::string> split_lines(const std::string& s) {
    std::vector<std::string> out;
    size_t p = 0;
    while (p < s.size()) {
        const size_t e = s.find('\n', p);
        if (e == std::string::npos) {
            out.push_back(s.substr(p));
            break;
        }
        out.push_back(s.substr(p, e - p));
        p = e + 1;
    }
    return out;
}

// Run one session over `in_text` and return the lines it printed.
static std::vector<std::string> feed(const std::string& in_text, C3SessionOptions opts, C3StepFn step, int* rc = nullptr) {
    std::istringstream in(in_text);
    std::ostringstream out;
    C3ServeSession s(in, out, std::move(opts), std::move(step));
    const int code = s.run();
    if (rc) *rc = code;
    return split_lines(out.str());
}

static const std::string* find_line(const std::vector<std::string>& lines, const char* prefix) {
    for (const std::string& l : lines)
        if (l.rfind(prefix, 0) == 0) return &l;
    return nullptr;
}

static std::vector<std::string> fields(const std::string& line) {
    std::vector<std::string> f;
    std::istringstream ss(line);
    std::string t;
    while (ss >> t) f.push_back(t);
    return f;
}

// What the step calls saw: the request of every call, and how many tokens the session had already taken when it
// was made (0 on the prefill call).
struct StepRecord {
    std::vector<C3GenRequest> reqs;
    std::vector<size_t> gen_sizes;
};

// A step that hands out the script's tokens in order (the last repeats when the script runs out).
static C3StepFn scripted_step(std::vector<int> script, StepRecord* rec) {
    return [script, rec](const C3GenRequest& req, const std::vector<int>& generated, int& next, std::string&) {
        if (rec) {
            rec->reqs.push_back(req);
            rec->gen_sizes.push_back(generated.size());
        }
        next = script.empty() ? 0 : script[(generated.size()) % script.size()];
        return true;
    };
}

static C3SessionOptions test_opts() {
    C3SessionOptions opts;
    opts.backend = "cpu";
    opts.max_ctx = 4096;
    return opts;
}

static void check_done(const std::vector<std::string>& out, const char* made, const char* prompt_tokens,
                       const char* finish, const std::string& what) {
    const std::string* done = find_line(out, "DONE ");
    if (!done) {
        check(false, what + " (no DONE line)");
        return;
    }
    const std::vector<std::string> f = fields(*done);
    const bool ok = f.size() == 6 && f[0] == "DONE" && f[1] == made && f[2] == prompt_tokens && f[5] == finish &&
                    std::strtod(f[3].c_str(), nullptr) >= 0.0 && std::strtod(f[4].c_str(), nullptr) >= 0.0;
    check(ok, what + " (" + *done + ")");
}

static size_t count_lines(const std::vector<std::string>& lines, const char* prefix) {
    size_t n = 0;
    for (const std::string& l : lines)
        if (l.rfind(prefix, 0) == 0) ++n;
    return n;
}

static void t_banner() {
    std::printf("c3_serve_proto_test: the INFO and READY banner\n");
    int rc = -1;
    const auto out = feed("QUIT\n", test_opts(),
                          [](const C3GenRequest&, const std::vector<int>&, int&, std::string&) { return false; }, &rc);
    check(rc == 0, "QUIT ends the session with exit 0");
    check(out.size() == 2, "a QUIT-only session prints the banner and nothing else");
    check(out.size() == 2 && out[0] == "INFO engine=strata-cascade3-0 arch=nemotron_h_moe backend=cpu max_ctx=4096",
          "INFO engine=strata-cascade3-0 arch=nemotron_h_moe backend=<b> max_ctx=<n>");
    check(out.size() == 2 && out[1] == "READY 4096 stop", "READY <max_ctx> stop");

    C3SessionOptions opts = test_opts();
    opts.extra_info = {"blocks=52", "vocab=131072"};
    const auto out2 = feed("QUIT\n", opts,
                           [](const C3GenRequest&, const std::vector<int>&, int&, std::string&) { return false; });
    check(out2.size() == 2 && out2[0] == "INFO engine=strata-cascade3-0 arch=nemotron_h_moe backend=cpu max_ctx=4096"
                                     " blocks=52 vocab=131072",
          "the INFO's extra fields follow max_ctx");
}

static void t_gen_sampling() {
    std::printf("c3_serve_proto_test: a valid GEN with the sampling keys\n");
    C3SessionOptions opts = test_opts();
    StepRecord rec;
    int rc = -1;
    const auto out = feed("GEN 4 temperature=0.7 top_p=0.9 top_k=40 seed=7 5,6,7\nQUIT\n", opts,
                          scripted_step({100, 101, 102, 103}, &rec), &rc);
    check(rc == 0, "the session ends cleanly");
    check(out.size() == 7, "banner + 4 T lines + DONE");
    check(out.size() == 7 && out[2] == "T 100" && out[3] == "T 101" && out[4] == "T 102" && out[5] == "T 103",
          "one T line per token, in order");
    check_done(out, "4", "3", "length", "the cap made the finish");

    bool req_ok = rec.reqs.size() == 4 && rec.reqs[0].max_new == 4 && rec.reqs[0].prompt.size() == 3 &&
                  rec.reqs[0].prompt[0] == 5 && rec.reqs[0].prompt[1] == 6 && rec.reqs[0].prompt[2] == 7;
    check(req_ok, "the callback saw the request (max_new 4, prompt 5,6,7)");
    const C3GenRequest& r = rec.reqs.empty() ? C3GenRequest{} : rec.reqs[0];
    check(rec.reqs.size() == 4 && r.temperature > 0.69f && r.temperature < 0.71f, "temperature=0.7 arrived");
    check(rec.reqs.size() == 4 && r.top_p > 0.89f && r.top_p < 0.91f, "top_p=0.9 arrived");
    check(rec.reqs.size() == 4 && r.top_k == 40 && r.seed == 7, "top_k=40 and seed=7 arrived");
    check(rec.gen_sizes == std::vector<size_t>({0, 1, 2, 3}), "the first call is the prefill, the rest feed one token");
}

static void t_temp_alias_and_fresh_defaults() {
    std::printf("c3_serve_proto_test: the temp= alias and the per-request defaults\n");
    C3SessionOptions opts = test_opts();
    StepRecord rec;
    const auto out = feed("GEN 2 temp=0.5 9,9\nGEN 2 9,9\nQUIT\n", opts, scripted_step({1, 2, 3, 4}, &rec));
    check(out.size() == 8, "banner + 2 x (2 T lines + DONE)");
    check(rec.reqs.size() == 4 && rec.reqs[0].temperature > 0.49f && rec.reqs[0].temperature < 0.51f,
          "temp= is the alias of temperature=");
    const bool fresh = rec.reqs.size() == 4 && rec.reqs[2].temperature == 0.0f && rec.reqs[2].top_p == 1.0f &&
                       rec.reqs[2].top_k == 0 && rec.reqs[2].seed == 42;
    check(fresh, "a request that names no key keeps the engine defaults (greedy, no carry-over)");
    check(rec.reqs.size() == 4 && rec.reqs[0].seed == 42 && rec.reqs[2].seed == 42,
          "the seed default is 42 (the family's)");
}

static void t_eos() {
    std::printf("c3_serve_proto_test: the EOS stop on Cascade-3's two end-of-turn ids\n");
    C3SessionOptions opts = test_opts();
    int rc = -1;

    const auto out2 = feed("GEN 8 5,6,7\nQUIT\n", opts, scripted_step({20, 21, 2}, nullptr), &rc);
    check(rc == 0, "the session ends cleanly");
    check(out2.size() == 6 && out2[2] == "T 20" && out2[3] == "T 21" && out2[4] == "T 2",
          "id 2 ends the request and is itself printed");
    check_done(out2, "3", "3", "stop", "finish stop on id 2 (the EOS token is counted in made)");

    const auto out11 = feed("GEN 8 5,6,7\nQUIT\n", opts, scripted_step({30, 11}, nullptr), &rc);
    check(out11.size() == 5 && out11[2] == "T 30" && out11[3] == "T 11", "id 11 ends the request the same way");
    check_done(out11, "2", "3", "stop", "finish stop on id 11");

    const auto outp = feed("GEN 2 2,5\nQUIT\n", opts, scripted_step({40, 41}, nullptr), &rc);
    check(outp.size() == 5 && outp[2] == "T 40" && outp[3] == "T 41",
          "an EOS id inside the prompt stops nothing (only made tokens are checked)");
    check_done(outp, "2", "2", "length", "the prompt's EOS id leaves the request running");
}

static void t_length_cap() {
    std::printf("c3_serve_proto_test: the length cap\n");
    C3SessionOptions opts = test_opts();
    int rc = -1;
    const auto out = feed("GEN 3 5,6,7\nQUIT\n", opts, scripted_step({1000}, nullptr), &rc);
    check(out.size() == 6 && count_lines(out, "T ") == 3, "exactly max_new T lines");
    check_done(out, "3", "3", "length", "the cap ends the request with finish length");

    // The context guard: a prompt that fills the context to its last token leaves room for one token only.
    C3SessionOptions small = test_opts();
    small.max_ctx = 6;
    const auto outc = feed("GEN 8 5,6,7,8\nQUIT\n", small, scripted_step({50, 51}, nullptr), &rc);
    check(outc.size() == 5 && count_lines(outc, "T ") == 2, "a prompt one token short of the context makes two");
    check_done(outc, "2", "4", "length", "the full context ends it (finish length), the session alive");
}

static void t_prompt_exceeds_ctx() {
    std::printf("c3_serve_proto_test: the prompt-against-context ERRs\n");
    C3SessionOptions opts = test_opts();
    opts.max_ctx = 8;
    int rc = -1;
    const auto out = feed("GEN 2 1,2,3,4,5,6,7,8,9\nQUIT\n", opts,
                          [](const C3GenRequest&, const std::vector<int>&, int&, std::string&) { return false; }, &rc);
    const std::string* err = find_line(out, "ERR ");
    check(err != nullptr && *err == "ERR prompt_exceeds_ctx", "a prompt longer than max_ctx is ERR prompt_exceeds_ctx");
    check(rc == 0, "the session stays alive after the ERR");
}

static void t_malformed() {
    std::printf("c3_serve_proto_test: the malformed GENs err, the session stays alive\n");
    C3SessionOptions opts = test_opts();
    StepRecord rec;
    int rc = -1;
    const auto out = feed("GEN x 1,2\n"
                          "GEN\n"
                          "GEN 4\n"
                          "GEN 4 1,x,3\n"
                          "GEN 4 ,,,\n"
                          "HELLO\n"
                          "GEN 2 temperature=0.5 5,6\n"
                          "QUIT\n",
                          opts, scripted_step({100, 101}, &rec), &rc);
    check(rc == 0, "the session ends cleanly after the bad lines");
    check(out.size() == 11, "banner + 6 ERRs + 2 T lines + DONE");
    if (out.size() == 11) {
        check(out[2] == "ERR invalid_max_new", "a max_new that is not an int is ERR invalid_max_new");
        check(out[3] == "ERR invalid_max_new", "a bare GEN (no max_new at all) is ERR invalid_max_new");
        check(out[4] == "ERR empty_prompt", "a GEN with no ids is ERR empty_prompt");
        check(out[5] == "ERR empty_prompt", "a malformed id in the CSV is ERR empty_prompt");
        check(out[6] == "ERR empty_prompt", "an ids CSV of empty items is ERR empty_prompt");
        check(out[7] == "ERR expected GEN, STOP or QUIT", "a line that is no command is ERR, not a crash");
        check(out[8] == "T 100" && out[9] == "T 101", "the GEN after the bad ones still runs");
    }
    check_done(out, "2", "2", "length", "the session survived every bad line");
    check(rec.reqs.size() == 2 && rec.reqs[1].temperature > 0.49f && rec.reqs[1].temperature < 0.51f,
          "a malformed value on a known key would keep its default, a good one arrives");
}

static void t_stop() {
    std::printf("c3_serve_proto_test: STOP handling\n");

    // A STOP that arrives while a request runs (here: the step's host sets it, as a reader thread would).
    C3SessionOptions opts = test_opts();
    std::istringstream in("GEN 8 5,6,7\nQUIT\n");
    std::ostringstream out;
    C3ServeSession* sess = nullptr;
    C3StepFn step = [&sess](const C3GenRequest&, const std::vector<int>& generated, int& next, std::string&) {
        if (generated.size() >= 2 && sess != nullptr) sess->request_stop();
        next = 90 + (int)generated.size();
        return true;
    };
    C3ServeSession s(in, out, opts, step);
    sess = &s;
    const int rc = s.run();
    const auto lines = split_lines(out.str());
    check(rc == 0, "the session ends cleanly after the cancelled request");
    check(lines.size() == 6 && lines[2] == "T 90" && lines[3] == "T 91" && lines[4] == "T 92",
          "the tokens made before the stop are printed");
    check_done(lines, "3", "3", "stopped", "the stop ends the request with finish stopped");

    // A STOP between requests is dropped by the next one (the family's rule).
    int rc2 = -1;
    const auto out2 = feed("STOP\nGEN 2 1,2\nQUIT\n", test_opts(), scripted_step({40, 41}, nullptr), &rc2);
    check(out2.size() == 5 && out2[2] == "T 40" && out2[3] == "T 41",
          "an idle STOP is dropped: the request after it runs to its end");
    check_done(out2, "2", "2", "length", "finish length, not stopped");

    // A STOP then a QUIT: nothing to cancel, a clean end.
    int rc3 = -1;
    const auto out3 = feed("STOP\nQUIT\n", test_opts(),
                           [](const C3GenRequest&, const std::vector<int>&, int&, std::string&) { return false; }, &rc3);
    check(rc3 == 0 && out3.size() == 2, "STOP then QUIT ends with exit 0 and the banner only");
}

static void t_prefill_only() {
    std::printf("c3_serve_proto_test: the prefill-only requests\n");
    C3SessionOptions opts = test_opts();
    StepRecord rec;
    int rc = -1;
    const auto out = feed("GEN 0 5,6,7\nQUIT\n", opts, scripted_step({77}, &rec), &rc);
    check(rc == 0 && count_lines(out, "T ") == 0, "no token is made");
    check(rec.gen_sizes.size() == 1 && rec.gen_sizes[0] == 0, "the prompt is read (one prefill call)");
    check_done(out, "0", "3", "length", "DONE 0 <prompt_tokens> <prompt_ms> 0.00 length");
    const std::string* done = find_line(out, "DONE ");
    check(done != nullptr && fields(*done).size() == 6 && fields(*done)[4] == "0.00",
          "the prefill-only DONE's decode time is 0.00");

    const auto outk = feed("GEN 0 prefill=1 5,6,7\nQUIT\n", opts, scripted_step({77}, nullptr), &rc);
    check(count_lines(outk, "T ") == 0, "prefill=1 is a prefill-only request too");
    check_done(outk, "0", "3", "length", "the prefill=1 request says length");

    const auto outn = feed("GEN -3 5,6,7\nQUIT\n", opts, scripted_step({77}, nullptr), &rc);
    check_done(outn, "0", "3", "length", "a negative max_new is clamped to a prefill-only request");
}

static void t_unknown_key() {
    std::printf("c3_serve_proto_test: the unknown key=value is ignored\n");
    C3SessionOptions opts = test_opts();
    StepRecord rec;
    const auto out = feed("GEN 2 foo=bar image=x 5,6\nQUIT\n", opts, scripted_step({60, 61}, &rec));
    check(out.size() == 5 && out[2] == "T 60" && out[3] == "T 61", "the request runs as if the keys were not there");
    check(rec.reqs.size() == 2 && rec.reqs[0].temperature == 0.0f && rec.reqs[0].top_p == 1.0f && rec.reqs[0].top_k == 0 &&
              rec.reqs[0].seed == 42,
          "the defaults stand (no error, no change)");
}

static void t_exit_and_eof() {
    std::printf("c3_serve_proto_test: EXIT, EOF, CRLF and blank lines\n");
    C3SessionOptions opts = test_opts();
    int rc = -1;
    const auto out = feed("EXIT\n", opts,
                          [](const C3GenRequest&, const std::vector<int>&, int&, std::string&) { return false; }, &rc);
    check(rc == 0 && out.size() == 2, "EXIT is QUIT's alias");

    const auto oute = feed("", opts,
                           [](const C3GenRequest&, const std::vector<int>&, int&, std::string&) { return false; }, &rc);
    check(rc == 0 && oute.size() == 2, "EOF ends the session cleanly (the banner, then exit 0)");

    const auto outr = feed("GEN 2 1,2\r\n\nQUIT\r\n", opts, scripted_step({70, 71}, nullptr), &rc);
    check(rc == 0, "a CRLF line ending and a blank line are skipped");
    check(outr.size() == 5 && outr[2] == "T 70" && outr[3] == "T 71", "the CRLF request still ran");
}

// The per-GEN done hook: once per GEN that reaches a DONE, carrying the DONE's made, prompt tokens and decode
// window; the paths that end before a DONE (a parse error, a failed step) fire nothing, and the default (empty)
// hook stays a no-op.
static void t_gen_done_hook() {
    std::printf("c3_serve_proto_test: the per-GEN done hook\n");
    struct Fired {
        int count = 0;
        int made = -1;
        size_t pt = 0;
        double ms = -1.0;
    };

    C3SessionOptions opts = test_opts();
    StepRecord rec;
    Fired fired;
    opts.on_gen_done = [&fired](int made, size_t pt, double ms) {
        ++fired.count;
        fired.made = made;
        fired.pt = pt;
        fired.ms = ms;
    };
    int rc = -1;
    const auto out = feed("GEN 3 5,6,7\nQUIT\n", opts, scripted_step({1000, 1001, 1002, 1003}, &rec), &rc);
    check(rc == 0, "the session ends cleanly");
    check(fired.count == 1 && fired.made == 3 && fired.pt == 3,
          "one fire per completed GEN, the DONE's made and prompt tokens");
    check(fired.ms >= 0.0, "the fire carries the decode window");

    Fired two;
    C3SessionOptions o2 = test_opts();
    o2.on_gen_done = [&two](int made, size_t, double) {
        ++two.count;
        two.made = made;
    };
    const auto out2 = feed("GEN 2 9,9\nGEN 2 9,9\nQUIT\n", o2, scripted_step({1, 2, 3, 4, 5}, nullptr), &rc);
    check(two.count == 2 && two.made == 2 && count_lines(out2, "DONE ") == 2,
          "two GENs, two fires (the last one's numbers stand)");

    Fired prefill;
    C3SessionOptions o3 = test_opts();
    o3.on_gen_done = [&prefill](int made, size_t, double) {
        ++prefill.count;
        prefill.made = made;
    };
    const auto out3 = feed("GEN 0 5,6,7\nQUIT\n", o3, scripted_step({77}, nullptr), &rc);
    check(prefill.count == 1 && prefill.made == 0 && count_lines(out3, "T ") == 0,
          "a prefill-only GEN fires once, made 0");

    Fired none;
    C3SessionOptions o4 = test_opts();
    o4.on_gen_done = [&none](int, size_t, double) { ++none.count; };
    const auto out4 = feed("GEN x 1,2\nQUIT\n", o4, scripted_step({1}, nullptr), &rc);
    check(find_line(out4, "ERR invalid_max_new") != nullptr && none.count == 0, "a parse error fires no hook");

    Fired none2;
    C3SessionOptions o5 = test_opts();
    o5.on_gen_done = [&none2](int, size_t, double) { ++none2.count; };
    const auto out5 = feed("GEN 2 5,6\nQUIT\n", o5,
                           [](const C3GenRequest&, const std::vector<int>&, int&, std::string& err) {
                               err = "boom";
                               return false;
                           },
                           &rc);
    check(find_line(out5, "ERR boom") != nullptr && none2.count == 0, "a failed step fires no hook");

    check(!test_opts().on_gen_done, "the default options carry no hook");
}

static void t_prompt_stop_and_progress() {
    std::printf("c3_serve_proto_test: the prompt-stop (mid-prefill STOP) and the progress lines\n");

    // The progress lines' exact formats (what the engine's printer sends to stdout and stderr).
    check(c3_pp_line(64, 4096, 1230.4, 51.996) == "PP 64 4096 1230 52.0", "the PP line's exact format");
    check(c3_pp_log_line(64, 4096, 1230.4, 51.996) == "[c3] pp: 64/4096 (1230 ms, 52.0 tok/s)",
          "the [c3] pp line's exact format");

    // A prefill aborted by the stop hook: the engine answers the reserved error, the session says the
    // finish-stopped DONE (a prompt still being read says DONE 0 ... stopped), not an ERR, and the
    // session stays alive for the next request.
    struct Fired {
        int count = 0;
        int first_made = -1;
        int made = -1;
    } fired;
    C3SessionOptions opts = test_opts();
    opts.on_gen_done = [&fired](int made, size_t, double) {
        if (fired.count == 0) fired.first_made = made;
        fired.made = made;
        ++fired.count;
    };
    std::string long_ids;                              // 120 ids: a read long enough to be worth stopping
    for (int i = 0; i < 120; ++i) long_ids += (i ? ",5" : "5");
    int rc = -1;
    const auto out = feed(
        "GEN 4 " + long_ids + "\nGEN 2 1,2\nQUIT\n", opts,
        [](const C3GenRequest& req, const std::vector<int>& generated, int& next, std::string& err) {
            if (generated.empty()) {          // the prefill call: the long one's stop hook fired mid-prompt
                if (req.prompt.size() > 4) {
                    err = kC3StoppedErr;
                    return false;
                }
            }
            next = 42;
            return true;
        },
        &rc);
    check(rc == 0, "the session ends cleanly after the aborted prefill");
    check(find_line(out, "ERR ") == nullptr, "no ERR: the aborted prefill is the stop answer, not a failure");
    check_done(out, "0", "120", "stopped", "the aborted prefill says DONE 0 <prompt_tokens> ... stopped");
    check(count_lines(out, "T ") == 2, "no token came out of the aborted prefill; the next GEN made its two");
    check(fired.count == 2 && fired.first_made == 0 && fired.made == 2,
          "the aborted prefill fired the hook (made 0), then the next GEN's fire");
    // The next request in the same feed ran to its DONE (finish length): the session is alive.
    {
        size_t dones = 0;
        std::string last;
        for (const std::string& l : out)
            if (l.rfind("DONE ", 0) == 0) {
                last = l;
                ++dones;
            }
        check(dones == 2 && last.find(" length") != std::string::npos,
              "the session stays alive: the request after the aborted one ran to its DONE");
    }

    // The shipped engine's shape, end to end: a long prompt read in chunks that poll the session's stop
    // flag (what the engine's prefill loop does between its 64-token chunks), with a reader thread's STOP
    // landing on it mid-read.  The request ends DONE-stopped promptly, and the next GEN still runs.
    C3SessionOptions o2 = test_opts();
    std::istringstream in2("GEN 4 1,2,3,4,5,6,7,8\nQUIT\n");
    std::ostringstream out2;
    C3ServeSession* sess = nullptr;
    C3StepFn chunked_step = [&sess](const C3GenRequest& req, const std::vector<int>& generated, int& next,
                                    std::string& err) {
        if (generated.empty()) {          // the prefill: chunk after chunk, polling the stop flag
            for (size_t i = 0; i < req.prompt.size(); ++i) {
                if (sess != nullptr && sess->stop_requested()) {
                    err = kC3StoppedErr;
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            next = 7;
            return true;
        }
        next = 42;
        return true;
    };
    C3ServeSession s2(in2, out2, o2, chunked_step);
    sess = &s2;
    std::thread stopper([&sess]() {       // the reader thread's STOP: while the prompt is being read
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        if (sess != nullptr) sess->request_stop();
    });
    const int rc2 = s2.run();
    stopper.join();
    const auto lines2 = split_lines(out2.str());
    check(rc2 == 0, "the session ends cleanly after the mid-prefill stop");
    check(find_line(lines2, "ERR ") == nullptr, "the mid-prefill stop says no ERR");
    check_done(lines2, "0", "8", "stopped", "the long prompt's read ends DONE-stopped promptly");
}

int main() {
    std::printf("c3_serve_proto_test\n");
    t_banner();
    t_gen_sampling();
    t_temp_alias_and_fresh_defaults();
    t_eos();
    t_length_cap();
    t_prompt_exceeds_ctx();
    t_malformed();
    t_stop();
    t_prefill_only();
    t_unknown_key();
    t_gen_done_hook();
    t_prompt_stop_and_progress();
    t_exit_and_eof();
    std::printf("c3_serve_proto_test: %s (%d failure(s))\n", g_failures ? "FAIL" : "all checks passed", g_failures);
    return g_failures ? 1 : 0;
}
