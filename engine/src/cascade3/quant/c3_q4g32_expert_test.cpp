// engine/src/cascade3/quant/c3_q4g32_expert_test.cpp - standalone CPU test for the routed
// expert's view of the .c3q pack (c3_q4g32.hpp): the byte sizing the engine's VRAM pool and
// pinned store run on, and the up/down table lookup the --pack serve does before anything
// allocates.  Needs no GPU, no model, no downloads:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_q4g32_expert_test.cpp -o c3_q4g32_expert_test && ./c3_q4g32_expert_test
// (the sibling CMakeLists.txt builds and registers the same binary as
// c3_q4g32_expert_test).
//
// What it checks:
//   1. the expert byte sizing: c3_q4g32_expert_bytes (up then down, the packed rows) over
//      the real Cascade-3 geometry (2688 x 1856 -> 5,612,544 bytes, ~5.35 MiB an expert
//      against BF16's 19,955,712, ~19.03 MiB; all 2944 experts ~15.4 GiB against ~54.7 GiB)
//      and over a second shape; 0 for widths the group format does not apply to;
//   2. the .c3q container round trip: a pack built in memory with the writer API (the
//      header, the table, 16-byte-aligned data runs) parses back field for field with the
//      reader API, the bounds hold (an entry past the table is rejected, bad magic and a
//      wrong data_bytes are rejected by the parsers);
//   3. the expert pair lookup the loader runs: both matrices of one routed expert come
//      back by name as Q4G32 with the shapes and byte counts the sizing helpers predict,
//      and the flat exact entry (the router gate: rows = the element count, cols = 1)
//      matches its numel;
//   4. the missing-tensor negative: a name not in the table is not found.
#include "c3_q4g32.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

using namespace strata::cascade3;
using namespace strata::cascade3::quant;

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void check_eq(long long got, long long want, const char* what) {
    ++checks;
    if (got != want) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got %lld, want %lld)\n", what, got, want);
    }
}

// ---- 1. the expert byte sizing ----

void test_expert_bytes() {
    // the real Cascade-3 shape: up [1856 x 2688], down [2688 x 1856]
    check_eq((long long)c3_q4g32_expert_up_bytes(2688, 1856), 2806272ll,
             "the up matrix is 2,806,272 bytes (1856 rows x row_bytes(2688) = 1856 x 1512)");
    check_eq((long long)c3_q4g32_expert_bytes(2688, 1856), 5612544ll,
             "one routed expert is 5,612,544 bytes (up + down, the packed rows)");
    check_eq((long long)(2688 * c3_q4g32_row_bytes(1856)), 2806272ll,
             "the down half is the same byte count (2688 x 1044)");
    check_eq((long long)c3_q4g32_expert_bytes(1856, 2688), 5612544ll,
             "the transposed pair sizes the same (the halves swap)");
    // ~5.35 MiB an expert, ~15.4 GiB for all 2944; BF16's 19,955,712 bytes an expert,
    // ~54.7 GiB for the set, 3.56x over (16 bits against 4.5 bpw: 32 against 9, exactly)
    check_eq((long long)c3_q4g32_expert_bytes(2688, 1856) * 32,
             19955712ll * 9,
             "Q4G32 is 9/32 of the BF16 slot's bytes (4.5 bpw against 16)");
    {
        const double expert_mib = (double)c3_q4g32_expert_bytes(2688, 1856) / (1024.0 * 1024.0);
        check(expert_mib > 5.30 && expert_mib < 5.40, "one expert is about 5.35 MiB");
        const long long set_bytes = (long long)c3_q4g32_expert_bytes(2688, 1856) * 2944ll;
        check_eq(set_bytes, 16523329536ll, "all 2944 experts are 16,523,329,536 bytes");
        const double set_gib = (double)set_bytes / (1024.0 * 1024.0 * 1024.0);
        check(set_gib > 15.3 && set_gib < 15.5, "the set is about 15.4 GiB");
        const long long set_bf16 = 2944ll * 19955712ll;
        check_eq(set_bf16, 58749616128ll, "the BF16 set is 58,749,616,128 bytes");
        const double set_bf16_gib = (double)set_bf16 / (1024.0 * 1024.0 * 1024.0);
        check(set_bf16_gib > 54.6 && set_bf16_gib < 54.8, "the BF16 set is about 54.7 GiB");
        const double ratio = (double)set_bf16 / (double)set_bytes;
        check(ratio > 3.55 && ratio < 3.57, "BF16 holds about 3.56x the Q4G32 bytes");
    }
    // a second shape (the same transpose relation): up [96 x 64], down [64 x 96]
    check_eq((long long)c3_q4g32_expert_up_bytes(64, 96), 3456ll,
             "the up matrix is 96 rows x row_bytes(64) = 96 x 36");
    check_eq((long long)c3_q4g32_expert_bytes(64, 96), 6912ll,
             "one expert of the small shape is 6912 bytes (3456 + 64 x 54)");
    // a width the group format does not apply to sizes to 0
    check_eq((long long)c3_q4g32_expert_bytes(33, 1856), 0, "a 33-column width sizes to 0");
    check_eq((long long)c3_q4g32_expert_bytes(2688, 33), 0, "a 33-row width sizes to 0");
    check_eq((long long)c3_q4g32_expert_bytes(0, 1856), 0, "0 sizes to 0");
    check_eq((long long)c3_q4g32_expert_bytes(-2688, 1856), 0, "a negative width sizes to 0");
}

// ---- 2. the .c3q container round trip (in memory) ----

// One matrix's packed bytes for the test shapes: c3_q4g32_row_bytes(cols) per row of Q4G32,
// quantized from a fixed pattern (the layout test reads the bytes, not the weights).
std::vector<uint8_t> packed_rows(int rows, int cols, uint8_t seed) {
    const size_t row_b = c3_q4g32_row_bytes(cols);
    std::vector<float> w(static_cast<size_t>(cols));
    std::vector<uint8_t> packed(static_cast<size_t>(rows) * row_b, 0);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c)
            w[static_cast<size_t>(c)] = 0.5f * (float)(((seed + r + c) % 7) + 1);
        c3_q4g32_pack_row(w.data(), cols, packed.data() + static_cast<size_t>(r) * row_b);
    }
    return packed;
}

// Builds a pack the way c3_quantize writes one: the header, the whole table, then every
// tensor's bytes back to back on 16-byte boundaries.  Returns the bytes and sets the
// expected end of the last data run.
std::vector<uint8_t> build_pack(size_t& last_data_end) {
    struct Tensor {
        const char* name;
        uint32_t rows, cols;
        uint8_t dtype;
        std::vector<uint8_t> data;
    };
    std::vector<Tensor> tensors = {
        {"backbone.layers.2.mixer.gate.weight", 8192, 1, kC3Q4DtypeFP32,
         std::vector<uint8_t>(8192 * 4, 0)},  // the exact entry: flat, rows = numel, cols = 1
        {"backbone.layers.2.mixer.experts.7.up_proj.weight", 96, 64, kC3Q4DtypeQ4G32,
         packed_rows(96, 64, 1)},
        {"backbone.layers.2.mixer.experts.7.down_proj.weight", 64, 96, kC3Q4DtypeQ4G32,
         packed_rows(64, 96, 2)},
        {"backbone.embeddings.weight", 64, 64, kC3Q4DtypeBF16,
         std::vector<uint8_t>(64 * 64 * 2, 0)},
    };

    // the layout: header, table, then 16-byte-aligned data runs (c3_quantize's own order)
    uint64_t off = kC3Q4HeaderBytes + tensors.size() * kC3Q4EntryBytes;
    std::vector<C3Q4PackEntry> entries(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        entries[i].name = tensors[i].name;
        entries[i].rows = tensors[i].rows;
        entries[i].cols = tensors[i].cols;
        entries[i].dtype = tensors[i].dtype;
        entries[i].data_offset = (off + 15ull) & ~15ull;
        entries[i].data_bytes = tensors[i].data.size();
        off = entries[i].data_offset + entries[i].data_bytes;
    }
    last_data_end = static_cast<size_t>(off);

    std::vector<uint8_t> pack;
    pack.reserve(last_data_end);
    c3_q4g32_pack_header_append(pack, static_cast<uint32_t>(tensors.size()));
    for (size_t i = 0; i < tensors.size(); ++i) {
        std::string err;
        if (!c3_q4g32_pack_entry_append(pack, entries[i], err)) {
            std::fprintf(stderr, "FAIL: the test's own entry '%s' did not append: %s\n",
                         tensors[i].name, err.c_str());
            ++failures;
        }
    }
    uint64_t pos = pack.size();
    for (size_t i = 0; i < tensors.size(); ++i) {
        while (pos < entries[i].data_offset) {
            pack.push_back(0);
            ++pos;
        }
        pack.insert(pack.end(), tensors[i].data.begin(), tensors[i].data.end());
        pos = entries[i].data_offset + entries[i].data_bytes;
    }
    return pack;
}

void test_container_round_trip() {
    size_t last_data_end = 0;
    const std::vector<uint8_t> pack = build_pack(last_data_end);
    check_eq((long long)pack.size(), (long long)last_data_end,
             "the pack is the header + table + the data runs, no gaps after the last entry");

    C3Q4PackHeader h;
    std::string err;
    check(c3_q4g32_pack_header_parse(pack.data(), pack.size(), h, err),
          "the header parses back (magic, version, group size)");
    check_eq((long long)h.n_tensors, 4, "the header counts 4 tensors");

    const char* want_names[4] = {"backbone.layers.2.mixer.gate.weight",
                                 "backbone.layers.2.mixer.experts.7.up_proj.weight",
                                 "backbone.layers.2.mixer.experts.7.down_proj.weight",
                                 "backbone.embeddings.weight"};
    const uint32_t want_rows[4] = {8192, 96, 64, 64};
    const uint32_t want_cols[4] = {1, 64, 96, 64};
    const uint8_t want_dtypes[4] = {kC3Q4DtypeFP32, kC3Q4DtypeQ4G32, kC3Q4DtypeQ4G32,
                                    kC3Q4DtypeBF16};
    for (size_t i = 0; i < 4; ++i) {
        C3Q4PackEntry e;
        if (!c3_q4g32_pack_entry_parse(pack.data(), pack.size(), i, e, err)) {
            ++failures;
            std::fprintf(stderr, "FAIL: entry %zu did not parse back: %s\n", i, err.c_str());
            continue;
        }
        ++checks;
        if (e.name != want_names[i] || e.rows != want_rows[i] || e.cols != want_cols[i] ||
            e.dtype != want_dtypes[i]) {
            ++failures;
            std::fprintf(stderr, "FAIL: entry %zu fields do not match what was written\n", i);
        }
    }
    // the table holds exactly n entries: an index past it, bounded by the table (the way
    // the pack reader passes the header+table buffer), is rejected - past the table the
    // whole file's bytes read as "entries", so the caller bounds the index by the count
    C3Q4PackEntry over;
    check(!c3_q4g32_pack_entry_parse(pack.data(), kC3Q4HeaderBytes + 4 * kC3Q4EntryBytes, 4, over,
                                     err),
          "an entry past the table is rejected");

    // bad magic is rejected
    std::vector<uint8_t> bad_magic(pack);
    bad_magic[0] = 'X';
    check(!c3_q4g32_pack_header_parse(bad_magic.data(), bad_magic.size(), h, err),
          "a pack without the C3Q4 magic is rejected");

    // a data_bytes that does not match the dtype's footprint is rejected: entry 1's own
    // bytes, hand-crafted to claim 1 data byte
    {
        std::vector<uint8_t> bad_entry(pack);
        uint8_t* p = bad_entry.data() + kC3Q4HeaderBytes + kC3Q4EntryBytes;  // entry 1
        for (int b = 0; b < 8; ++b) p[144 + b] = 0;
        p[144] = 1;
        C3Q4PackEntry e;
        check(!c3_q4g32_pack_entry_parse(bad_entry.data(), bad_entry.size(), 1, e, err),
              "an entry whose data_bytes contradicts its dtype footprint is rejected");
    }
}

// ---- 3 + 4. the loader's lookup: the expert pair, the flat gate, the missing name ----

// The loader's gate over the table: index < the header's count, then the strict parse, then
// the name, then the caller's own data-range check (PackSource's bounds step).
std::optional<C3Q4PackEntry> find_entry(const std::vector<uint8_t>& pack, uint32_t n,
                                        const char* name) {
    for (uint32_t i = 0; i < n; ++i) {
        C3Q4PackEntry e;
        std::string err;
        if (!c3_q4g32_pack_entry_parse(pack.data(), pack.size(), i, e, err)) continue;
        if (e.name != name) continue;
        if (e.data_offset > pack.size() || e.data_bytes > pack.size() - e.data_offset)
            return std::nullopt;
        return e;
    }
    return std::nullopt;
}

void test_expert_lookup() {
    size_t last_data_end = 0;
    const std::vector<uint8_t> pack = build_pack(last_data_end);
    C3Q4PackHeader h;
    std::string err;
    if (!c3_q4g32_pack_header_parse(pack.data(), pack.size(), h, err)) {
        ++failures;
        std::fprintf(stderr, "FAIL: the lookup test's pack header did not parse: %s\n",
                     err.c_str());
        return;
    }

    // the routed expert's pair: both matrices by name, Q4G32, the sizing helpers' numbers
    const char* up_name = "backbone.layers.2.mixer.experts.7.up_proj.weight";
    const char* down_name = "backbone.layers.2.mixer.experts.7.down_proj.weight";
    const std::optional<C3Q4PackEntry> up = find_entry(pack, h.n_tensors, up_name);
    const std::optional<C3Q4PackEntry> down = find_entry(pack, h.n_tensors, down_name);
    check(up.has_value(), "the up matrix is found by name");
    check(down.has_value(), "the down matrix is found by name");
    if (up && down) {
        ++checks;
        if (up->dtype != kC3Q4DtypeQ4G32 || down->dtype != kC3Q4DtypeQ4G32) {
            ++failures;
            std::fprintf(stderr, "FAIL: the expert matrices are not Q4G32 in the pack\n");
        }
        check_eq((long long)up->rows, 96, "the up matrix is [96 x ...]");
        check_eq((long long)up->cols, 64, "... x 64]");
        check_eq((long long)down->rows, 64, "the down matrix is [64 x ...]");
        check_eq((long long)down->cols, 96, "... x 96]");
        check_eq((long long)up->data_bytes, (long long)c3_q4g32_expert_up_bytes(64, 96),
                 "the up matrix's byte count matches the sizing helper");
        check_eq((long long)down->data_bytes, (long long)(64 * c3_q4g32_row_bytes(96)),
                 "the down matrix's byte count matches row_bytes");
        check_eq((long long)up->data_bytes + (long long)down->data_bytes,
                 (long long)c3_q4g32_expert_bytes(64, 96),
                 "up + down is one expert's packed bytes (the pinned store's slot stride)");
    }

    // the flat exact entry (the router gate): rows = the element count, cols = 1
    const std::optional<C3Q4PackEntry> gate =
        find_entry(pack, h.n_tensors, "backbone.layers.2.mixer.gate.weight");
    check(gate.has_value(), "the flat gate entry is found by name");
    if (gate) {
        check_eq((long long)gate->rows, 128ll * 64ll, "the gate is flat: rows = 128 x 64 elements");
        check_eq((long long)gate->cols, 1, "the gate's cols are 1 (the exact entry's shape)");
        check_eq((long long)gate->dtype, (long long)kC3Q4DtypeFP32,
                 "the gate stays FP32 in the pack");
        check_eq((long long)gate->data_bytes, (long long)(128 * 64 * 4),
                 "the gate's bytes are numel x 4");
    }

    // a name not in the table is not found (the loader's error path, not a silent skip)
    const std::optional<C3Q4PackEntry> missing =
        find_entry(pack, h.n_tensors, "backbone.layers.2.mixer.experts.8.up_proj.weight");
    check(!missing.has_value(), "expert 8's up matrix is not in this pack");
}

}  // namespace

int main() {
    test_expert_bytes();
    test_container_round_trip();
    test_expert_lookup();
    std::printf("c3_q4g32_expert_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
