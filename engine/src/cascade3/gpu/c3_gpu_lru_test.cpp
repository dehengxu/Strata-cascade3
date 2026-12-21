// engine/src/cascade3/gpu/c3_gpu_lru_test.cpp - standalone CPU test for the LRU expert
// cache's bookkeeping (C3GpuExpertLru in c3_gpu_engine.hpp).  Needs no GPU, no toolkit,
// no downloads - the CUDA parts of the header sit behind __CUDACC__ and a plain C++
// compiler never sees them:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_gpu_lru_test.cpp -o c3_gpu_lru_test && ./c3_gpu_lru_test
// (the sibling CMakeLists.txt builds and registers the same binary as c3_gpu_lru_test).
//
// What it checks:
//   1. fresh-cache facts: nothing resident, misses change nothing, the empty slots fill
//      lowest index first;
//   2. hits: the same slot comes back, recency moves, nothing is installed twice;
//   3. LRU eviction (not FIFO): the least recently USED slot goes, so a lookup bump
//      protects an old resident and a FIFO would have taken a different victim;
//   4. pinning: a pinned slot is never evicted (and never chosen while empty), every
//      slot pinned means a miss fails with {-1, false}, unpinning frees it again, and a
//      hit still works while everything is pinned;
//   5. the realistic MoE shape: six experts of one block at a time over a six-slot pool,
//      two disjoint blocks' worth cycling through it;
//   6. the guards and the helpers: out-of-range gids, capacity 0 and 1, clear(), the
//      gid mapping round trip, the expert byte counts and the real config's block order.
#include "c3_gpu_engine.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strata::cascade3;
using namespace strata::cascade3::gpu;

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

// Installs one expert as a miss and asserts the slot the cache chose.
int install_as_miss(C3GpuExpertLru& lru, int gid, int want_slot, const char* what) {
    const C3GpuExpertLru::Acquired a = lru.acquire(gid);
    ++checks;
    if (a.slot != want_slot || a.hit) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got slot %d hit %d, want slot %d hit 0)\n", what, a.slot,
                     (int)a.hit, want_slot);
    }
    return a.slot;
}

// ---- 1. fresh-cache facts ----

void test_fresh_cache() {
    C3GpuExpertLru lru(3, 10);
    check_eq(lru.capacity(), 3, "capacity kept");
    check_eq(lru.total_experts(), 10, "expert count kept");
    check_eq(lru.resident_count(), 0, "a fresh cache holds nothing");
    check_eq(lru.lookup(7), -1, "a miss lookup returns -1");
    check_eq(lru.resident_count(), 0, "a missed lookup changes nothing");
    check(lru.lru_order().empty(), "the LRU order of a fresh cache is empty");

    // the empty slots fill lowest index first, as misses
    install_as_miss(lru, 7, 0, "the first miss takes slot 0");
    install_as_miss(lru, 3, 1, "the second miss takes slot 1");
    install_as_miss(lru, 9, 2, "the third miss takes slot 2");
    check_eq(lru.resident_count(), 3, "three installs, three residents");
    check(lru.slot_of(7) == 0 && lru.slot_of(3) == 1 && lru.slot_of(9) == 2, "the gid -> slot map");
    const std::vector<int> order = lru.lru_order();
    check(order == std::vector<int>({7, 3, 9}), "the install order is the LRU order (oldest first)");
}

// ---- 2. hits ----

void test_hits() {
    C3GpuExpertLru lru(3, 10);
    install_as_miss(lru, 4, 0, "install 4");
    install_as_miss(lru, 5, 1, "install 5");
    const C3GpuExpertLru::Acquired hit = lru.acquire(4);
    check(hit.slot == 0 && hit.hit, "an acquire of a resident gid is a hit into the same slot");
    check_eq(lru.resident_count(), 2, "a hit installs nothing");
    check_eq(lru.lookup(5), 1, "a lookup hit returns the slot");
    check_eq(lru.resident_count(), 2, "a lookup hit installs nothing");
    check_eq(lru.lookup(6), -1, "a lookup miss stays a miss");
    check(lru.lru_order() == std::vector<int>({4, 5}), "the hits left 5 most recent, 4 just behind");
}

// ---- 3. LRU eviction (and why it is not FIFO) ----

void test_lru_eviction() {
    C3GpuExpertLru lru(3, 10);
    install_as_miss(lru, 0, 0, "install 0");
    install_as_miss(lru, 1, 1, "install 1");
    install_as_miss(lru, 2, 2, "install 2");

    // nothing touched: the first install is the least recently used
    const C3GpuExpertLru::Acquired a = lru.acquire(3);
    check(a.slot == 0 && !a.hit, "the first eviction takes slot 0, the LRU one");
    check_eq(lru.resident_count(), 3, "an eviction is a replacement, not a growth");
    check(!lru.resident(0) && lru.resident(3), "0 left, 3 arrived");
    check_eq(lru.slot_of(3), 0, "3 sits in the slot 0 vacated");

    // a lookup bump protects: 1 is now the LRU one, 3 was just installed (most recent)
    check_eq(lru.lookup(1), 1, "touch 1");
    const C3GpuExpertLru::Acquired b = lru.acquire(4);
    check(b.slot == 2 && !b.hit, "after the bump the eviction takes 2's slot, not 1's");
    check(lru.resident(1) && !lru.resident(2), "1 survived, 2 left");

    // the classic LRU/FIFO split: two installs later, the untouched middle resident is
    // gone and the bumped old one is still there
    const C3GpuExpertLru::Acquired c = lru.acquire(5);
    check(c.slot == 0 && !c.hit, "the next eviction takes 3's slot");
    const C3GpuExpertLru::Acquired d = lru.acquire(6);
    check(d.slot == 1 && !d.hit, "then 1's slot (it aged back to LRU)");
    check(!lru.resident(1) && lru.resident(4), "1 evicted on the third miss, 4 survives");
    check(lru.lru_order() == std::vector<int>({4, 5, 6}), "the order: 4, 5, 6");
}

// ---- 4. pinning ----

void test_pinning() {
    C3GpuExpertLru lru(3, 10);
    install_as_miss(lru, 0, 0, "install 0");
    install_as_miss(lru, 1, 1, "install 1");
    install_as_miss(lru, 2, 2, "install 2");

    lru.pin(0);
    check(lru.slot_pinned(0), "pin(0) pins 0's slot");
    const C3GpuExpertLru::Acquired a = lru.acquire(3);
    check(a.slot == 1 && !a.hit, "a pinned slot is never evicted: 1's slot goes");
    check(lru.resident(0), "the pinned 0 is still resident");
    check_eq(lru.slot_of(3), 1, "3 took slot 1");

    // pin everything: the next miss fails and changes nothing
    lru.pin(2);
    lru.pin(3);
    check(lru.slot_pinned(1) && lru.slot_pinned(2), "1 and 2's slots pinned");
    const C3GpuExpertLru::Acquired stuck = lru.acquire(4);
    check(stuck.slot == -1 && !stuck.hit, "every slot pinned: the miss fails with {-1, false}");
    check_eq(lru.resident_count(), 3, "the failed miss changed nothing");

    // a hit still works while everything is pinned
    const C3GpuExpertLru::Acquired hit = lru.acquire(0);
    check(hit.slot == 0 && hit.hit, "a hit needs no slot: it works while everything is pinned");

    // unpin one slot: the miss evicts it (it is the only unpinned one, not the LRU one)
    lru.unpin(2);
    check(!lru.slot_pinned(2), "unpin(2) unpins 2's slot");
    const C3GpuExpertLru::Acquired b = lru.acquire(4);
    check(b.slot == 2 && !b.hit, "the unpinned 2's slot goes even though 1's is older");
    check(!lru.resident(2) && lru.resident(4), "2 left, 4 arrived");

    // pin by gid of something not resident: a no-op, and that gid can still be installed
    lru.pin(8);
    check_eq(lru.slot_of(8), -1, "8 is not resident");
    const C3GpuExpertLru::Acquired c = lru.acquire(8);
    check(c.slot == 2 && !c.hit,
          "the pin of a non-resident gid changed nothing: 8 takes the only unpinned slot");
    check_eq(lru.slot_of(8), 2, "8 sits in slot 2");

    // pin_slot on an empty slot reserves it: installs skip it
    C3GpuExpertLru reserved(2, 10);
    reserved.pin_slot(0);
    check(reserved.slot_pinned(0), "pin_slot(0) pins the empty slot");
    install_as_miss(reserved, 5, 1, "the pinned empty slot is skipped by installs");
    reserved.unpin_slot(0);
    install_as_miss(reserved, 6, 0, "after unpin_slot(0) the slot is installable again");
}

// ---- 5. the MoE shape: six experts per block over a six-slot pool ----

void test_moe_shape() {
    // the first block's top-6 (one gid per (block, expert) pair) fills the pool
    C3GpuExpertLru lru(6, 23 * 128);
    int first[6];
    for (int k = 0; k < 6; ++k) {
        first[k] = c3_gpu_expert_gid(0, 10 + k, 128);
        install_as_miss(lru, first[k], k, "the first block's expert takes the next empty slot");
    }
    check_eq(lru.resident_count(), 6, "the pool is full");

    // a repeat of the same top-6 is pure hits - the steady state while the block repeats
    for (int k = 0; k < 6; ++k) {
        const C3GpuExpertLru::Acquired a = lru.acquire(first[k]);
        check(a.slot == k && a.hit, "the same block's expert is a hit into its slot");
    }

    // the next block's six disjoint experts cycle the pool one eviction at a time, the
    // oldest resident first; nothing is pinned, so every miss finds a slot
    for (int k = 0; k < 6; ++k) {
        const C3GpuExpertLru::Acquired a = lru.acquire(c3_gpu_expert_gid(1, 20 + k, 128));
        check(a.slot == k && !a.hit, "the second block's expert takes the first block's oldest slot");
    }
    check_eq(lru.resident_count(), 6, "the pool never grows past its six slots");
    for (int k = 0; k < 6; ++k) check(!lru.resident(first[k]), "the first block's expert left");

    // back to the first block: everything it wants was evicted - misses again, into the
    // same slots, one eviction at a time
    for (int k = 0; k < 6; ++k) {
        const C3GpuExpertLru::Acquired a = lru.acquire(first[k]);
        check(a.slot == k && !a.hit, "the first block's experts come back as misses");
    }
}

// ---- 6. guards, edges and the helpers ----

void test_guards_and_helpers() {
    // out-of-range gids change nothing
    C3GpuExpertLru lru(2, 4);
    check_eq(lru.lookup(-1), -1, "a negative gid is a miss");
    check_eq(lru.lookup(4), -1, "a gid at the count is a miss");
    const C3GpuExpertLru::Acquired bad = lru.acquire(4);
    check(bad.slot == -1 && !bad.hit, "an out-of-range acquire fails");
    check_eq(lru.resident_count(), 0, "the out-of-range acquire changed nothing");
    install_as_miss(lru, 3, 0, "the last valid gid installs fine");

    // capacity 1: one resident at a time
    C3GpuExpertLru one(1, 8);
    install_as_miss(one, 2, 0, "capacity 1: the first install");
    const C3GpuExpertLru::Acquired a = one.acquire(5);
    check(a.slot == 0 && !a.hit, "capacity 1: the next miss replaces it");
    check(one.resident(5) && !one.resident(2), "only 5 is resident");

    // capacity 0: nothing ever installs
    C3GpuExpertLru zero(0, 8);
    check_eq(zero.capacity(), 0, "capacity 0 stays 0");
    const C3GpuExpertLru::Acquired z = zero.acquire(1);
    check(z.slot == -1 && !z.hit, "capacity 0: a miss fails");
    check_eq(zero.resident_count(), 0, "capacity 0 holds nothing");

    // clear() resets residency and pinning
    C3GpuExpertLru lru2(2, 8);
    install_as_miss(lru2, 1, 0, "install 1");
    install_as_miss(lru2, 2, 1, "install 2");
    lru2.pin(1);
    lru2.clear();
    check_eq(lru2.resident_count(), 0, "clear() empties the cache");
    check(!lru2.slot_pinned(0), "clear() unpins");
    install_as_miss(lru2, 1, 0, "after clear() the slots start over");

    // the gid mapping round trip, at the real shape
    int moe_idx = -1, expert_id = -1;
    c3_gpu_expert_split(0, 128, moe_idx, expert_id);
    check(moe_idx == 0 && expert_id == 0, "gid 0 splits to block 0, expert 0");
    c3_gpu_expert_split(127, 128, moe_idx, expert_id);
    check(moe_idx == 0 && expert_id == 127, "gid 127 is still block 0");
    c3_gpu_expert_split(128, 128, moe_idx, expert_id);
    check(moe_idx == 1 && expert_id == 0, "gid 128 starts block 1");
    c3_gpu_expert_split(23 * 128 - 1, 128, moe_idx, expert_id);
    check(moe_idx == 22 && expert_id == 127, "the last gid is block 22, expert 127");
    bool round_trip = true;
    for (int m = 0; m < 23; ++m)
        for (int e = 0; e < 128; ++e) {
            int mm = -1, ee = -1;
            c3_gpu_expert_split(c3_gpu_expert_gid(m, e, 128), 128, mm, ee);
            round_trip = round_trip && mm == m && ee == e;
        }
    check(round_trip, "every (block, expert) pair round trips through its gid");

    // the expert byte counts (BF16 up + down)
    check_eq((long long)c3_gpu_routed_expert_bytes(2688, 1856), 19955712ll,
             "one routed expert is 19,955,712 bytes (up + down: 2 x 1856 x 2688 x 2 B)");
    check_eq((long long)c3_gpu_pinned_expert_store_bytes(23 * 128, 2688, 1856), 2944ll * 19955712ll,
             "the full pinned store is 2944 experts of that size");

    // the Q4G32 counts (the .c3q pack's storage: the packed up rows, then the packed down
    // rows) and the dtype-parameterized helpers over them
    check_eq((long long)c3_gpu_routed_expert_bytes_q4g32(2688, 1856), 5612544ll,
             "one Q4G32 routed expert is 5,612,544 bytes (1856 x 1512 + 2688 x 1044)");
    check_eq((long long)c3_gpu_routed_expert_bytes_q4g32(2688, 1856) * 32,
             (long long)c3_gpu_routed_expert_bytes(2688, 1856) * 9,
             "Q4G32 is 9/32 of the BF16 slot (4.5 bpw against 16)");
    check_eq((long long)c3_gpu_routed_expert_bytes_of(C3GpuExpertDtype::Q4G32, 2688, 1856), 5612544ll,
             "the dtype-parameterized helper returns the Q4G32 size");
    check_eq((long long)c3_gpu_routed_expert_bytes_of(C3GpuExpertDtype::BF16, 2688, 1856), 19955712ll,
             "the dtype-parameterized helper returns the BF16 size");
    check_eq((long long)c3_gpu_routed_expert_bytes_q4g32(33, 1856), 0,
             "a width the group format does not apply to sizes to 0");
    check_eq((long long)c3_gpu_pinned_expert_store_bytes(23 * 128, 2688, 1856, C3GpuExpertDtype::Q4G32),
             2944ll * 5612544ll,
             "the full pinned store is 2944 Q4G32 experts (about 15.4 GiB)");

    // the real config's block order
    const C3GpuConfig cfg = C3GpuConfig::cascade3_default();
    check(cfg.expert_dtype == C3GpuExpertDtype::BF16,
          "the default config's routed experts are BF16 (the checkpoint path)");
    check_eq(cfg.n_slots, 1, "the default config: one slot");
    check_eq(cfg.kv_capacity, 1048576, "the default config: the model's trained context ceiling");
    check_eq((long long)cfg.block_kinds.size(), 52, "the default config: 52 blocks");
    int nm = 0, na = 0, ne = 0;
    for (const BlockKind k : cfg.block_kinds) {
        if (k == BlockKind::MAMBA2) ++nm;
        else if (k == BlockKind::ATTENTION) ++na;
        else ++ne;
    }
    check_eq(nm, 23, "the default config: 23 Mamba-2 blocks");
    check_eq(na, 6, "the default config: 6 attention blocks");
    check_eq(ne, 23, "the default config: 23 MoE blocks");
    check(cfg.block_kinds[0] == BlockKind::MAMBA2 && cfg.block_kinds[1] == BlockKind::MOE &&
              cfg.block_kinds[2] == BlockKind::MAMBA2 && cfg.block_kinds[3] == BlockKind::MOE &&
              cfg.block_kinds[4] == BlockKind::MAMBA2 && cfg.block_kinds[5] == BlockKind::ATTENTION,
          "the default config's first letters: M, E, M, E, M, *");
}

}  // namespace

int main() {
    std::printf("c3_gpu_lru_test\n");
    test_fresh_cache();
    test_hits();
    test_lru_eviction();
    test_pinning();
    test_moe_shape();
    test_guards_and_helpers();
    std::printf("c3_gpu_lru_test: %d checks, %d failure(s) - %s\n", checks, failures,
                failures ? "FAIL" : "all checks passed");
    return failures ? 1 : 0;
}
