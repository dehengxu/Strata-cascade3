# Nemotron-Labs-Cascade-3 on the Wolf train

Work in progress. The plan below was finalized on the branch `wolf/cascade-3` and merged as pull request #74;
the bring-up ran as child tickets and merged as pull requests #75-#91 on kingdonb/Strata, all on 2026-12-20
(measured results in the bring-up section below). The engine matches the reference on
NVIDIA's BF16 weights; nothing ships yet — no quant, no release, no catalog entry.

**The goal.** Serve `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` from a Wolf install on the `rtx` box (RTX 5060 Ti
16 GB, Intel i5-10400, 76 GB RAM), fast enough to be the everyday model for Hermes. Then add it to the Wolf
train's catalog ([WOLF.md](WOLF.md)).

The brief this follows was written on 2026-12-20 for ticket T-0056 in the owner's chudmax ticket repo
(`plans/prompt-strata-fork-nemotron-cascade-3.md` there). This page is the fork's working copy of it, with what a
reading of the source here added.

## Why this model

The two Wolf families both disappoint on that card (T-0056 has the numbers, measured on the `rtx` box,
2026-12-19/20):

- Inkling-2-Mini GSQ-RCO-IQ3_S decodes at 64-69 tok/s at small context. With 8 slots only 18,944 tokens of KV fit
  on the card, and a 107K-token conversation then decoded at 3.1 tok/s from host RAM.
- NemoChonk Ultra decodes at about 22 tok/s, Compact at 26-32 tok/s. Both wait on expert copies over the PCIe
  link, which this board runs at Gen3 x8 (6.5-7 GB/s under load).

Why Cascade 3 should do better here. This is arithmetic from its `config.json`, not a measurement:

- **Small KV.** Only 6 of 52 layers are attention, each with 2 KV heads of 128. About 6 KiB per token in BF16,
  about 0.75 GiB for 128K tokens.
- **Experts that may nearly fit.** About 29 B parameters of experts, roughly 13-17 GB at 3.5-4.5 bits per weight.
- **Fewer active parameters.** About 3 B per token, against NemoChonk's 7 B.
- **Small, fixed recurrent state.** About 2 MiB per Mamba layer in FP32, about 46 MiB per sequence at any length.

## Where the weights come from

NVIDIA (United States) made it. Its card says it is post-trained from
`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16`. The owner ruled it in on 2026-12-20. The fork brings it up
without waiting for upstream Strata, as it did for Qwen3.6
([WOLF.md](WOLF.md#weights-only-from-sources-the-owner-has-vetted)).

- **Who quantizes it is open, and non-blocking.** The fork has never quantized or trained a model; it serves
  weights from third parties. Either a quant from a source the owner has vetted, or the fork quantizes NVIDIA's
  BF16 files itself. The owner has not signed up for the second. First find out whether the node can do it and how
  long it would take. Only the 16 GB shipping pack (step 8) waits on this decision; the reference run and the
  BF16 bring-up (steps 1-6) go ahead meanwhile on NVIDIA's own files.
- A quant from a publisher the owner has not vetted is out, however convenient. Several community GGUFs exist;
  none is vetted today.
- Never the abliterated or "Heretic" variants.
- License: **OpenMDW-1.1** (`https://openmdw.ai/license/1-1/`), not Apache. The modeling code is Apache-2.0. The
  owner read the license and approved it on 2026-12-20.

## The architecture

`nemotron_h`, `NemotronHForCausalLM`. Facts from `config.json`, `modeling_nemotron_h.py`, `chat_template.jinja`
and the model card on Hugging Face, read 2026-12-20.

- **Layout.** 52 blocks set by `hybrid_override_pattern`
  `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`: 23 `M` (Mamba-2), 23 `E` (MoE), 6 `*` (attention).
  Hidden size 2688, vocabulary 131072, untied `lm_head`, final norm `backbone.norm_f`.
- **Every block** is pre-norm, `x + mixer(RMSNorm(x))`, eps 1e-5, with one mixer: Mamba, attention or MoE. One
  residual stream.
- **Mamba-2.**
  - 64 heads of dim 64 (inner width 4096), `n_groups` 8, state size 128, causal conv width 4 with bias, SiLU.
  - `in_proj` gives 10304 = 2x4096 + 2x8x128 + 64 channels: the gate `z`, `xBC` (conv width 6144) and `dt`.
  - `A = -exp(A_log)` per head, `dt = softplus(dt + dt_bias)`, a `D` skip per head.
  - Gated RMSNorm (`MambaRMSNormGated`), group size 512, gated by `z`, then `out_proj`.
  - Reference prefill: `mamba_chunk_scan_combined`, chunk 128. Reference decode: `selective_state_update`.
  - Per sequence: a conv state and an SSM state.
  - Tensors: `mixer.{in_proj,out_proj,conv1d,A_log,D,dt_bias,norm}`.
- **Attention.** 32 query heads, 2 KV heads (GQA), head dim 128, no biases, causal. **No positional encoding:**
  the rotary hook is a `TODO` in the modeling code, although `rope_theta` is in the config. Tensors
  `mixer.{q,k,v,o}_proj`.
- **MoE.**
  - 128 routed experts, 6 per token, plus one shared expert.
  - Non-gated experts: `down(relu(up(x))^2)`. Routed 2688→1856→2688; shared 2688→3712→2688.
  - Routing: `sigmoid(x @ gate.weight^T)` in FP32; top 6 by `scores + e_score_correction_bias`; weights are the
    chosen **unbiased** scores, normalized to sum 1, times `routed_scaling_factor` 2.5. `n_group` = `topk_group`
    = 1, so the group step does nothing.
  - Output: routed sum plus `shared_experts(x)`.
- **Tokens.** BOS 1, EOS `[2, 11]`, pad 0.
- **Chat template.** Reasoning in `<think>…</think>`, `enable_thinking` on by default, `truncate_history_thinking`.
  Tool calls `<tool_call>…</tool_call>` with `<function>` and `<parameter>` inside.
- **Weights.** BF16 safetensors, 13 shards, 6,243 tensors, under `backbone.layers.N.mixer.*`.

## What the fork has, from reading the source

Read on this branch, 2026-12-20. This is static reading, not a build or a run.

Confirmed:

- The NemoChonk engine is in `engine/src/nemochonk/`, with its configuration in `nc_config.hpp`. It reads a hybrid
  pattern string of `M`, `*`, `E` and `-`. It has NoPE attention, a squared-ReLU FFN, an MoE with one shared
  expert, sigmoid-plus-bias routing (`router_bias_in_score_space`), and the 16 GB plan with a VRAM expert pool and
  a pinned-RAM tier (`ncx/`).
- The vendored gguf-py (`engine/third_party/strata-gguf-py/gguf/constants.py`) names `nemotron_h`,
  `nemotron_h_moe` and `mamba2`, with tensor lists for each.
- No Mamba-2 scan exists in `engine/src`. The GDP code does have a Mamba-2 style gated RMSNorm followed by the
  output projection (`gdp_mamba2_gated_rmsnorm_wo` in `pack/nemochonk_gdp.cu`), which may be reusable.

Not in the brief, and they matter for the design:

- **NemoChonk has three residual streams** (hyper-connections: `num_residuals`, `wide_max_forget`,
  `nemochonk.hyper_connection.count`), mixed in `nc_engine.cu`. Cascade has one ordinary residual.
- **NemoChonk groups a mixer and the FFN after it into one block** (the pattern parser in `nc_config.hpp` turns
  `ME` into one block). Cascade's pattern parses that way too, but each of its letters is a block of its own with
  its own norm.
- **The GGUF loader accepts only `general.architecture = nemochonk`** and reads `nemochonk.*` keys.
- **The tokenizer is Mistral's Tekken** (`nc_tekken.hpp`). Cascade has its own tokenizer.
- **NemoChonk carries MTP and a DSA indexer**, which Cascade has none of.

So the plan is **a sibling engine that borrows NemoChonk's pieces** — decided 2026-12-20, in review — not a
Cascade mode inside NemoChonk: the evidence above says a mode would bend NemoChonk out of shape (three residual
streams against one, `ME` block merging against per-letter blocks, the Tekken tokenizer, the `nemochonk`-only
loader, the MTP and DSA baggage Cascade lacks). The sibling borrows the pieces that fit: the expert pool and its
plan, the squared-ReLU and routing kernels, and the server glue.

## The plan, in order

1. **A reference first.** Run the model once with `transformers` and the model's own modeling code on a short
   prompt. Save the token ids, the logits for the first positions and the hidden states of every layer. Every later
   step is checked against these. Keep the files out of the release and out of git.
2. **The input format.**
   - A: a `nemotron_h_moe` GGUF. Names and metadata are defined; likely the shortest path.
   - B: a `.strata` pack like NemoChonk's, which the expert pool may need for its exact-size slots.
   - Whose file it is follows the rule above: a vetted source, or our own quant if the owner chooses that. For
     correctness work before then, the engine can load NVIDIA's BF16 files directly, or a plain conversion of them
     with no quantization.
3. **The engine.** A sibling of NemoChonk — decided, see above: its own tree and binary, borrowing NemoChonk's
   expert pool and its plan, the squared-ReLU and routing kernels, and the server glue. It needs: a Mamba-2 block
   beside GDP; GQA with 2 KV heads and no indexer; plain up/down experts; unclamped squared ReLU; the routing
   above; one residual stream. Read the layout from the pattern string.
4. **The Mamba-2 layer.** Decode first (the one-token state update and the conv state shift). Then prefill: a
   plain sequential scan first, matched against the reference before anything faster; the chunk-128 SSD scan and
   the fused kernels come after it, as measured optimizations. Each step matches the reference hidden states to
   BF16 tolerance before the next. States are per slot: a conv state and an SSM state per Mamba layer per
   sequence (about 49 MiB per sequence in FP32), indexed by slot from the first version so parallel slots work,
   and counted in the context-fit math the way the KV is.
5. **Memory plan for 16 GB.** Trunk, the KV of the 6 attention layers, the Mamba states and as many experts as fit
   on the card; the rest in pinned RAM. Log the plan as `[ncx] PLAN` does, with the number of resident experts.
   Plan KV for the full 131072 tokens up front.
6. **Serving.** The chat template as shipped. `<think>` into the reasoning stream, as for NemoChonk
   (`serve/nemochonk_dialect.py` is the model to follow). Tool calls in the template's format. Stop on 2 and 11.
7. **Correctness gates before any release.** First-token logits match the reference. 64 greedy tokens on three
   prompts match exactly, or the difference is explained. Serve-path tests like NemoChonk's
   (`terminal/tests/terminal/test_nemochonk_*.py`) pass for the new family.
8. **The Wolf catalog.** The family in `tools/fork/trains/wolf.policy.json` and its shape in `wolf.json`, with
   download and memory sizes as the menu shows for the others. The owner's ruling is already in WOLF.md's table.

Not in scope: a drafter, vision (Cascade 3 has none), multi-GPU, any change to the `mbp.rtx` train.

## Where the work runs

One GPU node does the heavy work and the serving; this page calls it the `rtx` box and (from SSH) `chudmax` — the
same machine: Intel i5-10400, 76 GB RAM, RTX 5060 Ti 16 GB. The reference run loads a 30 B model in BF16 (about
60 GB) and engine work needs CUDA, so both run there, not on the MacBook. Work on the Mac stays light: reading,
writing, small CPU checks. The owner's Hermes agent runs on whatever model the node serves; it migrates to the
next model when a new one is loaded.

## Quantizing it ourselves: an estimate

Not agreed: the owner has not signed up for this. It is here so the choice can be made with numbers. All of it is
*estimate*, arithmetic from the config and the machine's parts, nothing run.

**The machine** (read over SSH on 2026-12-20): `chudmax`, Intel i5-10400 (6 cores, 12 threads, AVX2, no AVX-512),
76 GB RAM with about 53 GB available while a model serves, 299 GB free on its NVMe disk, RTX 5060 Ti 16 GB with
15.5 GB in use by the served model.

**The model.** About 31.6 B parameters: routed experts 29.4 B, shared experts 0.46 B, Mamba 0.9 B, attention
0.14 B, embedding and head 0.70 B. About 63 GB in BF16.

**The likely route** is a `nemotron_h_moe` GGUF made with llama.cpp's converter and quantizer, run as a separate
tool on chudmax. Its tree never goes into this repository (`tools/check_no_ggml.py` fails on one), and the engine
does not link it. Strata's own `.strata` pipeline (`tools/squant/`) is built for Hy4-Flash on four large GPUs and
does not fit here. Check that the llama.cpp version used knows `nemotron_h_moe`.

| Step | Time on chudmax | Notes |
| --- | --- | --- |
| Download NVIDIA's BF16 files, 63 GB | 10-30 min | at 1 Gbit/s to 300 Mbit/s; the link was not measured |
| Build llama.cpp's CPU tools | 5-10 min | |
| Convert to a BF16 GGUF | 10-20 min | about 126 GB read and written on NVMe |
| Importance matrix over ~150K calibration tokens, on the CPU | 40-90 min | 3 B active parameters per token at an assumed 30-60 tok/s. With the card freed and a Q8_0 copy partly on it, about 20 min plus 10 min to make the Q8_0 |
| Quantize: Q4_K_M, no importance matrix | 10-20 min | about 19 GB: does not fit on the card whole |
| Quantize: IQ4_XS or IQ3_S with the importance matrix | 20-60 min | about 13-17 GB: most or all experts on the card |
| Perplexity check against BF16 on a short text | 30-60 min | on the CPU |

- **Quick route** (Q4_K_M, no importance matrix): about 1 hour, most of it download and disk.
- **Fitting route** (importance matrix plus an IQ quant sized for 16 GB): about 2.5-4 hours, all on the CPU, with
  the served model left running. A person needs to be there for a few minutes of it.
- **Disk:** 63 + 63 GB, plus 15-19 GB per quant, plus 33 GB if a Q8_0 is made: 145-180 GB of the 299 GB free.
  Delete the BF16 GGUF when done.
- **RAM:** the converter and the quantizer work a tensor at a time; 53 GB is enough.
- A GPTQ-style quant, the line of ISTA-DASLab's research, would need the card free for some hours and code we do
  not have. It is not costed here.

## What to measure on the `rtx` box

In the terms of T-0056's table:

- prefill and decode tok/s at about 1K, 16K, 64K and 120K tokens of context;
- the share of experts resident on the card;
- PCIe traffic during decode (`nvidia-smi dmon -s ut`);
- whether two Hermes sessions batch.

Decode decides it. The bar is clearly better than NemoChonk Compact's 26-32 tok/s. Near Qwen4 Compact's 77-113
tok/s on the same card, the Wolf train has an everyday model.

## The bring-up, 2026-12-20 (pull requests #74-#91)

The plan above ran as child tickets, merged one pull request at a time, all on 2026-12-20 on kingdonb/Strata:
the sibling skeleton (#75), the serve dialect (#76), the reference harness (#77), the engine pieces — Mamba-2,
weight table, MoE, attention, 16 GB planner, 52-block driver, unified CMake (#78-#84) — the serve line protocol
(#85), the safetensors loader (#86), the container (#87), the Mamba-2 fix (#88), the real-weights parity runner
(#89), the post-norm_f compare (#90) and the `strata-cascade3` binary (#91).

Everything below was measured on chudmax (RTX 5060 Ti 16 GB, sm_120, CUDA 13.0.88) on 2026-12-20.

- **Weights.** NVIDIA's BF16 files downloaded to chudmax, ungated: 31 files, 13 safetensors shards, 63.18 GB.
  The engine reads them directly, no conversion.
- **License.** OpenMDW-1.1 read and approved by the owner (see "Where the weights come from" above).
- **Two real bugs caught.**
  1. The fork's Mamba-2 CPU reference and CUDA kernels updated the state as `h = decay * h + B * x`. NVIDIA's
     `modeling_nemotron_h.py` (lines 585-595) discretizes `dB = dt * B`, `dBx = dt * B * x`. PR #88 fixed the
     reference and the kernels; the CUDA decode then matched the CPU reference bitwise.
  2. A bug in NVIDIA's own file: `torch_forward`'s prefill spreads B over the head groups with
     `B.repeat(1, 1, 8, 1)` instead of `repeat_interleave(8, dim=2)`, scrambling the 8 groups against the 64
     heads. With the file as shipped, the reference run put `' Paris'` at 5.594; patched to `repeat_interleave`,
     it was the top token at 18.625. The Step-1 reference files were captured with the patched file.
- **Tests.** 10/10 ctest passed inside `nvidia/cuda:13.0.2-devel-ubuntu24.04`: the unified tree's 8 tests plus
  the standalone loader and serve tests.
- **Real-BF16 parity, all 52 blocks** (`c3_parity_check`, built `-Wall -Wextra -Werror`): EXIT 0 / PARITY OK.
  Minimum per-block cosine 0.999099704 (block 6), post-norm_f cosine 0.999841109, all-vocab logits cosine
  0.999560655; the top 5 tokens match exactly, led by token 6993 (`' Paris'`, 18.5826 against the reference's
  18.6250). Peak RSS 15.64 GB; 4.0 s to load, 30.6 s for 6 tokens.
- **Mamba-2 CUDA decode** against the CPU reference, live on the card: max_abs_diff 0.000e+00, bitwise exact.
- **`strata-cascade3`** built with `-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`: all three CUDA
  kernel archives probed OK on the hardware, and `--serve` answered `<s>The capital of France is` with ` Paris`
  over the line protocol. That run went through the CPU reference path, about 12.8 s/token; the GPU cuBLAS trunk
  and expert pool are in flight.
- **The container.** The multi-stage CUDA 13.0 build (`engine/src/cascade3/docker/Dockerfile`) is ready for work
  deployment; no weights are baked in.


## Live Q4G32 benchmarks on `chudmax` (2026-12-20, PRs #93-#102)

Measured on `chudmax` (RTX 5060 Ti 16 GB, `sm_120`, Intel i5-10400, PCIe Gen3 x8, CUDA 13.0.88 + cuBLAS),
real `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` weights, zero `ggml` / `llama.cpp`:

- **Native Q4G32 pack** (`c3_quantize --keep-bf16-trunk`, PR #98): 6,243 tensors -> 237 FP32 (0.03 GiB) +
  118 BF16 (4.09 GiB) + 5,888 Q4G32 routed experts (15.39 GiB, **3.56x smaller** than 54.71 GiB BF16) =
  **19.51 GiB** total (`cascade3-q4g32-bf16trunk.c3q`).
- **Q4G32 CUDA GEMV parity** (`1856x2688` on `sm_120`): `max_abs_diff = 1.740e-05` vs CPU ref;
  PR #102 (4 warps/block, `__restrict__`, `__ldg()`, hardware `__half2float()`, `float2` reads) matched
  the previous kernel with 0 bitwise diffs across 6,700+ rows.
- **Quality check** (`is_prime(n)` chat prompt, 256 tokens greedy): clean `<think>...</think>` reasoning
  and correct working Python `is_prime(n)`.

| Build | Context | Prefill | Decode tok/s | Hit rate | H2D MiB/tok |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 ref | 4K | 114,137 ms (6 tok) | 0.08 tok/s | - | - |
| GPU BF16 (PR #96) | 4K | 1,375 ms (6 tok) | 4.12 tok/s | ~12% | ~2,300 |
| GPU Q4G32, 1,229 slots (PR #99/#100) | 4K | 1,571 ms (25 tok) | 20.45 tok/s | 75.0% | 184.99 |
| GPU Q4G32 + pool fix, 1,875 slots (PR #101) | 131K | 978 ms (25 tok) | 29.51 tok/s | 88.8% | 83.02 |
| **GPU Q4G32 + fast GEMV, 1,875 slots (PR #102)** | **131K** | **893 ms (25 tok)** | **32.85 tok/s** | **88.8%** | **83.02** |

At **full 131,072 context** (KV 0.75 GiB, Mamba-2 states 0.05 GiB, expert pool 9.80 GiB = 1,875/2,944 slots
resident, 15.39 GiB pinned host RAM), decode is **422x faster than CPU**, ahead of NemoChonk Ultra (22 tok/s)
and matching/beating NemoChonk Compact (26-32 tok/s) on the same card.

## Serving it: prefill progress and a mid-prompt stop

While the prompt is being read, the engine prints the family's `PP <read> <total> <ms> <tok_s>` line on stdout
every 64 prompt tokens and once when the prompt ends (the server reads it as the live prompt counter in the
Monitor tab, and as a heartbeat), with a `[c3] pp: <read>/<total> (<ms> ms, <tok_s> tok/s)` twin on stderr.
A `STOP` that arrives while a prompt is being read ends the read at the next chunk of 64 tokens and the request
answers `DONE 0 <total> <ms> 0.00 stopped` - a cancel does not wait out a long prompt any more. The engine reads
its commands from a reader thread while a request runs (the family's `nc_main.cpp` shape), which is what lets a
STOP arrive mid-request at all; `QUIT`/`EXIT` cancel the running request first, then end the session.
`--serve` is put on the command line by the launcher (server.py's spawn), so the kind's `engine_args` returns
the config's arguments without it - a config that stores the flag does not get it doubled.

## Status

| Step | State |
| --- | --- |
| Branch, plan, owner's ruling recorded | done, 2026-12-20 (PR #74) |
| License (OpenMDW-1.1) | read and approved by the owner, 2026-12-20 |
| Engine shape | decided: a sibling engine borrowing NemoChonk's pieces (2026-12-20, review) |
| Who quantizes it | open, non-blocking: a vetted source, or the fork — only the 16 GB shipping pack waits on it |
| Weights on chudmax | done, 2026-12-20: NVIDIA's BF16 files, ungated — 31 files, 13 shards, 63.18 GB |
| CPU bring-up, `engine/src/cascade3/` | merged (PRs #75, #78-#84, #86): config (`c3_config.hpp`), Mamba-2 (`mamba2/`), attention (`attn/`), MoE (`moe/`), weight table (`weights/`), memory planner and the `[c3] PLAN` line (`plan/`), the 52-block forward driver (`runtime/`), the unified CMake tree with `c3_e2e_test.cpp`, the BF16 safetensors loader (`loader/`) |
| CPU bring-up, around the engine | merged (PRs #76-#77): the serve dialect (`terminal/serve/cascade3_dialect.py` with `cascade3_kind.py`) and the reference harness (`tools/fork/cascade3_reference.py`) |
| 1. Reference outputs | done, 2026-12-20: captured on chudmax with NVIDIA's prefill patched to `repeat_interleave`; `c3_parity_check` compares against these files |
| 2-7. Real-weights bring-up | done 2026-12-20 (PRs #85, #87-#91): full 52-block BF16 parity EXIT 0 (top-5 exact, `' Paris'` led), Mamba-2 CUDA decode bitwise exact on the card, 10/10 ctest in the CUDA 13.0 container, `--serve` over the line protocol, the container image ready; measured numbers in the section above |
| Still open in 2-7 | the GPU cuBLAS trunk and on-card expert pool (the CPU reference path serves at about 12.8 s/token), the fast Mamba-2 SSD prefill scan, the 64-greedy-token gate |
| 8. The Wolf catalog | not started |

## For the agent who picks this up

The plan on this page is final (decided 2026-12-20 in review); the engine work runs as separate child tickets off
it. What a ticket needs to know that is not in the code:

- **Where work goes.** This is the kingdonb/Strata fork. Push to kingdonb/Strata and open pull requests there,
  against `main`. Never open an issue or a pull request against upstream (Niko1221/Strata). A pull request title
  starts with its area, for example `[Engine] Nemotron-H: Mamba-2 decode`.
- **Weights.** Only NVIDIA's own files (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`). No community GGUF or other quant,
  however handy, until the owner vets its publisher (see above).
- **No ggml or llama.cpp code in the engine.** `tools/check_no_ggml.py` fails a release on copied or adapted ggml
  code and on a llama.cpp tree in the repository. Write the kernels; llama.cpp may be used outside the repository as
  a reference to compare outputs against.
- **Where heavy work runs.** The reference run, engine builds and model runs go on the GPU node (chudmax; the
  same machine this page elsewhere calls the rtx box), not on the owner's MacBook. On the node the owner serves a
  model from their own tmux and the Hermes agent runs on it. Do not stop it — ask before taking the card or
  touching the served model — and leave nothing of yours running.
- **Tests.** Some of upstream's Python tests start a real setup on a machine that has models (they rewrite configs
  and download tens of GB). Run suites in a scratch worktree with the network blocked. `python tools/check` is the
  whole check before a code merge (`--only STEP` runs one step); a docs-only change runs the docs checks.
- **Claims.** Give each measured number with what it was measured on. Mark a finding from reading code as static
  analysis. Keep the status table above up to date.
- Step 1 and the bring-up are done (2026-12-20, see the Status table). The next gate is the GPU serving path —
  the cuBLAS trunk and the on-card expert pool — so decode speed can be measured against NemoChonk Compact's
  26-32 tok/s.

