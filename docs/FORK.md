# About this fork (kingdonb/Strata)

This fork is upstream Strata plus a small set of additions. It publishes its own releases on kingdonb/Strata: a signed
update feed, the one-line installers and the Terminal (Control) packages, tagged `-mbp.rtx.N`; every engine is upstream's
(from v0.2.23; earlier releases carried the fork's own Inkling engine for Linux CUDA 13, see "Releasing from the fork").
A second train, tagged `-wolf.N`, is built and signed by a workflow when its tag is pushed, and its Terminal offers only
models of Western origin: [WOLF.md](WOLF.md).

- Base: upstream **v0.2.36.1** (published as release **v0.2.36**, which also carries `strata-nemochonk` 0.1.88), merged on
  2026-12-20 (1 file in conflict: `AGENTS.md`). It brings 0.2.36 (unified CUDA+HIP multiarch, full-MTP depth 1-6, fused
  GDP, Intel SYCL Wave 2, Metal fast, 1M elastic KV, and the 0.1.88 NemoChonk pp-pool hotfix), Control 0.1.88. Upstream
  **v0.2.35** was merged on 2026-12-19 (5 files in conflict: `AGENTS.md`, `app/host/server/index.mjs`, where
  the fork's tool approval sits beside upstream's NemoChonk effort mapping; `terminal/serve/server.py`, where the fork's remote
  engine sits beside upstream's `service_tier` and `prompt_cache_key` check; `terminal/tools/strata_mcp.py`, where the fork's
  `--engram` sits beside `--dmtp5` and `--tokenizer`; and its test's Mac model list). It brings 0.2.34 (Qwen4 on the main
  engine on every AMD card, `strata-q4-lite` gone from every package) and 0.2.35 (NemoChonk-Nano-95B-A7B on the new
  `strata-nemochonk` 0.1.85 engine), Control 0.1.85. Upstream v0.2.33 was merged on 2026-12-16 (2 files in conflict: `AGENTS.md`, `terminal/tools/strata_mcp.py`, where
  the fork's installed-model index and `.strata` download check sit beside upstream's new `context_arg`). It brings 0.2.31
  (the v3 update from a 0.2.29 install, ModelScope as a source, the Mac back up to date), 0.2.32 (ISTA-DASLab's four
  K-quant builds of Qwen4; every Qwen4 build on NVIDIA, Intel Arc and the Mac runs on the main `strata` engine, and
  `strata-q4-lite` is gone there) and 0.2.33 (Qwen4 on the main engine on AMD too; DFlash2 in every Qwen4 Drafting menu,
  and it now really starts on the `.strata` tiers), Control 0.1.83 and the main engine 0.1.83. Upstream v0.2.30 was merged on
  2026-12-12 (1 file in conflict, `AGENTS.md`); it brings Qwen4-35B-A3B v3
  (Compact and Balanced, with an update card that keeps v2 until asked), the main `strata` engine for a Qwen4 tier that
  does not fit the card (NVIDIA, Intel with pictures off), q4-lite engines 0.1.79 and Control 0.1.79. Upstream's own
  Mac packages for 0.2.30 come later; the fork builds its Mac Control from this tree as always. Upstream v0.2.29 was
  merged on 2026-12-08 (6 files in conflict). It brings 0.2.28 (the download service,
  `strata scan`, and the "Dec 5" fixes, now with their source) and 0.2.29 (Qwen4 engines 0.1.77 for NVIDIA, Qwen's new
  MTP draft layer, DFlash2 for Qwen4 as an opt-in). `strata serve` now repairs a run config's paths at start; with
  `--engine remote` the fork does not refuse a config whose own engine files are gone, since a remote front-end does not
  start them. Upstream v0.2.27 was merged on 2026-12-05, and upstream v0.2.26 (merged on 2026-12-04, 8 files in conflict) brings 0.2.25
  (Ling-3.2-Air and its engine `strata-ling32`; Inkling at 128K on every card, with chats kept on disk) and 0.2.26
  (Qwen4-35B-A3B and its engine `strata-q4-lite`). The fork's Qwen3.6 rows on a Mac come after upstream's new Ling and
  Qwen4 rows, and its tool approval sits beside upstream's new context-window note for the agent. Upstream v0.2.24
  (merged 2026-12-02, 12 files in conflict) — upstream 0.2.24's
  new app adds its own built-in agent tool servers (a visual browser, a memory) beside the fork's built-in Strata tools,
  and its own Tools button in the composer, which replaced the fork's; the fork keeps its tool approval for the Strata
  tools in Plan mode, the connected-servers line in the context panel, and the tool results it hands back to the engine.
  Upstream v0.2.23 (merged 2026-11-28, 11 files in conflict)
  has its own CUDA picture reader for Inkling (`engine/src/inkling2/cuda/ink_vision_cuda.cuh`), so the fork dropped its
  own (owner decision, 2026-11-28): `engine/src/inkling2/` is upstream's again, byte for byte, and with it the fork's
  CPU fallback (`--vision-cpu-max-tokens`), the `strata-inkling-vision-check` tool and Control's `BUILD.json` check for
  the fork's engine. Upstream reads pictures on the CPU on a card under 24 GB; `--vision-reader gpu` (or `--vision gpu`
  in `strata launch`) reads them on the card and holds about 1.3 GB back from the experts at start. The v0.2.21 merge
  (2026-11-24) took upstream's Inkling error exit (`strata::core::exit_device_error`: flush,
  then `_Exit(3)`) in place of the fork's `INK_DIE`. 0.2.16 had moved the top level into `app/`, `engine/`, `terminal/`, `docs/` and
  `tools/`; the fork's own scripts are in `tools/fork/`. The fork's five Settings strings are `s9900`-`s9904`, far
  from upstream's numbering, which took the fork's earlier numbers twice.
- Upstream 0.2.14 removed DeepSeek V4.1-Flash from the tree. The fork follows: it has no DeepSeek either.
- Versions: upstream's (app and Terminal 0.2.35, Control 0.1.85, the main `strata` engine 0.1.84 (0.1.85 on the Mac), `strata-nemochonk` 0.1.85, the other engines as upstream's feed lists them). The fork no longer keeps a version
  line of its own. A fork release will add a suffix to upstream's number (owner decision, 2026-11-14).
- Updates: a Terminal installed from a fork release reads the fork's signed feed
  (`github.com/kingdonb/Strata/releases/latest/download`, key `e52bcd0bc55781a9`), so `strata update` installs the
  fork's releases there. The address and key are written in when a release is built (`tools/fork/fork_release.py
  bake`); the tree itself keeps upstream's, so a source checkout and the desktop app (not part of a fork release yet)
  still read upstream's feed. A release that keeps the same Control version (a `.2` after a `.1`) is installed by running
  the installer again, not by `strata update`.

## What the fork adds

Everything else in the tree is upstream's file, byte for byte. `git diff v0.2.35 HEAD --stat` lists the whole
difference.

| Addition | Where |
| --- | --- |
| Qwen3.6-35B-A3B on Apple Silicon (Metal) | `engine/metal/kernels/q36*.metal`, the K-quant kernels in `engine/metal/kernels/quant.metal`, `engine/metal/src/engine/q36_metal.cpp`, `engine/metal/src/engine/q36_prefix_plan.hpp`, `engine/metal/tests/q36_*`, `engine/metal/tests/moe_sim.cpp`, `terminal/tools/qwen35/q36_*`; documented in [QWEN36_METAL.md](QWEN36_METAL.md) |
| Serial GPU dispatch for the Qwen3.6 graphs, the dispatch tally and the argument-count guard | `engine/metal/src/mtl_rt.h`, `engine/metal/src/mtl_rt.mm` (`set_serial_graphs`; off for every other engine) |
| The direct chat asks before a connected tool runs (Manual and Plan ask, Bypass runs) | `terminal/serve/server.py` (`GET /v1/mcp/tools`, `POST /v1/mcp/call`), `app/host/server/tool-run.mjs`, `app/host/server/index.mjs` (`/api/tools/run`), `app/host/server/inference.mjs`, `app/host/src/lib/store.ts`, `app/host/src/app/ContextPanel.tsx`, `app/host/src/components/ComposerControls.tsx` |
| The built-in Strata tools in the agent (`mcp__strata__*`) | `app/host/server/native-control.mjs` (`strataToolSpec`), `app/host/server/agent/` (`profile.mjs`, `tools-settings.mjs`, `plugins/strata-gate.mjs`, `agent-bridge.mjs`), `app/host/src/components/SettingsTools.tsx`, strings `s9039`-`s9042` in `app/host/src/locales/` |
| The built-in Strata tools in the engine's own chat | `terminal/serve/mcp.py` (`builtin_strata_server`, `"mcp": {"builtin_strata": false}` turns it off). The server tells the tools its own port, config and key (`STRATA_MCP_HOST_*`), so `terminal/tools/strata_mcp.py` marks it as the chat's own server (`this_chat`), reads its config and engine log, and refuses to stop it; `terminal/tools/test_strata_mcp_host.py`. The model table counts a size as installed when a config `strata launch` wrote holds it (its `.choices.json`, or its `model_name`), not only a config named after the size: upstream's table listed every model `strata launch` set up as not installed (`installed_index`, `installed_row`; `LaunchConfigsInTheModelTable`). `strata_status` counts a model folder of `.strata` files (Hy4-Flash, Inkling-2-Mini) as a finished download: upstream counted `.gguf` files only and listed both as incomplete (`download_state`; `DownloadsInStatus`) |
| The Qwen3.6 size the Mac runs (UD-Q2_K_XL, pinned by size and SHA-256), and the Qwen3.6 rows in the Mac model list | `terminal/strata_control/mac_q36.py`, `terminal/tools/strata_mcp.py` (`_mac_qwen36`) |
| Qwen3.6 setup on a Mac (`./setup.sh --family qwen36`) | `engine/metal/setup_mac_q36.py`, the hand-over in `engine/metal/setup_mac.py` (`qwen36_setup`), `terminal/tools/test_setup_mac_q36.py` |
| The Qwen3.6 engine's settings in the register, its result folders in the bench index, the guarded check script | `terminal/data/settings-register.json` (13 `STRATA_Q36M_*` entries), `docs/bench-results/README.md` (two rows), `tools/fork/check_guarded.sh` |
| The M2 validation records, the Metal roadmap and review, the sandbox notes | `docs/QWEN36_METAL*.md`, `docs/m2-sessions/`, `docs/M2_*.md`, `docs/ENVIRONMENT.md`, `docs/blog/`, `docs/bench-results/2026-10-*-m2-q36-*` |
| A frozen engine is ended on the `--batch` path too (every Inkling request takes it, even at `--parallel 1`): the reader, a slot and the drain after a disconnect call the stall check, so a silent engine with no CPU, I/O or GPU work is ended after `ENGINE_STALL_S` (90 s) instead of never | `terminal/serve/server.py` (`_control`, the slot reader in `generate_batched`, `_drain_control`), four tests in `terminal/serve/test_server.py` (`SilentEngine`) |
| `--engine remote` front-end delegation for the serve API: a stateless front-end (`strata serve --engine remote --engine-url ...`) serves the web UI, the MCP hub, the Host guard and the metrics while a resident Strata server generates; usage is accounted from the upstream, client disconnects cancel the upstream request, an unreachable upstream answers honestly (degraded health, 503 on generation and proxies, `strata:engine_up 0`), never a mock fallback | `terminal/serve/remote.py` (new), `terminal/serve/server.py` (delegation branches, `--engine-url` / `--engine-api-key` / `"remote_url"`, honesty surfaces), `terminal/serve/prometheus.py` (`strata:engine_up`), `terminal/strata_cli/cli.py` (`strata serve` flags, the key only via `STRATA_ENGINE_API_KEY`), `terminal/serve/test_remote.py` (29 tests), [DETAILS.md](DETAILS.md#a-front-end-without-an-engine---engine-remote) |
| Run configs that hold a key stay owner-only. A run config can hold the server's API key and, in this fork, MCP servers whose `headers` or `env` carry a key. Setup rewrote it through a fresh temporary file, so after an update it was world-readable (0664 on Ubuntu) even when it had been 0600, and so was its `.bak` (seen on chudmax, 2026-12-08). Now a config with a key is written 0600, any other rewrite keeps the file's mode, and a `.bak` keeps the config's mode. `strata launch`'s own configs were already 0600. The fork owns this because it is the fork that tells people to put MCP keys in run configs ([MCP_NEW_MODEL.md](MCP_NEW_MODEL.md)) | `terminal/strata_control/private_config.py`, its calls in `terminal/setup.py` (`write_config`, the `.bak` copy, `migrate_run_configs`) and `terminal/strata_cli/launch/adopt.py` (`write`), `terminal/tests/terminal/test_fork_private_run_configs.py` |
| The Wolf release train: a release per tag `vX-wolf.N`, signed in the workflow, whose Terminal lists, downloads and starts only Inkling-2-Mini and NemoChonk. Nothing changes in a source checkout or in an mbp.rtx build: the train's policy is written into the build's checkout by `bake --train wolf` | `tools/fork/trains/` (`wolf.json`, `wolf.policy.json`), `terminal/strata_control/train_policy.py`, `tools/fork/fork_release.py` (`--train`, `tag`, `plan`, `audit`, `notes`), `.github/workflows/fork-wolf-release.yml`, `terminal/tests/terminal/test_fork_train_policy.py`, `test_fork_wolf_release.py`, `test_fork_wolf_e2e.py`; documented in [WOLF.md](WOLF.md) |

## Syncing with upstream

Merge a release tag. Do not apply path-scoped diffs by hand again.

```
git fetch origin --tags
git merge v0.2.16          # the next upstream tag
```

Conflicts can only appear in the files of the table above. For each one, take upstream's change and keep the fork's
addition beside it. When upstream fixes something the fork also fixed, take upstream's fix and drop the fork's.

After a merge:

1. Upstream's fast checks (`tools/check`: the Python suites, the app's typecheck, tests and build, the docs checks).
   On Linux run `python tools/check`. On a Mac run `tools/fork/check_guarded.sh`, never `tools/check` in a checkout you
   serve models from. On a Mac `setup.py` hands its whole command line to `engine/metal/setup_mac.py`, so a test that calls
   setup for real runs a real setup: on 2026-11-14 that rewrote a run config in the live checkout and started its
   model, and in a clean worktree it began downloading a model (58 GB). The two tests found then are fixed; upstream
   runs the Python suites on Linux and Windows only, so another can appear. The script runs the checks in a scratch
   worktree with a scratch `HOME`, no outside network and no write access to the checkout or the model folders:

   ```
   STRATA_GUARD_READONLY=$HOME/w/Strata-data:$HOME/Documents/Strata tools/fork/check_guarded.sh
   ```

   Many tests fail on a Mac on pristine upstream too. Compare with the same run of the upstream tag
   (`tools/fork/check_guarded.sh v0.2.35`) before reading a failure as the fork's.
   After adding a `STRATA_*` setting to the engine, add it to `terminal/data/settings-register.json` (run
   `python tools/settings_register.py`, keep only the new entries, fill in `status`, `owner`, `note`); after adding a
   folder under `docs/bench-results`, run `python tools/bench_results_index.py` in a clean checkout.
2. Build the Metal engine (`cmake -S metal -B build-metal -G Ninja -DMETAL_CPP_DIR=third_party/metal-cpp`, then
   `cmake --build build-metal --target strata`) and the Qwen3.6 tests (`q36_compile_test`, `q36_chunk_parity`,
   `prefix_plan_test`, `moe_sim`).
3. Run the Qwen3.6 gates on the Mac with the model loaded. The commands are in [QWEN36_METAL.md](QWEN36_METAL.md).
4. Check the Wolf train ([WOLF.md](WOLF.md#after-an-upstream-sync)). Run its three test files
   (`test_fork_train_policy.py`, `test_fork_wolf_release.py`, `test_fork_wolf_e2e.py`): they bake a scratch copy and run
   the policy's self-test in it, with no network. Rule on each new model family and on each new file in
   `terminal/data` (a family is not offered, and a data file stops the Wolf bake, until somebody does). Then push a
   `wolf-release/...` branch for a rehearsal before the next Wolf tag.

Push the upstream tags the fork merged (`v0.2.2`, `v0.2.3.1`, `v0.2.13.1`, `v0.2.14`, `v0.2.14.1`, `v0.2.15`, `v0.2.16`, `v0.2.17`, `v0.2.18`, `v0.2.19`, `v0.2.20`, `v0.2.21`, `v0.2.22`, `v0.2.23`, `v0.2.24`, `v0.2.25`, `v0.2.26`, `v0.2.27`, `v0.2.28`, `v0.2.29`, `v0.2.30`, `v0.2.33`, `v0.2.34`, `v0.2.35`, `v0.2.36`, `v0.2.36.1` so far) to the fork, not every upstream tag.

### Names the two sides share

Upstream's model tables are keyed by the bare size name, and Unsloth uses the same size names for different models.
`UD-Q2_K_XL`, `UD-Q4_K_XL` and `UD-Q6_K_XL` are Qwen3.8-Flash-Next sets in `setup.py` `MODELS` and in
`terminal/strata_control/mac_fit.py` `MAC_MODELS`, and they are also Qwen3.6 sizes in `OWN_PATH_FAMILIES["qwen36"]`. Never add a
Qwen3.6 size to `MODELS`, `MAC_MODELS` or a label map under its bare name: it would replace or relabel the Flash-Next
set. Reach Qwen3.6 through its family (`own_size("qwen36", ...)`, `--family qwen36`).

`setup.py` is upstream's file, byte for byte. Its `OWN_PATH_FAMILIES["qwen36"]` lists the sizes upstream's CUDA and
HIP path runs; a size added there is offered on every PC and, for a PC with little RAM, recommended. The size the Mac
runs is in `terminal/strata_control/mac_q36.py` and nowhere else.

## Open work after the 2026-11-14 merge

- **Qwen3.6 setup on a Mac: ported, not yet run end to end on the Mac.** `./setup.sh --setup --family qwen36` goes to
  `engine/metal/setup_mac_q36.py` (a file of its own; `engine/metal/setup_mac.py` only hands the run over). It writes the run config
  the way `setup.py` does for this family on a PC: `"arch": "qwen35moe"`, `--max-context`, `--mtp` as a draft count.
  A run config written before the merge has no `"arch"`, so the rest of Strata reads it as a Flash-Next config: run
  setup again (the model file is found where it is and not downloaded again), or add `"arch": "qwen35moe"` by hand.
  `strata launch` on a Mac installs upstream's packaged Metal engine, which has no Qwen3.6 path: use `./setup.sh`
  from this checkout until the fork publishes its own engine package.
- **Qwen3.6 names in the app.** Settled (task 000861, 2026-11-19): the sizes are labelled through their family
  (`QWEN36_LABELS` in `app/host/src/lib/native-catalog.ts`, resolved by `sourceFamily`, a test in
  `app/host/tests/qwen36-labels.test.mjs`); the bare-name map stays Flash-Next's.
- **The Metal gates on the merged engine.** See the merge's pull request for what was run and what was not.

## Releasing from the fork

Upstream has no release workflow. It builds on build boxes without a key and signs on one release PC
([tools/packaging/UPDATES.md](../tools/packaging/UPDATES.md)). The fork follows the same split, with three choices of its own:

- **The tree keeps upstream's addresses and upstream's key.** The fork's release address and public feed key
  (`tools/packaging/fork/feed-key.pub.json`, key id `e52bcd0bc55781a9`) are written into the sources when a package is
  built, by `tools/fork/fork_release.py bake`. So upstream's tests that pin its addresses still hold, and a merge does
  not conflict there. A source checkout therefore still reads upstream's feed: only an installed fork release reads
  the fork's.
- **Upstream's engines and drafters are not built or uploaded again.** `tools/fork/fork_release.py carry` checks
  upstream's signed feed against upstream's key and copies its engine and drafter entries, with upstream's
  addresses, sizes and SHA-256, into the fork's feed. A fork Control trusts both keys: the fork's for the feed, and
  upstream's because each engine package carries upstream's signature. Upstream's Metal engine is left out (it has
  no Qwen3.6 path); the fork's own Metal engine package is open work. There is no DeepSeek member.
- **No exception since v0.2.23.** Until v0.2.22-mbp.rtx.1 the Inkling 2 Mini engine for Linux CUDA 13 (`strata-inkling`,
  shape `inkling2`) was the fork's own build, for engine changes upstream lacked: `0.1.65.1` in v0.2.19-mbp.rtx.2,
  `0.1.66.1` in v0.2.20-mbp.rtx.3, `0.1.67.1` in v0.2.21-mbp.rtx.1 and `0.1.69.1` in v0.2.22-mbp.rtx.1 (the CUDA picture
  reader). Upstream 0.2.23 has both the exit fix and a picture reader, so the fork carries upstream's `strata-inkling`
  like every other engine. If the fork needs its own engine again: build it with `tools/fork/inkling_release.sh` in
  `nvidia/cuda:13.0.2-devel-ubuntu24.04`, give it a fourth version part, sign it with the fork's key, and put its entry
  in place of upstream's in `RELEASE/shapes` before `build-feed`.
- **The feed sequence is upstream's times 1000, plus N** (`tools/fork/fork_release.py sequence`). A PC refuses a feed
  older than the last one it accepted, so a PC that ran upstream needs a higher number. A PC that took a fork feed
  refuses upstream's feed afterwards.

The steps of a release `vX-mbp.rtx.N`:

1. Push the commit to a branch named `fork-release/...`, or run the "Fork release build" workflow by hand. It bakes,
   builds the Terminal for Linux x86_64 and macOS arm64, smoke-tests it and packs it as the feed's Control package.
   Download the two `fork-control-*` artifacts into one folder `RELEASE` (`control/`, `install.sh`, `install.ps1`).
   This is the only job the fork runs on a Mac; when GitHub's Mac runners are busy, run it on the owner's Mac
   ([MAC_RUNNER.md](MAC_RUNNER.md)).
2. Download upstream's `strata-feed.json` and `strata-feed.json.sig` of the same version, then:

   ```
   python tools/fork/fork_release.py carry --upstream-feed strata-feed.json --upstream-sig strata-feed.json.sig \
       --upstream-tag vX --out RELEASE
   ```

3. On the owner's machine, with the key (the only step that reads it):

   ```
   python tools/packaging/feed_tool.py build-feed --out RELEASE --key KEYDIR/feed-key.json \
       --sequence $(python tools/fork/fork_release.py sequence --upstream-feed strata-feed.json -n N) \
       --engine RELEASE/engine --drafters RELEASE/drafters --shapes RELEASE/shapes \
       --control RELEASE/control --no-dsv41-carry
   python tools/packaging/feed_tool.py verify-feed RELEASE --pub tools/packaging/fork/feed-key.pub.json
   ```

4. Tag the commit `vX-mbp.rtx.N` and publish a normal (not pre-release) GitHub release on `kingdonb/Strata` with
   `strata-feed.json`, `strata-feed.json.sig`, `install-manifest.txt`, `install.sh`, `install.ps1` and the two
   Control archives as flat assets. The one-line installers and `strata update` read `releases/latest/download`.
5. On a PC: `curl -fsSL https://github.com/kingdonb/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh`.

The desktop app is not part of a fork release yet: it would need a Tauri updater key and its own addresses
(`app/desktop/src-tauri/tauri.conf.json`, `app/host/server/updates.mjs`).

The steps above are the mbp.rtx train's. The Wolf train has none of them: pushing a tag `vX-wolf.N` builds, signs and
publishes it ([WOLF.md](WOLF.md#making-a-release)). It has its own key, its own address (the rolling release `wolf`,
never "latest") and its own feed channel, so neither train's machines accept the other's feed.

### The two machines a fork release is for (owner, 2026-11-14)

| Machine | What it runs | What a release needs for it |
| --- | --- | --- |
| `mbp`: a MacBook with an M2 and 24 GB (about 18 GB of it wired while the model runs). The owner's own computer; it has to work offline. The signing keys are made and kept here. | Qwen3.6-35B-A3B on this fork's Metal engine | The fork's own Metal engine package (`macos-arm64`, `metal`), built on this Mac, and the fork's Control |
| `rtx`: `chudmax`, Ubuntu on x86_64 (kernel 7.0), 64 GB of RAM, one NVIDIA RTX 5060 Ti with 16 GB | Qwen3.8-Flash-Next on upstream's CUDA engine | The fork's Control for `linux-x86_64`. The engine is upstream's `strata-engine-<version>-linux-x86_64-cuda-cuda13` package, signed again with the fork's key (`feed_tool.py sign-package`) or trusted through upstream's key |

### Names and version numbers

- A fork release is tagged with upstream's version and the suffix `-mbp.rtx.N`: `v0.2.14-mbp.rtx.1` was the first
  release, on upstream v0.2.14; `v0.2.14.1-mbp.rtx.1` followed the same day (the suffix names the two machines above; `N` counts the fork's releases on that base).
- The suffix belongs to the git tag and the GitHub release only. Versions inside the signed feed must be plain numbers
  with three or four parts: `terminal/strata_control/feed.py` `version_key` refuses anything else ("is not a version number"),
  and where a suffix is allowed (the installed app's version, `terminal/strata_cli/handover.py`) it reads as a pre-release and
  sorts below the same number. So the packages of a fork release carry upstream's numbers (Control 0.1.60.1,
  engine 0.1.60).
- A second fork release on the same upstream base (a `.2` after a `.1`) carries the same package versions, because
  they are upstream's numbers; `strata update` refuses it (it only installs a higher version). The convention the
  releases follow (written out in the v0.2.15-mbp.rtx.2 notes): such a machine is updated by running the fork's
  installer again — it installs the Terminal beside the old one and keeps the models and the settings.
  `strata update --force` does not help here: it only tries again a version that failed its test start or was rolled
  back from (`terminal/strata_control/updater.py`), never the one already current. A release on a newer base updates
  with `strata update` as usual
  (v0.2.16-mbp.rtx.1 did: Control 0.1.62 and engine 0.1.62 are both newer than 0.1.61).

- A Wolf release is tagged `vX-wolf.N`, N from 1 to 499, and its feed sequence is upstream's × 1000 + 500 + N. The
  mbp.rtx train uses upstream's × 1000 + N. The two do not share a number as long as an mbp.rtx N stays below 500 on
  one upstream base; the tool does not enforce that limit. The tag `wolf` itself is not a release number: it is the
  fixed tag of the rolling release that Wolf installers read.

## Owner decisions on record

- 2026-11-14: nothing from this fork is offered upstream. It lives in the kingdonb tree only. Upstream chose not to
  support Qwen3.6 on Metal, for good reason (a laptop runs it hot and slowly); the fork is for people who want to try
  it anyway. A bug found in upstream's code is fixed here and noted in this file, not reported there.
- 2026-11-14: the Metal work ships in the fork's own releases. If a signed feed is published, its versions are
  upstream's, unmodified; the fork's `-mbp.rtx.N` tag is added beside upstream's tag so that it is plain the release
  is not upstream's. The fork does not rebuild upstream's engine unmodified: where upstream's engine is right for a
  machine, upstream's package is used.
- 2026-11-14: on the owner's MacBook, full test suites, engine builds and model runs happen in a window the owner
  names (overnight as a rule). Unscheduled work stays light.
- 2026-11-14: when the fork and upstream both changed something, follow upstream unless the fork's work is expressly
  new. Adopt upstream's version numbers. Publish only the upstream tags the fork merged. A fork release carries a
  suffix on upstream's number.
- 2026-11-22: v0.2.19-mbp.rtx.2 ships the fork's own build of the Inkling engine (Linux, CUDA 13) with the fork's
  fixes, version `0.1.65.1`: newer than upstream's 0.1.65, so `strata update` installs it beside the old one. This
  departs from "versions are upstream's, unmodified" for that one package; the reason is that a package with
  upstream's number would never reach a machine that has upstream's.
- 2026-12-19: the Wolf train. A release for every tag `vX-wolf.N`, built and signed by a workflow with nobody at a
  keyboard; whoever may push such a tag may release. Its key is a separate key kept as a GitHub environment secret.
  This departs from "the signing keys are made and kept on the owner's Mac" for that one key; the mbp.rtx key stays
  where it was. A Wolf Terminal offers only weights of Western origin. The rule is "no bilateral coordination":
  weights from a Chinese entity are out, and so is anything anyone built from them (a quantization, a fine-tune, an
  adapter). A Western party's own work stays in even when that party also repackages a Chinese model. Ornith is out
  (derived from Qwen); Inkling's DFlash 2 drafter is in (Inco AI, a United States company, trained it for Inkling).
  The list is in [WOLF.md](WOLF.md).
- 2026-12-20: Wolf takes weights only from sources the owner has vetted: the model's maker, upstream Strata's author,
  and vetted Western parties for their own work (ISTA-DASLab, Unsloth, Inco AI). A vetted party's copies of
  Chinese-derived weights stay out; its methods stay usable. A LoRA, fine-tune, merge or quant from an unvetted
  source is out, because weights can hide a behaviour that a trigger in the input wakes. The fork has never trained
  a model. It brings up Nemotron-Labs-Cascade-3 (NVIDIA) without waiting for upstream, as it did Qwen3.6
  ([CASCADE3.md](CASCADE3.md)).
- 2026-10-25: a small bugfix rides along with the story that touches it; there is no separate patch release per fix.
  Each concern still gets its own commit and a line in the pull request, and the review of a mixed pull request lands
  as a docs file in the same branch (see [PR24_REVIEW.md](PR24_REVIEW.md)).

## History

- 2026-10-17 to 2026-11-09: the fork was developed on upstream 0.2.0 and synced twice by hand-applied, path-scoped
  diffs (v0.2.2 on 2026-10-23, v0.2.3.1 on 2026-10-25) with a skip-list. The 2026-11-14 merge retired that method and
  the skip-list: every skipped area is upstream's again.
- Fork changes that upstream later made in its own way, and that the merge dropped in favour of upstream's: the
  lifeline watcher identity (upstream #3590), the empty `STRATA_API_KEY` of a source-run server (#3851), ending the
  Time-skip process group (#4529, #4570), the Metal prompt path's expert-cache loan, the Gyro exclusion on the Mac,
  the consolidated Metal stubs file, and the test skips that existed only for the skip-list.
