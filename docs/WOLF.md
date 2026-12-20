# The Wolf release train

Wolf is a second release train of this fork (kingdonb/Strata). A Terminal installed from it offers, downloads and
starts only models of Western origin. Today that is two families: **Inkling-2-Mini** (Thinking Machines) and
**NemoChonk-Nano-95B-A7B** (Mistral AI).

The train is named after the Wolf Amendment, the United States rule that bars NASA from bilateral work with China.
The owner's rule for this train uses the same words: **no bilateral coordination**. It is the owner's rule for this
fork. It is not legal advice, and a Wolf release is not a certificate of compliance with any law.

The other train, `-mbp.rtx.N`, is unchanged. It still offers every model upstream does, and the owner still signs it by
hand ([FORK.md](FORK.md#releasing-from-the-fork)).

## What is in and what is out

The test is where the weights came from, not who repackaged them and not what a maker's name sounds like.

- A model made by a Western party is in.
- A model made by a Chinese entity is out, and so is every copy, quantization, fine-tune or adapter made from it, by
  anyone. Taking such weights and publishing something built on them is the coordination the rule excludes.
- A Western party's own work stays usable even when that party also repackages a Chinese model. Its repackaged copy
  is out; its other work is not.
- A model from a third country is not out by default. The owner decides.
- A model whose origin nobody states stays out until the owner decides.

### Weights only from sources the owner has vetted

The owner's rule, 2026-12-20: **no strange candy from strange sources.** Where weights come from matters for more
than their country. Weights can carry a hidden behaviour that wakes only when a certain trigger shows up in the
input, and then does something harmful without saying so. This has been shown to work. A file passed along by a
stranger is the easy way to plant one.

The fork has never trained a model. Every weight it serves comes from a third party, so the question is always which
third parties.

- **In:** the model's maker; upstream Strata's author, who is a maker too; and Western parties the owner has vetted,
  for their own work. Today that is ISTA-DASLab, Unsloth and Inco AI, as the table below says.
- A vetted party's own research and its builds of a Western model are in. Its copies of Chinese-derived weights are
  out: the fork does not download, reproduce or supply them. Its methods, such as ISTA-DASLab's work on how to
  quantize, stay usable even where they were developed on such weights.
- A LoRA, fine-tune, merge or quant from a source the owner has not vetted is out until the owner vets it.
- The fork does not wait for upstream to bring up a model. Nemotron-Labs-Cascade-3 is the first Wolf model brought
  up this way, as Qwen3.6 was on the other train ([CASCADE3.md](CASCADE3.md)).

| Family | Maker | Wolf | Why |
| --- | --- | --- | --- |
| `inkling-2-mini` (every build: Strata's `.strata` packs, ISTA-DASLab's and Unsloth's GGUF) | Thinking Machines, United States | **in** | |
| Inkling's DFlash 2 drafter | Inco AI, Inc., United States (its founders name UC San Diego and NVIDIA on the company's own page); trained for Inkling-2-Mini | **in** | Owner, 2026-12-19 |
| `nemochonk` (Ultra, Compact, the picture reader, the DMTP5 drafter) | Mistral AI, France | **in** | Hugging Face only: the two ModelScope mirrors are dropped |
| Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA's own weights; which quant, and whose, is still open) | NVIDIA, United States | **in**, not offered yet | Owner, 2026-12-20. Needs an engine first; work on branch `wolf/cascade-3` ([CASCADE3.md](CASCADE3.md)) |
| `qwen`, `swift`, `coder`, `unsloth`, `gyro`, `nvfp4` | all built on Qwen3.8-Flash-Next (Qwen team, Alibaba Cloud) | out | Chinese base, whoever made the build |
| `qwen36`, `qwen4-35b-a3b` | Qwen | out | |
| `ornith` | Ornith AI | out | Derived from Qwen (owner, 2026-12-19) |
| `hy4-flash` | Tencent | out | |
| `ling-3.2-air` | inclusionAI (Ant Group) | out | |
| `deepseek41` | DeepSeek | out | Already retired upstream |
| `--images qwen-image` | Qwen | out | |
| The tuned DFlash 2 packs, the MTP layer and the picture reader of Qwen3.8-Flash-Next | made for or from the Qwen base | out | |

Where the tree does not state a maker's country, the country above is from the maker's own public pages, read on
2026-12-19. Nothing in upstream's catalog is Korean or Japanese today.

## Installing

Linux and macOS:

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/kingdonb/Strata/releases/download/wolf/install.sh -o install.sh && sh install.sh
```

There is no Windows Terminal in a Wolf release yet (the fork builds none), so `install.ps1` stops and says so.

Then, as with any Strata Terminal:

```sh
strata launch --plan --family inkling-2-mini --model sq-15
strata launch --family inkling-2-mini --model sq-15 --yes --no-tui
```

`strata update` on that machine reads the Wolf address from then on. An mbp.rtx or upstream Terminal on the same
machine is a different install; a Wolf Terminal does not hand over to it.

## What a Wolf Terminal does differently

- **It lists two families.** The Terminal menu, `strata launch`, the MCP tools and setup all read one catalog, and
  the catalog holds only the families the train's policy file names. A new family that upstream adds later is not
  listed until somebody adds it to the policy file: the list is an allow-list.
- **It recommends from those two.** Inkling-2-Mini first, then NemoChonk, by what fits the computer.
- **It refuses the others by name.** `--family qwen`, a Qwen size such as `--model q2_0`, and `--images qwen-image`
  stop with exit code 2 and a sentence that names the train. Setup reads the option as upstream's parser does, so a
  shortened `--fam` and a family given twice are refused too. A setup that names no model stops with upstream's own
  "Setup stopped". On a PC, `setup.py --check` shows the computer's parts and then stops with exit code 2 where
  upstream would list its sizes: they are sizes of other models. It points to `strata launch --plan`.
- **It does not start another family's run config.** A config left on the machine by another install is refused by
  `strata serve` with exit code 2, before anything is prepared or moved. The same holds for a config of the train
  that carries another model's picture generation or picture reader, and for a build of the person's own
  (`"custom": true`) on a model the train leaves out.
- **It does not download from elsewhere.** Downloads go through one opener (`strata_control/netpolicy.py`). Under the
  policy that opener refuses the ModelScope hosts, a model-hub file from a repository the policy does not list, and
  a GitHub release file whose name the policy does not list. A refused download is said once on the error output.
  One tool fetches by itself, `tools/quantscope.py`: it asks the same rule before every address. The file
  inspection tool (`tools/strata_inspect.py`, `setup.py --inspect`) is off.
- **One family's own commands are off.** `strata drafting` plans and fetches only Inkling's drafter. For another
  family it stops with exit code 2. `strata models update`, `strata models move-to-main` and setup's matching
  switches belong to Qwen4 and are refused.
- **Its MCP server speaks for the two families.** The instructions, the tool descriptions and the install tool's
  choices name only them. A model of another family left on the disk is listed apart, under
  `not_run_by_this_release`, and is not started. It can still be removed.
- **It reads its own feed.** The feed's channel is `wolf`, not `stable`. A Wolf Terminal refuses upstream's feed and
  the mbp.rtx feed, and those Terminals refuse the Wolf feed, by key and by channel.
- **It does not need the main `strata` engine.** Both families have their own engine program, so the feed lists
  only the `inkling2` and `nemochonk` engines, upstream's own packages with upstream's signatures.

`python -m strata_control.train_policy --show` (from the Terminal's folder) prints the policy in force.
`--selftest --expect wolf` exits 0 only when the release is whole. It checks that each hooked file carries its
line and still has the functions the hook changes, and then it tries the behaviour offline: the catalog, the
refusals of setup and of the server, the address rule, `strata drafting`, and the MCP texts. It does not check
the key, the feed address or the channel; the release audit does that.

A policy file that cannot be read stops the Terminal with one line and exit code 1. It does not fall back to
upstream's behaviour.

### Limits of the filter

**This is a filter, not a lock.** The policy file sits on the person's own disk, and upstream's tools remain free
software. Somebody who wants another model can install another Strata. Wolf promises what a person *receives* by
following the normal commands, not what a determined owner can do to their own machine.

Known gaps, left on purpose or not closed yet:

- The address rule judges model hubs and GitHub. A weights file on another host passes. So does a repository
  address with no owner in it.
- A scan lists every file of the Terminal that opens a connection by itself, and each one is reviewed by hand
  (`train_policy.DIRECT_FETCH_REVIEWED`). The scan knows the usual Python calls. It does not see a third-party
  client or a download program started as a process.
- The server on the scripted test engine (`--engine mock`) loads no model, and its config is not judged by family.
  The release's own smoke test needs that. An image generation section in such a config is still refused.
- Some of upstream's words still name other models, or speak for the main engine: the `--help` texts of `setup.py`
  and `strata launch`, one line of the Terminal's "build of your own" screen, setup's warning on an ARM64 Linux PC
  (the train builds no Terminal for one), and parts of the shipped launch guide (the sizes of the draft layer and
  the picture reader, the Tuning and Advanced steps). The bake rewrites the guide's example commands and the option
  rows that named other models, and stops on any `--family` command for another model; other prose is not checked.
- On a PC with an NVIDIA or AMD card, setup's first step judges RAM by the main engine's smallest size (32 GB).
  That is upstream's flow and it is kept. A Wolf Terminal says whose figure it is and points to
  `strata launch --plan`. Inkling-2-Mini's smallest build, SQ-10, is 10.47 GB. Below upstream's figure, `--yes`
  alone stops, and `--model NAME --yes` goes on.
- `strata launch --plan` with no size named picks one model of the release, Inkling-2-Mini first. To have
  NemoChonk judged, name it: `--family nemochonk --model Ultra`.
- When the installed engine is for another make of graphics card, upstream's sentence says "download the AMD
  version from" the releases page. A Wolf Terminal names the Wolf release's page there, but that page holds no
  package per card: run the installer again, and the Terminal fetches the engine for the card.
- A stop that the train adds in `setup.py` prints one line and exits. With `--output jsonl` it sends no error
  event, except the stop for a setup that names no model.
- An Inkling run config that names the main engine program is refused. Upstream would repair it. Run setup again.

## Making a release

Merge to `main` first. Then push a tag. That is the whole release:

```sh
git tag v0.2.35-wolf.1 <commit on main>
git push fork v0.2.35-wolf.1
```

- The tag is `v<upstream version>-wolf.<N>`, with N from 1 to 499. The version must be the tree's own, and the
  tagged commit must be on `main`.
- **Push one Wolf tag at a time and wait for its run to finish.** GitHub keeps one waiting run per group. A third
  release pushed while one runs and one waits cancels the waiting one, and its tag then has no release. Such a tag
  is not run again: push the next N.
- An N that does not follow the last release is a warning, not a stop.

The workflow "Fork Wolf release" (`.github/workflows/fork-wolf-release.yml`) then, with nobody at a keyboard:

1. **Plan.** Reads the tag. Stops when the tagged commit is not on `main` or when the Wolf public key file is not
   in the tree.
2. **Tests.** Runs the train's three test files in a checkout that is not baked. A release waits for them.
3. **Control**, per system (Linux x86_64 and macOS arm64): bakes the checkout for the train, runs the policy's
   self-test, builds and smoke-tests the Terminal, packs it as a Control package, and runs the self-test again
   inside the packed archive.
4. **Sign and publish.** It checks upstream's signed feed of the same version against upstream's key and copies the
   entries of the two engine shapes. It signs the feed with the Wolf key and removes the key file. A packed
   Terminal must accept the feed. Then the audit reads the release folder: channel, sequence, key, every address
   and name, each engine entry against upstream's signed feed, and inside each Control archive the trusted keys,
   the policy file and module, the hook line of every hooked file, the data files and the guides' commands.
5. Only then it publishes: the rolling release `wolf` is made if it is missing, the tag's own release is
   published, and the rolling release is brought up to date, the feed and its signature last.
6. The last step fails if GitHub shows a Wolf release as the repository's latest.

More to know:

- A Wolf release is never marked "latest". The mbp.rtx installers and `strata update` read the repository's latest
  release, and those machines do not trust the Wolf key.
- **The tag's own release is the record.** Once it is published, a later run for the same tag changes nothing in
  it: the run takes the record's files, checks them again and puts them on the rolling release. A fix needs the
  next N.
- While the rolling release is brought up to date, an install can stop at the checksum or at the signature. It
  never installs something unsigned. Each upload is tried three times. If the step still fails, run the publish
  job again.
- A second release on the same upstream version carries the same package numbers, as on the other train. A machine
  takes it by running the installer again.

### Where a release lives

| What | Where |
| --- | --- |
| The address installers and `strata update` read | `https://github.com/kingdonb/Strata/releases/download/wolf` (a rolling release at the fixed tag `wolf`) |
| The record of one release | the GitHub release of its own tag, `v<version>-wolf.<N>`, with the same seven files |
| Feed channel | `wolf` |
| Feed sequence | upstream's × 1000 + 500 + N (v0.2.35-wolf.1: 160 × 1000 + 500 + 1 = 160501) |
| Feed members | `control` and `shape_engines`; no `engine`, `drafters`, `models`, `dsv41` or `app` |
| Keys a Wolf Terminal trusts | upstream's `5d1bc23abbeffd0d` (each engine package carries its signature) and the Wolf key; never the mbp.rtx key `e52bcd0bc55781a9` |

The mbp.rtx train uses upstream's × 1000 + N. The two trains do not share a number as long as an mbp.rtx N stays
below 500 on one upstream version.

### The key, and who can release

The mbp.rtx key never leaves the owner's machine. Wolf is different on purpose (owner, 2026-12-19): its key sits in
GitHub so that a tag is enough. It is a **separate key**, so that what a tag can sign is only the Wolf feed.

One-time setup, by the owner, in this order and before the first tag:

1. Make the pair, outside any checkout: `python tools/packaging/feed_tool.py keygen --out KEYDIR`.
2. Commit the public half as `tools/packaging/fork/wolf-feed-key.pub.json`. A release stops in its plan without it.
3. In the repository's settings, create the environment `wolf-release` and limit its deployment tags to
   `v*-wolf.*`. Do this before step 4.
4. Add `WOLF_FEED_KEY` as a secret **of that environment**, not of the repository: the text of
   `KEYDIR/feed-key.json`, as it is or in base64.
5. Optional and recommended: a tag ruleset that limits who may create tags `v*-wolf.*`. Keep it to that pattern,
   or let the workflow's token create and move the tag `wolf`. If the workflow may not create `wolf`, the first
   release stops before anything is published. If it may not move it later, the run prints a warning and the
   release stands, because installs read the release's files, not the tag.

Nobody has to make the rolling release by hand: the first release makes it.

What that means:

- **Whoever may push a tag `v*-wolf.*` may release.** That person can also change the workflow in the tagged commit,
  so the right to push such tags is the right to use the key.
- **The lock is the environment's tag rule.** Only the publish job names the environment, and this workflow gives a
  rehearsal no environment and no secret. But that keeps the key from a branch only while the environment is
  limited to `v*-wolf.*` and the secret is an environment secret. Without the rule, any workflow file on any branch
  can name the environment and read the key. Nothing in the repository can check that setting.
- The publish job writes the key to the runner's temporary folder, checks that it is the train's key, signs once,
  and removes the file in a step that runs even when signing fails.
- Every action the workflow uses is pinned to a full commit id (looked up on GitHub on 2026-12-20).
- If the key is ever in doubt: make a new pair, commit the new public half, replace the secret, and release. Wolf
  Terminals installed before then keep trusting the old key until they are installed again.

### Rehearsal

A push to a branch named `wolf-release/...`, or a run of the workflow by hand, is a rehearsal. It builds and checks
with a throwaway key made in the run and publishes nothing; the release folder is kept as an artifact for one day.

- A rehearsal is always number 0. A tag given by hand must end in `-wolf.0`.
- It builds for Linux only unless the run asks for the Mac ([MAC_RUNNER.md](MAC_RUNNER.md)).
- Its packages trust upstream's key and the throwaway key. The secret half of that key is an artifact of the run,
  so anyone who can read the run can sign with it. **Never install a rehearsal's packages** and never upload them
  to a release. They are named `wolf-rehearsal-...` so they cannot be taken for a release's.
- It runs none of the steps that talk to GitHub's releases. Those are tested against a stand-in for `gh`. The first
  release is their first run on GitHub: watch it.

## How it is built

The tree stays upstream's. A source checkout, and a build without `--train`, are exactly what they were. Everything
Wolf-specific is one of these:

| File | What it is |
| --- | --- |
| `tools/fork/trains/wolf.json` | How the release is built and what its feed may name |
| `tools/fork/trains/wolf.policy.json` | What a Wolf Terminal may offer, fetch and start. The bake copies it to `terminal/strata_control/train_policy.json` |
| `terminal/strata_control/train_policy.py` | Reads the policy file. With no file it does nothing. With a broken file it refuses to run |
| `tools/fork/fork_release.py` | `bake --train wolf`, `carry --train wolf`, `sequence --train wolf`, `tag`, `plan`, `audit`, `notes`. It reads no private key and uploads nothing |
| `.github/workflows/fork-wolf-release.yml` | The release and the rehearsal |
| `terminal/tests/terminal/test_fork_train_policy.py`, `test_fork_wolf_release.py`, `test_fork_wolf_e2e.py` | The tests |

`bake --train wolf` writes into the build's checkout, never into the repository:

- the Wolf address in place of `releases/latest/download`, and the channel `wolf` in place of `stable`;
- the trusted keys: upstream's and Wolf's;
- the policy file;
- one line in each file of `train_policy.HOOK_SITES`, which calls `train_policy.hook(...)`. The line goes at the
  end of the file, or right before its `if __name__ == "__main__":` line. These are upstream's files, 15 today, and
  the line is the only change to each:
  - in `strata_control/`: `retired.py`, `models.py`, `model_scan.py`, `netpolicy.py`, `hy4_gguf.py`;
  - in `strata_cli/`: `handover.py`, `drafting_cmd.py`, `tier_update_cmd.py`, `route_move_cmd.py`,
    `launch/custom.py`;
  - `setup.py`, `serve/server.py`, `tools/strata_mcp.py`, `tools/quantscope.py`, `tools/strata_inspect.py`;
- the data switches: Qwen4 and Ling marked not released with no sources, Hy4 with no sources, NemoChonk on Hugging
  Face only;
- the package's data files: every file of `terminal/data` needs a ruling in `wolf.json`, to keep it, remove it or
  switch it. The Qwen-derived files are removed (`experimental-speed-projection/`, the `expert-profile*.bin` and
  `draft_vocab*.bin` files, `qwen4_strp_ranks.bin`). A file with no ruling stops the bake;
- the example commands and option rows of `docs/TERMINAL_LAUNCH.md` that named other models, and the example in
  `strata install --help`, rewritten for the train's models (`package.replace` in `wolf.json`: each old text must
  be in its file exactly once, and a Python file must still compile afterwards);
- the releases page a Terminal names (`RELEASES_URL` in `strata_control/engine_component.py`): the Wolf release's
  own page, not the repository's whole list, where the other train's installers come first.

The bake reads every place it edits first, and stops without writing when one has changed. A bake of a checkout
that is already baked is an error.

### After an upstream sync

What stops by itself, so no release is published:

- a function or a literal that a hook or the bake depends on was renamed or moved: the bake or the self-test fails;
- a new file in `terminal/data` with no ruling: the bake stops;
- a guide line the bake rewrites was reworded, or a new `--family` command for another model appeared in a shipped
  guide: the bake stops;
- the line that names the releases page moved, or a second one appeared: the bake stops;
- a new reader of the feed that names no channel, in a file the bake touches: the bake stops.

What needs a person:

- **A new family.** It is not offered until it is in the policy file, so nothing leaks. Somebody has to rule on it.
- **A new way to fetch or start a model** that goes around the hooked functions. The scan for direct connections
  and the tests catch the usual forms, not every one. Read the sync's diff for new download and start paths.
- **New words.** A new help text or guide line that names another model is not caught.

After each sync: run the three test files, then a rehearsal, and read the rehearsal's release notes.

### Adding or removing a family

1. Check the lineage of every file the family downloads: the model, its drafter, its picture reader, its tokenizer.
2. Add the family to `wolf.policy.json` (id, shape, engine programs, the repositories it downloads from) and its
   shape to `wolf.json`.
3. Run the three test files, then a rehearsal.
4. Record the owner's decision in the table above.

## What was checked, and what was not

Checked on an M2 MacBook (macOS arm64, Python 3.15.2) on 2026-12-20, in a scratch copy with the network blocked:

- The three test files pass: 95 tests of the policy, 129 of the release tool and the workflow, 30 end to end. With
  the repository's workflow, acquisition, debugger, key and config checks beside them the run was 295 passed and 2
  skipped (the two skips are upstream's on a Mac).
- Inside those tests: a real `bake --train wolf` of a copy of the tree with a throwaway key; the self-test in that
  copy and again inside a packed Control archive; `carry`, `build-feed --channel wolf`, `verify-feed`, the audit and
  the notes on upstream's saved v0.2.35 feed; and the real `setup.py`, `strata.py`, `serve/server.py` on the
  scripted engine and the MCP server, started as programs in the baked copy.
- The publishing steps of the workflow, run as shell text against a stand-in for `gh`.
- A bake without `--train` gives the same bytes as before this change (compared with the tool of the commit before).
- The Wolf Python files compile under Python 3.9.
- Small deliberate breaks of the guards were tried in scratch copies. Each one was noticed by a test.

Checked on GitHub on 2026-12-20:

- **One rehearsal passed**, on Linux x86_64 with Python 3.12, from a branch `wolf-release/...`. It ran the three
  test files, baked the checkout, ran the self-test, built a real Terminal package (94 MB) and smoke-tested it,
  packed it, fetched upstream's live v0.2.35 feed, carried the two engine shapes, signed with a throwaway key,
  passed the audit, and the packed Terminal accepted the feed.
- The repository's own checks ran the three test files on Linux and on Windows. The first run found three faults,
  now fixed: the policy module named a model host in its self-test, which an upstream test forbids for a module
  the running Terminal loads; and two tests did not hold on Windows.

Not checked yet:

- No Wolf release has been published. A rehearsal does not reach the publishing steps, so the first release is
  their first real run. Watch it.
- The macOS build of the workflow has not run. A rehearsal builds for Linux unless it is asked for the Mac.
- No Wolf Terminal has been installed or used on a real machine, on Linux or on a Mac.
- The carried Mac engines for the two shapes are upstream's packages; the fork has not run them.
- No model has been downloaded or served by a Wolf Terminal.
- The environment's tag rule and the secret are settings of the repository. Nothing here can test them.
