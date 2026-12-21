"""kingdonb fork: the Wolf release train, end to end, as the release workflow runs it (.github/workflows/fork-wolf-release.yml).

The other two files test the halves: test_fork_train_policy.py the policy module with hook lines of its own, test_fork_wolf_release.py the release
tool and the workflow's steps. Here the two meet. One plain copy of the files a Terminal is packed from is baked by the real command
line (`python tools/fork/fork_release.py bake COPY --train wolf --pub FILE`, the copy's own tool, a throwaway key), and everything after that is
asked of the baked copy from child processes, because a baked file changes the modules of the process that loads it:

* the release gate, `python -m strata_control.train_policy --selftest --expect wolf`, on an interpreter with no installed packages (the build
  box runs it before anything is installed), and once more inside the packed Control archive, as the build job's last lines run it;
* what a Wolf Terminal offers, refuses and fetches: the catalog, the names, the run configs, the download guard, the hand-over, and
  Inkling-2-Mini's DFlash 2 drafter (fetched and asked for under the Wolf policy; neither once its two repositories are taken out of the policy);
* the copy's programs, started as a person or an assistant starts them: `strata drafting`, `strata launch --plan` with a left-over build of
  another model, `setup.py --inspect` and the two tools that fetch by themselves, and what the MCP server tells an assistant;
* what the bake wrote: the rolling address, the keys, the channel, the policy file, the hook lines, the package data, the launch guide's
  commands, the example of `strata install --help`, and nothing else;
* a release: an upstream-like feed signed with a second throwaway key, `carry --train wolf`, the baked copy laid out as
  tools/packaging/package_terminal.py lays a Terminal out and packed as the feed's Control package, `feed_tool.py build-feed --channel wolf`,
  the audit (which also refuses the same Terminal with a hook line missing); then the baked copy's own feed code accepts that feed and refuses
  a "stable" one, and the tree's own feed code refuses the Wolf feed;
* the two things tools/packaging/smoke_terminal.py asks of a packed Terminal that the policy touches: a server on the scripted engine, and a
  setup that names no model (on a Mac, and on a PC).

And the other direction: a second copy baked WITHOUT --train is the mbp.rtx bake it always was (no hook line, no policy file, the mbp.rtx key,
the releases/latest address, every changed file changed by the owner/repository replace alone).

No test opens a connection: addresses are judged as text by the guard, and the one server started here is the scripted engine on 127.0.0.1."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]              # terminal/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO / "tools" / "fork"))
sys.path.insert(0, str(REPO / "tools" / "packaging"))

import fork_release as fr  # noqa: E402
import package_terminal  # noqa: E402
from strata_control import signing  # noqa: E402
from strata_control import train_policy as tree_policy  # noqa: E402  (the tree has no policy file: only the table of hook places and the line are read)

UPSTREAM_KEY = "5d1bc23abbeffd0d"
MBP_RTX_KEY = "e52bcd0bc55781a9"
ROLLING = "https://github.com/kingdonb/Strata/releases/download/wolf"
ROLLING_PAGE = "https://github.com/kingdonb/Strata/releases/tag/wolf"
LATEST = "https://github.com/kingdonb/Strata/releases/latest/download"
INKLING, NEMOCHONK = "inkling-2-mini", "nemochonk"
#: where Inkling-2-Mini's DFlash 2 drafter comes from: upstream's re-quantised copy, and the original of Inco AI, Inc. The Wolf policy lists both
DRAFTER_REPOS = ("strata-engine/Inkling-2-Mini-DFlash2", "incoai/Inkling-2-Mini-DFlash2")
UPSTREAM_TAG, UPSTREAM_SEQUENCE, N = "v9.9.9", 160, 7
MARK = "@@wolf-e2e@@"
#: the files a Control package and the installers are made from, and the tools that bake them: what a copy needs
COPIED_FOLDERS = ("terminal/strata_cli", "terminal/strata_control", "terminal/serve", "terminal/tools", "terminal/data", "terminal/bench/prompts/standard-v1",
                  "tools/fork")
COPIED_FILES = ("terminal/setup.py", "terminal/strata.py", "terminal/ref/load.py", "terminal/requirements.txt", "terminal/requirements-monitor.txt",
                "docs/TERMINAL_LAUNCH.md", "docs/MANAGEMENT_PROTOCOL.md", "tools/packaging/install.sh", "tools/packaging/install.ps1",
                "tools/packaging/fork/feed-key.pub.json")
#: the names of the models the train leaves out, as people write them: no text a Wolf Terminal gives an assistant holds one (the policy's own
#: "not_named" list is added to these)
LEFT_OUT_NAMES = ("Qwen", "Hy4", "HY-4", "Hunyuan", "DeepSeek", "Ornith")
#: what a setup that names no model is told, and what every refusal ends with
NAME_THE_MODEL = ("name the model to set up: --family and --model. The Wolf release of Strata offers only Inkling-2-Mini (Thinking Machines) and "
                  "NemoChonk-Nano-95B-A7B (Mistral AI)")
ONLY = "It offers only Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA)."


def make_copy(dst: Path) -> Path:
    """A plain copy (no git folder), so the bake runs as it does in a clean checkout, without --force."""
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "test_*.py", "tests")
    for rel in COPIED_FOLDERS:
        shutil.copytree(REPO / rel, dst / rel, ignore=skip)
    for rel in COPIED_FILES:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, dst / rel)
    return dst


def snapshot(tree: Path) -> dict:
    return {p.relative_to(tree).as_posix(): p.read_bytes() for p in sorted(tree.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def child_env(**extra: str) -> dict:
    """The environment of a child: no STRATA_* of the developer's (a mirror, extra trusted keys), no bytecode written into the copy, and no git
    repository above the temp folder mistaken for the copy's own."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", GIT_CEILING_DIRECTORIES=str(Path(tempfile.gettempdir()).resolve()))
    env.update(extra)
    return env


def run(*args, cwd: Path, timeout: int = 600, stdin: str | None = None, **env: str) -> subprocess.CompletedProcess:
    """One child on this interpreter. It has no keyboard: its input is `stdin` when that is given, and nothing otherwise."""
    feed = {"stdin": subprocess.DEVNULL} if stdin is None else {"input": stdin}
    return subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env=child_env(**env), capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, **feed)


def private(home, **more: str) -> dict:
    """The environment of a child that may write a setting or reach for a host, as tools/packaging/smoke_terminal.py gives it: a home of its own
    (Windows and Linux keep a user's settings.json under APPDATA and XDG_CONFIG_HOME, so those too) and a dead proxy, so that a stop that is
    ever lost reaches no host."""
    home, dead = Path(home), "http://127.0.0.1:9"
    env = dict(HOME=str(home), USERPROFILE=str(home), APPDATA=str(home / "AppData" / "Roaming"), LOCALAPPDATA=str(home / "AppData" / "Local"),
               XDG_CONFIG_HOME=str(home / ".config"), XDG_STATE_HOME=str(home / ".local" / "state"), XDG_DATA_HOME=str(home / ".local" / "share"),
               HTTP_PROXY=dead, HTTPS_PROXY=dead, NO_PROXY="127.0.0.1,localhost")
    if os.name != "nt":                                                              # (Windows reads these names in any letter case)
        env.update(http_proxy=dead, https_proxy=dead, no_proxy="127.0.0.1,localhost")
    env.update(more)
    return env


def line_end(data: bytes) -> bytes:
    """How the lines of this file end. A Windows checkout has CRLF, and the bake writes its line the way the file's own lines end."""
    return b"\r\n" if b"\r\n" in data else b"\n"


def stage(tree: Path, dst: Path) -> Path:
    """The Terminal of `tree` laid out in `dst` the way tools/packaging/package_terminal.py lays it out before it is packed, by that file's own
    tables and its own reading of the imports: the payload, the tools the Terminal and the installer need, the installer's files and the package
    data. Left out: the bundled interpreter, the wheels and the engine's tools (metal/tools, third_party); nothing here reads them."""
    pt, terminal = package_terminal, tree / "terminal"
    tools = pt.local_imports(terminal, tuple(sorted(set(pt.INSTALLER_TOOLS) | set(pt.INSTALLER_SCRIPTS) | set(pt.setup_tool_imports(terminal)))))
    items = [*pt.PAYLOAD, *(f"tools/{name}" for name in pt.TOOLS_SUBSET), *pt.INSTALLER_FILES, *(f"tools/{name}.py" for name in tools), pt.INSTALLER_DATA]
    for item in dict.fromkeys(items):
        src = (tree if item.startswith("docs/") else terminal) / item
        if not src.exists():
            raise AssertionError(f"{item} goes into a Control package (tools/packaging/package_terminal.py) and is not in the copy: add it to COPIED_FOLDERS or COPIED_FILES")
        (dst / item).parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst / item, ignore=pt.ignore, dirs_exist_ok=True)
        else:
            shutil.copyfile(src, dst / item)
    (dst / "VERSION").write_text("0.9.9\n", encoding="utf-8")
    return dst


def unpack(archive: Path, dst: Path) -> Path:
    """The files of a Control archive that was packed here, written under `dst`."""
    with tarfile.open(archive) as tar:
        for member in tar:
            if member.isfile():
                target = dst / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
    return dst


def policy_without_drafter(policy: dict) -> dict:
    """This policy with the drafter's two repositories taken out of Inkling-2-Mini's "repos": the one change that turns the drafter off. (That the
    policy lists both to begin with is checked by the test that reads the two answers.)"""
    family = next(f for f in policy["families"] if f["id"] == INKLING)
    return {**policy, "families": [{**f, "repos": [r for r in f["repos"] if r not in DRAFTER_REPOS]} if f is family else f for f in policy["families"]]}


def write_key(folder: Path, key: dict) -> tuple[Path, Path]:
    """feed-key.json and feed-key.pub.json, as `feed_tool.py keygen` writes them."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "feed-key.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    (folder / "feed-key.pub.json").write_text(json.dumps({"keys": [signing.public_part(key)]}, indent=1) + "\n", encoding="utf-8")
    return folder / "feed-key.json", folder / "feed-key.pub.json"


# ------------------------------------------------------------------------------------------ an upstream-like feed (names as in upstream's 0.2.35 feed)

def engine_entry(shape: str, program: str, platform: str, backend: str, variant: str, version: str, absolute: bool) -> dict:
    name = f"{program}-{version}-{platform}-{backend}{'-' + variant if variant else ''}.tar.gz"
    entry = {"version": version, "platform": platform, "backend": backend, "variant": variant, "archs": ["apple-gpu" if backend == "metal" else "sm_86"],
             "min_driver": {}, "min_runtime": None, "build_id": f"stub-{version}", "format": "tar.gz",
             "url": ("https://github.com/Niko1221/Strata/releases/download/v9.9.8/" if absolute else "") + name, "size": 1000,
             "sha256": hashlib.sha256(name.encode()).hexdigest(), "manifest_sha256": hashlib.sha256((name + " manifest").encode()).hexdigest(),
             "installed_bytes": 2000, "notes": ""}
    if shape:
        entry["shape"] = shape
    return entry


SYSTEMS = (("linux-x86_64", "cuda", "cuda13"), ("linux-x86_64", "hip", "rx7900"), ("macos-arm64", "metal", ""), ("windows-x86_64", "cuda", "cuda13"))


def upstream_document() -> dict:
    """Every member upstream's feed has: the main engine, two Qwen drafters, the frozen DeepSeek member, a model list, its own Control, and five
    shapes on three systems. The carried engines of an earlier release have whole addresses, this release's own are file names, as upstream writes."""
    shapes = [engine_entry(shape, program, *system, "0.9.9", absolute=shape != "nemochonk")
              for shape, program in (("inkling2", "strata-inkling"), ("nemochonk", "strata-nemochonk"), ("hy4", "strata-hy4"), ("ling32", "strata-ling32"),
                                     ("q4_lite", "strata-q4-lite")) for system in SYSTEMS]
    control = {"version": "0.9.9", "packages": [{"platform": p, "format": "tar.gz", "url": f"strata-control-0.9.9-{p}.tar.gz", "size": 5, "installed_bytes": 9,
                                                 "sha256": hashlib.sha256(p.encode()).hexdigest(), "entry": "strata.py"} for p in ("linux-x86_64", "macos-arm64")]}
    return {"schema_version": 1, "feed": "strata-updates", "channel": "stable", "sequence": UPSTREAM_SEQUENCE, "generated_at": "2026-12-01T00:00:00Z", "expires_at": None,
            "engine": {"packages": [engine_entry("", "strata-engine", *system, "0.9.8", absolute=True) for system in SYSTEMS]},
            "drafters": {"packages": [{"name": f"qwen3.8-flash-next-dflash2.{n}.bin", "version": "1", "url": f"qwen3.8-flash-next-dflash2.{n}.bin", "size": 10,
                                       "sha256": hashlib.sha256(str(n).encode()).hexdigest(), "backends": ["cuda"]} for n in (1, 2)]},
            "shape_engines": {"packages": shapes}, "control": control,
            "dsv41": {"packages": [engine_entry("", "strata-dsv41", "linux-x86_64", "cuda", "cuda13", "0.1.50", absolute=True)]}}


# ------------------------------------------------------------------------------------------ what the children ask of a copy

CHILD_HEAD = r'''
import base64, contextlib, dataclasses, json, sys, tempfile, urllib.error, urllib.request
from pathlib import Path
root, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(root))
def result(data):
    sys.stdout.write("\n''' + MARK + r'''" + json.dumps(data, default=str) + "\n")
'''

#: the Terminal's own answers: the catalog and the recommendation, names, run configs, the download guard, the hand-over
TERMINAL = CHILD_HEAD + r'''
from strata_control import inkling_family, netpolicy, retired, train_policy as tp, transfer
from strata_cli import handover, update_cmd
from strata_cli.launch import catalog as C
out = {"policy": tp.name(), "recommend": {}}
with contextlib.redirect_stdout(sys.stderr):                       # setup.py and the catalog print while they load
    cat = C.Catalog(src=root, root=work / "install", hardware=dict(tp.SELFTEST_COMPUTERS[0][1]))
    strata = cat.strata
    setup = strata.setup_module()
    mcp = sys.modules[type(strata).__module__]
    out["families"] = sorted(strata.tables()[1])
    out["sizes"] = {f: [str(s) for s in strata.sizes_of(strata.tables()[0], f)] for f in out["families"]}
    out["instructions"] = mcp.INSTRUCTIONS
    out["tables"] = {f"{m.__name__.rsplit('.', 1)[-1]}.{k}": sorted(v) for m in (setup, mcp) for k, v in vars(m).items() if k.endswith("FAMILIES") and isinstance(v, dict)}
    for label, hw in tp.SELFTEST_COMPUTERS:
        hw = dict(hw, disk_free_gb=500.0)
        rec, launch = strata.recommend(hw), cat.recommendation(hw)
        out["recommend"][label] = {"family": rec.get("family"), "model": rec.get("model"), "why": rec.get("why"), "launch": launch.get("family"),
                                   "listed": sorted({str(f.get("family")) for f in strata.model_table(hw)}), "rows": sorted({str(r.family) for r in cat.rows(hw)})}
    tools = mcp.Tools(strata)
    out["install_plan"] = {}
    for family, model in (("qwen", "Q2_0"), (None, "Q2_0")):
        try:
            tools.install_plan(family, model, None, None, None, None, None, None, None, None, None)
            out["install_plan"][f"{family} {model}"] = "planned"
        except mcp.ToolError as exc:
            out["install_plan"][f"{family} {model}"] = str(exc)

out["names"] = {word: bool(retired.is_name(word)) for word in ("qwen", "qwen36", "ornith", "hy4-flash", "ling-3.2-air", "deepseek41", "qwen4-35b-a3b", "inkling-2-mini", "nemochonk")}
out["saved"] = {fam: bool(retired.is_name("Q2_0", fam)) for fam in ("qwen", "inkling-2-mini", "nemochonk")}
out["not_offered"] = retired.NOT_OFFERED
configs = {"qwen": {"exe": str(root / "engine" / "strata"), "model_name": "qwen3.8-flash-next-q2_0", "args": ["--pack", "/models/q2_0.pack"]},
           "qwen, as a component": {"exe": "component:strata-engine", "model_name": "qwen3.6-35b-a3b"},
           "hy4": {"arch": "hy4_flash", "exe": "component:strata-hy4"},
           "inkling": {"arch": "inkling2_loop", "exe": "component:strata-inkling", "model_name": "inkling-2-mini-sq-15", "args": ["--native", "/models/Inkling-2-Mini-SQ-15.strata"]},
           "nemochonk": {"arch": "nemochonk", "exe": "component:strata-nemochonk", "model_name": "nemochonk-ultra"},
           "nemochonk, the Mac's": {"arch": "nemochonk", "exe": str(root / "engine" / "strata-nemochonk-metal")}}
out["configs"] = {}
for name, cfg in configs.items():
    path = work / f"strata-config-{len(out['configs'])}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    why = retired.config_reason(cfg)
    out["configs"][name] = {"reason": why, "file": retired.config_file_reason(path), "said": retired.refusal(cfg, retired.title(cfg, path)) if why else None}

# the guard is in every opener the Terminal builds; each address is put to it as the opener would, and nothing is sent
openers = [netpolicy.build_opener(), transfer._opener]
guards = [[h for h in o.handlers if type(h).__name__ == "TrainGuard"] for o in openers]
out["guards"] = [len(g) for g in guards]
def judged(url):
    try:
        guards[0][0].https_request(urllib.request.Request(url))
    except urllib.error.URLError as exc:
        return str(exc)
    return None
ink = [u for name in (inkling_family.DFLASH2_FILE,) for source in inkling_family.sources_for(name) for u in inkling_family.urls_for(name, source)]
out["drafter_urls"] = {u: judged(u) for u in ink}
out["urls"] = {u: judged(u) for u in json.loads(sys.argv[3])}
out["default_feed"] = update_cmd.DEFAULT_FEED
out["default_feed_judged"] = judged(update_cmd.DEFAULT_FEED)

# a newer Control in the components folder: of no train (an mbp.rtx or upstream one), of another train, of this train
base = work / "components"
folder = base / "control" / "999.0.0"
(folder / "strata_control").mkdir(parents=True)
python = handover.bundled_python(folder)
python.parent.mkdir(parents=True, exist_ok=True)
python.write_text("", encoding="utf-8")
(folder / "strata.py").write_text("", encoding="utf-8")
(folder / "VERSION").write_text("999.0.0\n", encoding="utf-8")
(base / "control" / "active.json").write_text(json.dumps({"folder": "999.0.0", "version": "999.0.0"}), encoding="utf-8")
out["handover"] = {}
for label, policy in (("no policy", None), ("another train", {"train": "mbp-rtx"}), ("this train", {"train": "wolf"})):
    if policy is not None:
        (folder / "strata_control" / "train_policy.json").write_text(json.dumps(policy), encoding="utf-8")
    out["handover"][label] = handover.find_target("0.1.0", {}, base)[0] is not None
out["applied"] = tp.applied()
result(out)
'''

#: Inkling-2-Mini's DFlash 2 drafter in the baked copy: what the guard says of each address it comes from, setup's own fetch with its downloader
#: replaced by a note of the call (nothing is sent), and whether `strata drafting` reports the file as missing beside a model that has none
DRAFTER = CHILD_HEAD + r'''
import argparse
from strata_control import inkling_family, netpolicy, train_policy as tp
from strata_cli import drafting_cmd
from strata_cli.launch import catalog as C
with contextlib.redirect_stdout(sys.stderr):
    setup = C.Catalog(src=root, root=work / "install", hardware={"ram_gb": 32.0, "gpus": []}).strata.setup_module()
guard = next(h for h in netpolicy.build_opener().handlers if type(h).__name__ == "TrainGuard")
def judged(url):
    try:
        guard.https_request(urllib.request.Request(url))
    except urllib.error.URLError as exc:
        return str(exc)
    return None
name = inkling_family.DFLASH2_FILE
urls = [u for source in inkling_family.sources_for(name) for u in inkling_family.urls_for(name, source)]
fetched = []
def inkling_fetch(a, name, folder, own):
    fetched.append(name)
    return Path(folder) / name
setup.inkling_fetch = inkling_fetch
folder = work / "models" / "inkling-2-mini"
folder.mkdir(parents=True)
config = work / "strata-inkling-2-mini-sq-15.json"
config.write_text(json.dumps({"arch": "inkling2_loop", "exe": "component:strata-inkling", "args": ["--native", str(folder / "Inkling-2-Mini-SQ-15.strata")]}), encoding="utf-8")
with contextlib.redirect_stdout(sys.stderr):
    got = setup.inkling_fetch_dflash2(argparse.Namespace(gguf_dir=None), folder, False)
missing = drafting_cmd._inkling_missing_drafter(argparse.Namespace(config=str(config), mode=None))
result({"policy": tp.name(), "allowed": tp.inkling_drafter_allowed(), "urls": {u: judged(u) for u in urls}, "fetched": fetched,
        "returned": None if got is None else Path(got).name, "asks": missing is not None,
        "others": {u: judged(u) for u in json.loads(sys.argv[3])}})
'''

#: the copy's own feed code on a signed feed: the keys of its update_keys.json (plus one more when argv[4] names a public key file), and the
#: channel its updater asks for
FEED = CHILD_HEAD + r'''
from strata_control import feed as feedmod, signing, updater
channel = next(f.default for f in dataclasses.fields(updater.Context) if f.name == "channel")
trusted = dict(signing.load_trusted_keys(environ={}))
out = {"channel": channel, "builtin": sorted(trusted), "feeds": {}}
if len(sys.argv) > 4:
    for entry in json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))["keys"]:
        key_id, public = signing.parse_public(entry)
        trusted[key_id] = public
out["trusted"] = sorted(trusted)
for folder in json.loads(sys.argv[3]):
    payload, sig = (Path(folder) / "strata-feed.json").read_bytes(), (Path(folder) / "strata-feed.json.sig").read_bytes()
    try:
        loaded = feedmod.verify_and_parse(payload, sig, source=folder, trusted=trusted, channel=channel)
        out["feeds"][folder] = {"ok": True, "key_id": loaded.key_id, "sequence": loaded.sequence, "channel": loaded.channel, "engines": len(loaded.engine),
                                "drafters": len(loaded.drafters), "models": len(loaded.models), "shapes": sorted({p.shape for p in loaded.shape_engines}),
                                "control": sorted(p.platform for p in loaded.control)}
    except feedmod.FeedError as exc:
        out["feeds"][folder] = {"ok": False, "why": str(exc)}
result(out)
'''


@unittest.skipIf((ROOT / "strata_control" / "train_policy.json").exists(), "this checkout is baked: these tests bake a copy of a tree that is not")
class WolfEndToEnd(unittest.TestCase):
    """Two copies, made and baked once: `wolf` with --train wolf, `plain` without. Every child runs once, in setUpClass."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="strata-wolf-e2e-")).resolve()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        cls.train = fr.load_train("wolf")
        cls.key, cls.upstream_key = signing.generate_key(), signing.generate_key()
        cls.key_file, cls.pub = write_key(cls.tmp / "wolf-key", cls.key)
        _, cls.upstream_pub = write_key(cls.tmp / "upstream-key", cls.upstream_key)

        # ---- the two copies and the two bakes, by the command line of the copy's own tool
        cls.pristine = snapshot(make_copy(cls.tmp / "pristine"))
        cls.wolf, cls.plain = make_copy(cls.tmp / "wolf"), make_copy(cls.tmp / "plain")
        cls.bake = run("tools/fork/fork_release.py", "bake", cls.wolf, "--train", "wolf", "--pub", cls.pub, cwd=cls.wolf)
        cls.plain_bake = run("tools/fork/fork_release.py", "bake", cls.plain, cwd=cls.plain)
        if cls.bake.returncode or cls.plain_bake.returncode:
            raise AssertionError(f"a bake stopped:\n{cls.bake.stdout}{cls.bake.stderr}\n{cls.plain_bake.stdout}{cls.plain_bake.stderr}")
        cls.baked, cls.plain_baked = snapshot(cls.wolf), snapshot(cls.plain)

        # ---- the release gate, on an interpreter without installed packages (-S), and the same gate where there is no policy
        cls.gate = run("-S", "-m", "strata_control.train_policy", "--selftest", "--expect", "wolf", cwd=cls.wolf / "terminal")
        cls.plain_gates = [run("-m", "strata_control.train_policy", "--selftest", "--expect", expect, cwd=cls.plain / "terminal") for expect in ("none", "wolf")]

        # ---- what the Terminal answers
        cls.terminal = cls.ask(TERMINAL, cls.wolf, json.dumps(cls.addresses()))

        # ---- Inkling's drafter: under the policy the bake wrote, and under the same policy without the drafter's two repositories (the file is put back)
        others = json.dumps([url for url, allowed in cls.addresses().items() if not allowed])
        policy_file = cls.wolf / fr.POLICY_FILE
        cls.drafter = cls.ask(DRAFTER, cls.wolf, others)
        kept = policy_file.read_bytes()
        try:
            policy_file.write_text(json.dumps(policy_without_drafter(json.loads(kept))), encoding="utf-8")
            cls.no_drafter = cls.ask(DRAFTER, cls.wolf, others)
            cls.no_drafter_gate = run("-S", "-m", "strata_control.train_policy", "--selftest", "--expect", "wolf", cwd=cls.wolf / "terminal")
        finally:
            policy_file.write_bytes(kept)

        # ---- a release, as the publish job makes it: the tree's own (unbaked) tools, the baked copy's Terminal as the Control package
        up = cls.tmp / "up"
        up.mkdir()
        payload = (json.dumps(upstream_document(), indent=1, sort_keys=True) + "\n").encode("utf-8")
        (up / "strata-feed.json").write_bytes(payload)
        (up / "strata-feed.json.sig").write_text(json.dumps(signing.sign_bytes(cls.upstream_key, payload)) + "\n", encoding="utf-8")
        cls.up_feed = up / "strata-feed.json"
        cls.carried = fr.carry(cls.up_feed, up / "strata-feed.json.sig", UPSTREAM_TAG, cls.tmp / "carry", train=cls.train,
                               trusted={cls.upstream_key["key_id"]: base64.b64decode(cls.upstream_key["public"])})
        cls.packed = stage(cls.wolf, cls.tmp / "unpacked" / "strata-terminal")      # the baked copy, laid out as a Terminal is before it is packed
        cls.steps = []
        tool, feed_tool = REPO / "tools" / "fork" / "fork_release.py", REPO / "tools" / "packaging" / "feed_tool.py"
        cls.sequence = int(cls.step(tool, "sequence", "--train", "wolf", "--upstream-feed", cls.up_feed, "-n", N).stdout.strip())
        control = cls.pack(cls.packed, "build")
        cls.release = cls.lay_out(control, cls.tmp / "release")
        cls.verify = cls.step(feed_tool, "verify-feed", cls.release, "--pub", cls.pub)
        cls.audit = run(tool, "audit", cls.release, "--train", "wolf", "--pub", cls.pub, "--upstream-feed", cls.up_feed, "-n", N, cwd=REPO)
        cls.notes = cls.step(tool, "notes", "--train", "wolf", "--tag", f"v{fr.product_version(REPO)}-wolf.{N}", "--release", cls.release, "--upstream-feed", cls.up_feed)

        # the gate once more, where the build job runs it last: inside the Control archive that was packed, unpacked into a folder of its own
        cls.gate_folder = unpack(cls.release / "strata-control-0.9.9-linux-x86_64.tar.gz", cls.tmp / "gate")
        cls.gate_files = snapshot(cls.gate_folder)
        cls.packed_gate = run("-S", "-m", "strata_control.train_policy", "--selftest", "--expect", "wolf", cwd=cls.gate_folder)

        # the same Terminal with the hook line taken out of two of its files (one that ends with the line, one that has it before its last lines):
        # what the gate says inside it, and what the audit says of a release that carries it
        unhooked = cls.tmp / "unhooked" / "strata-terminal"
        shutil.copytree(cls.packed, unhooked)
        for rel in cls.UNHOOKED:
            site = next(s for s in tree_policy.HOOK_SITES if s["file"] == "terminal/" + rel)
            if not (unhooked / rel).is_file():
                continue                                                             # packaging left the file out: the tests of the whole package say so
            data = (unhooked / rel).read_bytes()
            line = tree_policy.hook_line(site["hook"]).encode() + line_end(data)
            assert data.count(line) == 1, rel
            (unhooked / rel).write_bytes(data.replace(line, b""))
        cls.unhooked_gate = run("-S", "-m", "strata_control.train_policy", "--selftest", "--expect", "wolf", cwd=unhooked)
        cls.unhooked_release = cls.lay_out(cls.pack(unhooked, "unhooked-build"), cls.tmp / "unhooked-release")
        cls.unhooked_audit = run(tool, "audit", cls.unhooked_release, "--train", "wolf", "--pub", cls.pub, "--upstream-feed", cls.up_feed, "-n", N, cwd=REPO)

        # the same feed on the "stable" channel, signed with the same key: what only the channel can tell apart
        cls.stable = cls.tmp / "stable"
        cls.step(feed_tool, "build-feed", "--out", cls.stable, "--key", cls.key_file, "--channel", "stable", "--sequence", cls.sequence,
                 "--shapes", cls.tmp / "carry" / "shapes", "--control", control, "--no-dsv41-carry")
        feeds = json.dumps([str(cls.release), str(cls.stable)])
        cls.wolf_reads = cls.ask(FEED, cls.wolf, feeds)                         # the baked copy, with the keys baked into it
        cls.tree_reads = cls.ask(FEED, REPO, feeds)                             # the tree: upstream's keys
        cls.tree_reads_with_key = cls.ask(FEED, REPO, feeds, cls.pub)           # the tree, had it trusted the Wolf key: the channel alone
        cls.plain_reads_with_key = cls.ask(FEED, cls.plain, feeds, cls.pub)     # an mbp.rtx Terminal, had it trusted the Wolf key

    #: two hooked files of a packed Terminal, by their place in it: the first ends with its hook line, the second has it before its last lines
    UNHOOKED = ("strata_cli/drafting_cmd.py", "tools/quantscope.py")

    @classmethod
    def pack(cls, folder: Path, name: str) -> Path:
        """`folder` packed as the feed's Control package for both systems of the train, as the build job packs it (feed_tool.py pack-control)."""
        control = cls.tmp / name / "control"
        control.mkdir(parents=True)
        for platform in ("linux-x86_64", "macos-arm64"):
            cls.step(REPO / "tools" / "packaging" / "feed_tool.py", "pack-control", folder, "--version", "0.9.9", "--platform", platform, "--out", control, "--url-prefix=")
        return control

    @classmethod
    def lay_out(cls, control: Path, release: Path) -> Path:
        """The folder the publish job uploads: the feed with the carried engines and these Control packages, signed with the train's key, the
        archives and the baked installers."""
        cls.step(REPO / "tools" / "packaging" / "feed_tool.py", "build-feed", "--out", release, "--key", cls.key_file, "--channel", "wolf", "--sequence", cls.sequence,
                 "--shapes", cls.tmp / "carry" / "shapes", "--control", control, "--no-dsv41-carry")
        for archive in control.glob("strata-control-*.tar.gz"):
            shutil.copyfile(archive, release / archive.name)
        for installer in ("install.sh", "install.ps1"):
            shutil.copyfile(cls.wolf / "tools" / "packaging" / installer, release / installer)
        return release

    @classmethod
    def step(cls, *args) -> subprocess.CompletedProcess:
        done = run(*args, cwd=REPO)
        if done.returncode:
            raise AssertionError(f"{' '.join(map(str, args))} ended with {done.returncode}:\n{done.stdout[-2000:]}\n{done.stderr[-3000:]}")
        cls.steps.append(done)
        return done

    @classmethod
    def ask(cls, script: str, tree: Path, *args) -> dict:
        """Run one child script on the terminal/ of `tree` and return what it handed to result()."""
        path = cls.tmp / "child.py"
        path.write_text(script, encoding="utf-8")
        done = run(path, tree / "terminal", tempfile.mkdtemp(dir=cls.tmp), *args, cwd=tree / "terminal")
        line = next((l for l in done.stdout.splitlines() if l.startswith(MARK)), None)
        if done.returncode != 0 or line is None:
            raise AssertionError(f"the child process ended with {done.returncode}:\n{done.stderr[-4000:]}\n{done.stdout[-1000:]}")
        return json.loads(line[len(MARK):])

    @classmethod
    def addresses(cls) -> dict:
        """Real addresses of both kinds, from the tree's own tables: {address: True when a Wolf Terminal may fetch it}."""
        from strata_control import inkling_family, nemochonk_family
        sources = json.loads((ROOT / "data" / "nemochonk-sources.json").read_text(encoding="utf-8"))["sources"]
        mirrors = [str(s["base"]) for s in sources if "modelscope" in str(s.get("base"))]
        assert mirrors, "upstream's nemochonk-sources.json no longer names a ModelScope mirror: this test's refused address is gone"
        release = "https://github.com/Niko1221/Strata/releases/download/v0.2.35/"
        return {
            f"https://huggingface.co/{inkling_family.STRATA_REPO}/resolve/{inkling_family.STRATA_PACK_COMMIT}/Inkling-2-Mini-SQ-15.strata": True,
            f"https://huggingface.co/{nemochonk_family.HF_REPO}/resolve/main/NemoChonk-Nano-95B-A7B-Ultra.strata": True,
            f"https://huggingface.co/api/models/{nemochonk_family.HF_REPO}/tree/main": True,
            ROLLING + "/strata-feed.json": True, ROLLING + "/strata-feed.json.sig": True, ROLLING + "/install-manifest.txt": True,
            ROLLING + "/strata-control-0.1.85-linux-x86_64.tar.gz": True,
            inkling_family.DFLASH2_URL: True,                                         # Inkling's DFlash 2 drafter: the original of Inco AI ...
            f"https://huggingface.co/{inkling_family.DFLASH2_REPO}/resolve/{inkling_family.DFLASH2_OWN_COMMIT}/{inkling_family.DFLASH2_Q_FILE}": True,     # ... and upstream's copy
            release + "strata-inkling-0.1.83-linux-x86_64-cuda-cuda13.tar.gz": True,
            release + "strata-nemochonk-0.1.85-macos-arm64-metal.tar.gz": True,
            "http://127.0.0.1:8080/v1/models": True,
            "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/main/config.json": False,
            "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf": False,
            "https://huggingface.co/api/models/Qwen/Qwen3.8-Flash-Next/tree/main": False,
            "https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/resolve/main/model.safetensors": False,      # the drafter's maker, another model: the repository decides
            "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-Ultra.strata": False,
            "https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/main/model.gguf": False,             # Ornith is derived from Qwen
            mirrors[0].rstrip("/") + "/NemoChonk-Nano-95B-A7B-Ultra.strata": False,
            "https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next/resolve/master/config.json": False,
            release + "strata-engine-0.1.85-linux-x86_64-cuda-cuda13.tar.gz": False,
            release + "strata-hy4-0.1.83-linux-x86_64-cuda-cuda12.tar.gz": False,
            release + "qwen3.8-flash-next-dflash2.strata1.q4_0-sel.pack": False,
            "https://github.com/someone/else/releases/download/v1/strata-inkling-0.1.83-linux-x86_64-cuda-cuda13.tar.gz": False,
        }

    # ---- the bake
    def test_the_bake_says_what_it_wrote_and_wrote_nothing_else(self):
        said = [line[len("baked "):] for line in self.bake.stdout.splitlines() if line.startswith("baked ")]
        changed = sorted(rel for rel in self.baked if self.baked[rel] != self.pristine.get(rel))
        gone = sorted(rel for rel in self.pristine if rel not in self.baked)
        self.assertEqual(sorted(rel for rel in said if not rel.endswith(" (removed)")), changed)
        removed = [rel[:-len(" (removed)")] for rel in said if rel.endswith(" (removed)")]
        self.assertEqual(removed, self.train["package"]["remove"])
        self.assertEqual(gone, sorted(rel for rel in self.pristine if any(rel == r or rel.startswith(r + "/") for r in removed)))
        self.assertEqual([rel for rel in self.baked if rel not in self.pristine], [fr.POLICY_FILE])
        self.assertTrue(set(changed) <= {rel for rel in self.baked if rel.startswith(("terminal/", "docs/TERMINAL_LAUNCH.md", "tools/packaging/install."))}, changed)
        self.assertEqual(self.baked[fr.POLICY_MODULE], self.pristine[fr.POLICY_MODULE])          # the module ships as the tree has it
        again = run("tools/fork/fork_release.py", "bake", self.wolf, "--train", "wolf", "--pub", self.pub, cwd=self.wolf)
        self.assertNotEqual(again.returncode, 0)                                                 # a baked checkout is never baked twice
        self.assertIn("was baked before", again.stderr)
        self.assertEqual(snapshot(self.wolf), self.baked)

    def test_the_policy_file_and_one_hook_line_per_site(self):
        self.assertEqual(self.baked[fr.POLICY_FILE], (REPO / "tools" / "fork" / "trains" / "wolf.policy.json").read_bytes())
        sites = {site["file"]: site for site in tree_policy.HOOK_SITES}
        self.assertEqual(sorted(rel for rel, data in self.baked.items() if fr.HOOK_MARK in data and rel != fr.POLICY_MODULE and not rel.startswith("tools/fork/")), sorted(sites))
        for rel, site in sites.items():
            line = tree_policy.hook_line(site["hook"]).encode() + line_end(self.pristine[rel])       # the line ends as the file's own lines end
            self.assertEqual(self.baked[rel].count(line), 1, rel)
            self.assertEqual(self.baked[rel].replace(line, b"", 1), self.pristine[rel].replace(b"Niko1221/Strata", b"kingdonb/Strata")
                             .replace(LATEST.encode(), ROLLING.encode()), rel)       # the line is the one thing added (and the address, where the file names it)
            self.assertIsNone(tree_policy.site_problem_in(self.baked[rel].decode("utf-8"), site), rel)
            compile(self.baked[rel], rel, "exec")

    def test_the_addresses_are_the_rolling_release(self):
        text = {rel: data.decode("utf-8", "replace") for rel, data in self.baked.items() if rel.endswith((".py", ".sh", ".ps1", ".md", ".html", ".js", ".txt"))}
        self.assertIn(f'DEFAULT_FEED = "{ROLLING}/strata-feed.json"', text["terminal/strata_cli/update_cmd.py"])
        self.assertIn(f'FEED="${{STRATA_FEED:-{ROLLING}}}"', text["tools/packaging/install.sh"])
        self.assertIn(f"{ROLLING}/install.sh -o install.sh && sh install.sh", text["tools/packaging/install.sh"])
        self.assertIn(f"else {{ '{ROLLING}' }}", text["tools/packaging/install.ps1"])
        self.assertIn(f"irm -TimeoutSec 120 {ROLLING}/install.ps1 | iex", text["tools/packaging/install.ps1"])
        self.assertIn(f"{ROLLING}/install.sh", text["docs/TERMINAL_LAUNCH.md"])
        self.assertEqual(self.terminal["default_feed"], f"{ROLLING}/strata-feed.json")
        self.assertIsNone(self.terminal["default_feed_judged"])                      # and the Terminal's own guard lets its own feed through
        for rel, body in text.items():
            if rel.startswith(("terminal/", "docs/", "tools/packaging/install.")):
                for owner in ("Niko1221", "kingdonb"):                               # no releases/latest of upstream's or of the fork's
                    self.assertNotIn(f"github.com/{owner}/Strata/releases/latest", body, rel)
                self.assertIsNone(re.search(r"github\.com/(Niko1221|kingdonb)/Strata/releases(?!/[\w-]|[\w-])", body), rel)     # ... and no whole list of releases

    def test_the_releases_page_a_person_is_sent_to_is_the_rolling_releases_own(self):
        """Two sentences of a Terminal send a person to a releases page for another package. In a Wolf Terminal it is the rolling release's page:
        the fork's whole list shows the mbp.rtx installers first. The baked copy's own module is asked for the sentence."""
        page = "terminal/strata_control/engine_component.py"
        self.assertIn(b'RELEASES_URL = "https://github.com/Niko1221/Strata/releases"\n', self.pristine[page].replace(b"\r\n", b"\n"))
        self.assertIn(f'RELEASES_URL = "{ROLLING_PAGE}"\n'.encode(), self.baked[page].replace(b"\r\n", b"\n"))
        self.assertIn(b'RELEASES_URL = "https://github.com/kingdonb/Strata/releases"\n', self.plain_baked[page].replace(b"\r\n", b"\n"))   # the other train: as it was
        said = self.program("-c", "from strata_control import engine_component as ec; print(ec.RELEASES_URL); print(ec.wrong_make_notice('cuda', (), 'hip'))")
        self.assertEqual(said.returncode, 0, said.stderr[-1500:])
        self.assertEqual(said.stdout.splitlines(), [ROLLING_PAGE, f"This Strata is for NVIDIA cards. Your PC has an AMD card: download the AMD version from {ROLLING_PAGE}"])
        self.assertIn("{ec.RELEASES_URL}", self.baked["terminal/strata_control/updater.py"].decode("utf-8"))       # the updater's sentence takes the same name

    def test_the_keys_are_upstreams_and_the_trains_never_the_mbp_rtx_key(self):
        keys = json.loads(self.baked[fr.KEYS_FILE])
        self.assertEqual([k["key_id"] for k in keys["keys"]], [UPSTREAM_KEY, self.key["key_id"]])
        self.assertEqual(keys["keys"][1], signing.public_part(self.key))
        self.assertEqual({k: v for k, v in keys.items() if k != "keys"}, {k: v for k, v in json.loads(self.pristine[fr.KEYS_FILE]).items() if k != "keys"})
        self.assertEqual(self.wolf_reads["builtin"], sorted([UPSTREAM_KEY, self.key["key_id"]]))
        holders = [rel for rel, data in self.baked.items() if MBP_RTX_KEY.encode() in data]
        self.assertEqual(holders, ["tools/packaging/fork/feed-key.pub.json"])       # the mbp.rtx train's own file in the checkout; nothing a Terminal is packed from
        self.assertNotIn(b"seed", self.baked[fr.KEYS_FILE])

    def test_the_channel_is_wolf_wherever_a_terminal_names_one(self):
        for rel, text, count in fr.CHANNEL_SITES:
            body = self.baked[rel].decode("utf-8")
            self.assertEqual(body.count(text.replace('"stable"', '"wolf"')), count, rel)
        for rel, data in self.baked.items():
            if rel.startswith(("terminal/strata_cli/", "terminal/strata_control/", "terminal/serve/")) and rel.endswith(".py"):
                self.assertNotIn(b'"stable"', data, rel)
                self.assertNotIn(b"'stable'", data, rel)
        self.assertEqual(self.wolf_reads["channel"], "wolf")

    def test_the_package_data(self):
        for rel in self.train["package"]["remove"]:
            self.assertFalse((self.wolf / rel).exists(), rel)
        data = {name: json.loads(self.baked[f"terminal/data/{name}-sources.json"]) for name in ("qwen4", "ling32", "hy4", "nemochonk", "inkling")}
        self.assertEqual((data["qwen4"]["released"], data["qwen4"]["sources"]), (False, []))
        self.assertEqual((data["ling32"]["released"], data["ling32"]["sources"]), (False, []))
        self.assertEqual(data["hy4"]["sources"], [])
        hosts = [urllib.request.urlparse(s["base"]).hostname for s in data["nemochonk"]["sources"]]
        self.assertEqual(sorted(set(hosts)), ["huggingface.co"])
        before = json.loads(self.pristine["terminal/data/nemochonk-sources.json"])
        self.assertEqual([s for s in before["sources"] if "huggingface.co" in s["base"]], data["nemochonk"]["sources"])
        self.assertGreater(len(before["sources"]), len(data["nemochonk"]["sources"]))            # the ModelScope mirrors were there and are gone
        self.assertEqual(self.baked["terminal/data/inkling-sources.json"], self.pristine["terminal/data/inkling-sources.json"])
        for kept in ("terminal/data/ling32-ranks.json", "terminal/data/gguf_fingerprints.json", "terminal/data/nemochonk-chat_template.jinja", "terminal/data/settings-register.json"):
            self.assertEqual(self.baked[kept], self.pristine[kept], kept)
        for rel, body in self.baked.items():                                         # no download source of any family is on ModelScope
            if rel.startswith("terminal/data/") and rel.endswith("-sources.json"):
                for source in json.loads(body).get("sources", []):
                    self.assertNotIn("modelscope", json.dumps(source).lower(), rel)

    def test_the_launch_guide_in_the_package_tells_the_reader_to_run_a_model_of_the_train(self):
        """docs/TERMINAL_LAUNCH.md ships in the Control package (the Terminal's README points at it). Its example commands named `--family qwen`; the
        bake rewrites those. What is checked is every `--family NAME` of the baked page against the train's own families. The page's other words
        are upstream's: the bake changes the lines the train's file names and the two installer addresses, nothing else."""
        guide, before = self.baked["docs/TERMINAL_LAUNCH.md"].decode("utf-8"), self.pristine["docs/TERMINAL_LAUNCH.md"].decode("utf-8")
        flag = re.compile(r"""--family(?:[ \t]+|=)["'`]?([A-Za-z0-9][A-Za-z0-9._-]*)""")
        self.assertIn("qwen", flag.findall(before))                                  # (the tree's own page does name one: the check below can fail)
        named = flag.findall(guide)
        self.assertGreaterEqual(len(named), 4)
        self.assertLessEqual(set(named), {INKLING, NEMOCHONK}, named)
        sizes = {family: [s.lower() for s in names] for family, names in self.terminal["sizes"].items()}
        commands = re.findall(r"--family (\S+) --model (\S+)", guide)
        self.assertGreaterEqual(len(commands), 4)
        for family, size in commands:
            self.assertIn(size.lower(), sizes[family], (family, size))               # and the size beside it is one that family has
        rows = self.train["package"]["replace"]["docs/TERMINAL_LAUNCH.md"]
        was, now = before.splitlines(), guide.splitlines()
        self.assertEqual(len(was), len(now))
        changed = [(a, b) for a, b in zip(was, now) if a != b]
        self.assertEqual(len(changed), len(rows) + 2)
        for a, b in changed:
            if "releases/" in a:
                self.assertEqual(b, a.replace("Niko1221/Strata", "kingdonb/Strata").replace(LATEST, ROLLING))
            else:
                self.assertEqual(len([1 for old, new in rows if old in a and b == a.replace(old, new)]), 1, a)

    def test_the_install_help_and_the_guides_example_names_are_ones_the_baked_terminal_takes(self):
        """Two more texts a person reads in the package named a model of another family: the example in `strata install --help` and the names in
        the guide's line on `strata models explain`. The bake rewrites both. Here the baked copy's own programs are asked: the help prints the
        train's example, and the three spellings the guide now gives are names the baked Terminal knows (it answers `qwen/IQ3_S`, the old
        example, with "There is no model called")."""
        said = self.program("strata.py", "install", "--help")
        self.assertEqual(said.returncode, 0, said.stderr[-1500:])
        self.assertIn("options passed to setup.py, e.g. --family inkling-2-mini --model SQ-15 --yes", " ".join(said.stdout.split()))    # (argparse wraps the line)
        self.assertEqual(self.left_out_names_in(said.stdout), [])
        self.assertIn("SQ-15", self.terminal["sizes"][INKLING])
        guide = self.baked["docs/TERMINAL_LAUNCH.md"].decode("utf-8")
        self.assertIn("`strata models explain NAME` (`SQ-15`, `sq-15` or `inkling-2-mini/SQ-15`) shows where `strata launch` looks", guide)
        data = tempfile.mkdtemp(dir=self.tmp)
        for name in ("SQ-15", "sq-15", "inkling-2-mini/SQ-15"):
            done = self.program("strata.py", "models", "explain", name, "--data-dir", data)
            self.assertEqual(done.returncode, 0, (name, done.stderr[-1500:]))
            self.assertTrue(done.stdout.startswith("inkling-2-mini/SQ-15 (folder tag "), (name, done.stdout[:200]))
        old = self.program("strata.py", "models", "explain", "qwen/IQ3_S", "--data-dir", data)
        self.assertNotEqual(old.returncode, 0)
        self.assertIn("There is no model called 'IQ3_S'.", old.stderr)
        self.assertEqual(list(Path(data).iterdir()), [])                             # the command only reads

    # ---- the release gate
    def test_the_self_test_passes_in_the_baked_copy_without_installed_packages(self):
        lines = self.gate.stdout.strip().splitlines()
        self.assertEqual(self.gate.returncode, 0, self.gate.stdout + self.gate.stderr[-3000:])
        self.assertEqual(lines[-1], "train policy self-test: passed (wolf)")
        self.assertEqual([l for l in lines if not l.startswith("ok    ")], [lines[-1]])
        self.assertEqual([l for l in lines if l.startswith("ok    the hook line is in ")], [f"ok    the hook line is in {s['file']}" for s in tree_policy.HOOK_SITES])
        self.assertTrue({"retired", "netpolicy", "handover", "setup", "mcp"} <= set(self.terminal["applied"]), self.terminal["applied"])    # in the process that loaded them
        self.assertEqual(self.terminal["policy"], "wolf")

    def test_the_packed_terminal_holds_every_hooked_file_and_passes_the_self_test_again(self):
        """The build job's last lines: the Control archive that was just packed is unpacked into a folder of its own and the gate runs inside it. A
        hooked file that packaging left out, or took without its line, fails there. The Terminal is laid out by package_terminal.py's own tables."""
        for site in tree_policy.HOOK_SITES:
            rel = site["file"]
            packed = rel[len("terminal/"):]
            self.assertEqual(self.gate_files.get(packed), self.baked[rel], f"{rel} is not in the Control package as the bake wrote it")
        for rel in (fr.POLICY_FILE, fr.POLICY_MODULE, fr.KEYS_FILE):
            self.assertEqual(self.gate_files.get(rel[len("terminal/"):]), self.baked[rel], rel)
        self.assertEqual(self.gate_files.get("docs/TERMINAL_LAUNCH.md"), self.baked["docs/TERMINAL_LAUNCH.md"])
        self.assertEqual(sorted(rel for rel in self.gate_files if rel.startswith("data/")),
                         sorted(rel[len("terminal/"):] for rel in self.baked if rel.startswith("terminal/data/")))       # the package data is the baked folder, whole
        gate, lines = self.packed_gate, self.packed_gate.stdout.strip().splitlines()
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr[-3000:])
        self.assertEqual(lines, self.gate.stdout.strip().splitlines())               # line for line what the baked checkout said
        self.assertEqual(snapshot(self.gate_folder), self.gate_files)                # and the gate wrote nothing into the folder

    def test_a_packed_terminal_with_a_hook_line_missing_fails_the_self_test_and_the_audit(self):
        gate = self.unhooked_gate
        self.assertEqual(gate.returncode, 1, gate.stdout + gate.stderr[-3000:])
        lines = gate.stdout.strip().splitlines()
        self.assertTrue(lines[-1].startswith("train policy self-test: FAILED"), lines[-1])
        for rel in self.UNHOOKED:
            self.assertTrue([l for l in lines if l.startswith(f"FAIL  the hook line is in terminal/{rel}")], (rel, lines))
        audit = self.unhooked_audit
        self.assertEqual(audit.returncode, 1, audit.stdout + audit.stderr[-2000:])
        said = audit.stdout.strip().splitlines()
        for archive in ("strata-control-0.9.9-linux-x86_64.tar.gz", "strata-control-0.9.9-macos-arm64.tar.gz"):
            for rel in self.UNHOOKED:
                self.assertEqual(len([l for l in said if l.startswith(f"{archive} has no train policy hook in {rel}: ")]), 1, (archive, rel, said))
        self.assertEqual(len(said), 2 * len(self.UNHOOKED) + 1, said)                # nothing else is wrong with that release
        self.assertEqual(said[-1], f"{len(said) - 1} problem(s): {self.unhooked_release} must not be published as a wolf release")
        verify = run(REPO / "tools" / "packaging" / "feed_tool.py", "verify-feed", self.unhooked_release, "--pub", self.pub, cwd=REPO)
        self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr[-2000:])      # (the feed's own check does not look inside an archive: the audit is the one that does)

    # ---- what the Terminal offers and refuses
    def test_the_catalog_offers_the_two_families_and_recommends_one_of_them_or_nothing(self):
        t = self.terminal
        self.assertEqual(t["families"], [INKLING, NEMOCHONK])
        for table, families in t["tables"].items():
            self.assertTrue(set(families) <= {INKLING, NEMOCHONK}, (table, families))
        self.assertEqual(len(t["recommend"]), 5)
        for label, rec in t["recommend"].items():
            self.assertIn(rec["family"], (INKLING, NEMOCHONK, None), label)
            self.assertEqual(rec["launch"], rec["family"], label)                    # `strata launch` recommends what the catalog does
            self.assertTrue(set(rec["listed"]) <= {INKLING, NEMOCHONK} and set(rec["rows"]) <= {INKLING, NEMOCHONK}, (label, rec))
            self.assertTrue(rec["why"], label)
            for word in ("Qwen", "Hy4", "Ling", "DeepSeek"):
                self.assertNotIn(word, rec["why"], label)
        self.assertTrue(any(rec["family"] for rec in t["recommend"].values()))       # on some computer of the five something is recommended
        self.assertIsNone(t["recommend"]["a PC with no graphics card"]["family"])
        for asked, answer in t["install_plan"].items():
            self.assertIn("is not part of the Wolf release of Strata", answer, asked)

    def test_a_qwen_name_and_config_are_refused_and_the_trains_own_are_not(self):
        t = self.terminal
        self.assertEqual(t["names"], {"qwen": True, "qwen36": True, "ornith": True, "hy4-flash": True, "ling-3.2-air": True, "deepseek41": True, "qwen4-35b-a3b": True,
                                      INKLING: False, NEMOCHONK: False})
        self.assertEqual(t["saved"], {"qwen": True, INKLING: False, NEMOCHONK: False})
        self.assertIn("The Wolf release of Strata does not offer that model", t["not_offered"])
        configs = t["configs"]
        self.assertEqual({name: c["reason"] for name, c in configs.items()},
                         {"qwen": "train-engine", "qwen, as a component": "train-engine", "hy4": "train-arch", "inkling": None, "nemochonk": None, "nemochonk, the Mac's": None})
        for name, c in configs.items():
            self.assertEqual(c["file"], c["reason"], name)                           # the config as a file on the disk is judged the same
            if c["reason"]:
                self.assertIn("This is the Wolf release, which runs only Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA)", c["said"], name)
                self.assertNotIn("DeepSeek", c["said"], name)

    def test_the_download_guard_on_real_addresses_of_both_kinds(self):
        t = self.terminal
        self.assertEqual(t["guards"], [1, 1])                                        # netpolicy's opener and the download module's both carry it
        want = self.addresses()
        self.assertEqual(sorted(t["urls"]), sorted(want))
        for url, allowed in want.items():
            if allowed:
                self.assertIsNone(t["urls"][url], url)
            else:
                self.assertIsNotNone(t["urls"][url], url)
                self.assertIn("is not part of the Wolf release of Strata", t["urls"][url], url)
        self.assertEqual(sorted("/".join(url.split("/")[3:5]) for url in t["drafter_urls"]), sorted(DRAFTER_REPOS))
        for url, said in t["drafter_urls"].items():                                  # Inkling's DFlash 2 file: both of its repositories are the train's
            self.assertIsNone(said, url)
            self.assertIs(want.get(url), True, url)                                  # (the two real addresses above are the ones the Terminal builds)

    def test_inklings_drafter_is_fetched_and_asked_for_and_is_neither_without_its_repositories_in_the_policy(self):
        policy = json.loads(self.baked[fr.POLICY_FILE])
        self.assertEqual(self.baked[fr.POLICY_FILE], (REPO / "tools" / "fork" / "trains" / "wolf.policy.json").read_bytes())
        self.assertEqual((self.wolf / fr.POLICY_FILE).read_bytes(), self.baked[fr.POLICY_FILE])       # the file was put back after the second child
        inkling = next(f for f in policy["families"] if f["id"] == INKLING)
        for repo in DRAFTER_REPOS:
            self.assertIn(repo, inkling["repos"])
        theirs = sorted(repo for family in policy["families"] for repo in family["repos"] if repo.lower().startswith(("incoai/", "strata-engine/")))
        self.assertEqual(theirs, ["incoai/Inkling-2-Mini-DFlash2", "strata-engine/Inkling-2-Mini-DFlash2", "strata-engine/Inkling-2-Mini-Strata",
                                  "strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata"])      # no other repository of the drafter's two owners
        refused = [url for url, allowed in self.addresses().items() if not allowed]

        # the policy the bake wrote: both addresses pass the guard, setup fetches the file, `strata drafting` reports it missing where it is absent
        on = self.drafter
        self.assertEqual((on["policy"], on["allowed"], on["fetched"], on["returned"], on["asks"]), ("wolf", True, ["dflash2.safetensors"], "dflash2.safetensors", True))
        self.assertEqual(sorted("/".join(url.split("/")[3:5]) for url in on["urls"]), sorted(DRAFTER_REPOS))
        self.assertEqual(set(on["urls"].values()), {None})

        # the same copy, the same code, the policy without the two repositories: nothing is fetched and nothing is asked for
        off = self.no_drafter
        self.assertEqual((off["policy"], off["allowed"], off["fetched"], off["returned"], off["asks"]), ("wolf", False, [], None, False))
        self.assertEqual(sorted(off["urls"]), sorted(on["urls"]))
        for url, said in off["urls"].items():
            self.assertIn("is not part of the Wolf release of Strata", str(said), url)

        # and in both, every other model's address stays refused (a Qwen drafter of the same maker among them)
        self.assertIn("https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/resolve/main/model.safetensors", refused)
        for answers in (on["others"], off["others"]):
            self.assertEqual(sorted(answers), sorted(refused))
            for url, said in answers.items():
                self.assertIn("is not part of the Wolf release of Strata", str(said), url)

        # the release gate passes with either policy, and its line says which way the policy has it
        self.assertIn("ok    Inkling's drafter: the policy lists where it comes from, so it is fetched and asked for when it is missing", self.gate.stdout.splitlines())
        self.assertEqual(self.no_drafter_gate.returncode, 0, self.no_drafter_gate.stdout + self.no_drafter_gate.stderr[-2000:])
        self.assertIn("ok    Inkling's drafter: the policy does not list where it comes from, so it is not fetched and not asked for", self.no_drafter_gate.stdout.splitlines())

    def test_no_hand_over_to_a_control_of_another_train_or_of_none(self):
        self.assertEqual(self.terminal["handover"], {"no policy": False, "another train": False, "this train": True})

    # ---- the copy's programs, started as a person, the Terminal or an assistant starts them
    def program(self, *args, install: Path | None = None, stdin: str | None = None, **env: str) -> subprocess.CompletedProcess:
        """One program of the baked copy. It has a home of its own and a dead proxy, and its install folder (where run configs are looked for and
        written) is `install`, or a new empty one: nothing is written into the copy."""
        install = install or Path(tempfile.mkdtemp(dir=self.tmp))
        return run(*args, cwd=self.wolf / "terminal", timeout=180, stdin=stdin, **private(tempfile.mkdtemp(dir=self.tmp), STRATA_INSTALL_DIR=str(install), **env))

    def left_over(self, **configs: dict) -> Path:
        """An install folder with these run configs in it, as an install of upstream's Strata leaves them behind."""
        install = Path(tempfile.mkdtemp(dir=self.tmp))
        for name, cfg in configs.items():
            (install / f"strata-{name}.json").write_text(json.dumps(cfg), encoding="utf-8")
        return install

    def test_strata_drafting_fetches_no_drafter_of_another_model(self):
        """Upstream's `strata drafting plan` and `fetch` name, size and download the Qwen3.8 drafter for a config of the main engine. A Wolf
        Terminal refuses such a config in its own words, and for NemoChonk (which has no such drafter) there is nothing to download."""
        install = self.left_over(q2_0={"exe": "component:strata-engine", "model_name": "qwen3.8-flash-next-q2_0", "args": ["--pack", "/models/q2_0.pack"]},
                                 **{"nemochonk-ultra": {"arch": "nemochonk", "exe": "component:strata-nemochonk", "model_name": "nemochonk-ultra",
                                                        "args": ["--native", "/models/NemoChonk-Nano-95B-A7B-Ultra.strata"]}})
        refused = "strata: The drafter of that model is not part of the Wolf release of Strata. " + ONLY
        for command in ("plan", "fetch"):
            for line in (["--config", install / "strata-q2_0.json"], ["--family", "qwen"]):
                done = self.program("strata.py", "drafting", command, *line, install=install)
                self.assertEqual((done.returncode, done.stdout, done.stderr.strip()), (2, "", refused), (command, line))
            for line in (["--config", install / "strata-nemochonk-ultra.json"], ["--family", NEMOCHONK]):
                done = self.program("strata.py", "drafting", command, *line, install=install)
                self.assertEqual((done.returncode, done.stdout.strip()), (0, "Nothing to download."), (command, line, done.stderr[-1500:]))
                self.assertEqual(self.left_out_names_in(done.stdout + done.stderr), [], (command, line))
        self.assertEqual(sorted(p.name for p in install.glob("strata-*.json")), ["strata-nemochonk-ultra.json", "strata-q2_0.json"])     # and no file was added or changed
        self.assertEqual(json.loads((install / "strata-q2_0.json").read_text(encoding="utf-8"))["model_name"], "qwen3.8-flash-next-q2_0")

    def test_a_left_over_build_of_another_model_is_not_planned_and_an_unknown_name_lists_the_trains_sizes(self):
        """A person installs Wolf over an upstream Strata and their own build on a Qwen model is still in the folder: `strata launch` does not plan
        it. And a size name of another family (upstream answers Q4_K_M with advice to get that Hy4-Flash build) is a name nobody knows, answered
        with the sizes of the train's two families and no other."""
        install = self.left_over(**{"custom-mytune": {"custom": True, "display_name": "MyTune", "base_family": "unsloth", "base_model": "UD-Q4_K_XL",
                                                      "exe": "component:strata-engine", "args": []}})
        done = self.program("strata.py", "launch", "--plan", "--model", "MyTune", install=install)
        self.assertEqual(done.returncode, 2, (done.stdout[-800:], done.stderr[-1500:]))
        self.assertNotIn("Plan for", done.stdout)
        self.assertIn("strata: The Wolf release of Strata does not offer that model. " + ONLY, done.stderr)
        self.assertEqual(self.left_out_names_in(done.stdout + done.stderr), [])
        sizes = [size for family in (INKLING, NEMOCHONK) for size in self.terminal["sizes"][family]]
        self.assertEqual(len(sizes), 7)
        unknown = self.program("strata.py", "launch", "--plan", "--model", "Q4_K_M")
        self.assertEqual(unknown.returncode, 2, (unknown.stdout[-800:], unknown.stderr[-1500:]))
        self.assertNotIn("Plan for", unknown.stdout)
        self.assertIn("strata: There is no model called 'Q4_K_M'.", unknown.stderr)
        self.assertIn("Models: " + ", ".join(sizes) + ".", unknown.stderr)
        self.assertEqual(self.left_out_names_in(unknown.stdout + unknown.stderr), [])

    def test_the_tools_that_fetch_by_themselves_are_off_or_ask_the_trains_rule_first(self):
        """tools/strata_inspect.py and tools/quantscope.py are in the package and open connections with urllib themselves, not through the
        Terminal's opener; `setup.py --inspect` starts the first. Each stops before any address is opened."""
        off = "The file inspection tool (it judges files for the models of other families) is not part of the Wolf release of Strata. " + ONLY
        for line, env in ((["setup.py", "--inspect", "hf:unsloth/Qwen3.8-Flash-Next-GGUF"], {}),
                          (["setup.py", "--inspect", "ms:unsloth/Qwen3.8-Flash-Next-GGUF"], {"STRATA_CONTROL_INSTALL": "1"}),      # as the Terminal's `strata install` starts it
                          (["tools/strata_inspect.py", "hf:unsloth/Qwen3.8-Flash-Next-GGUF"], {})):
            done = self.program(*line, **env)
            self.assertEqual(done.returncode, 2, (line, done.stdout[-800:], done.stderr[-1500:]))
            self.assertIn(off, done.stdout + done.stderr, line)
            self.assertNotIn("Traceback", done.stderr, line)
        for spec, why in (("hf:Qwen/Qwen3-30B-A3B-GPTQ-Int4", "the model repository qwen/qwen3-30b-a3b-gptq-int4"),
                          ("https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/model.gguf", "the model repository unsloth/qwen3.8-flash-next-gguf"),
                          ("ms:unsloth/Qwen3.8-Flash-Next-GGUF", "the host ")):
            done = self.program("tools/quantscope.py", spec)
            self.assertEqual((done.returncode, done.stdout), (2, ""), (spec, done.stderr[-1500:]))
            self.assertEqual(len(done.stderr.strip().splitlines()), 1, done.stderr)
            self.assertTrue(done.stderr.startswith("[strata] Not downloaded: " + why), done.stderr)
            self.assertIn("is not part of the Wolf release of Strata", done.stderr, spec)

    def policy_words(self) -> list:
        """The policy's own list of names a Wolf Terminal does not say (wolf.policy.json "not_named"), as the baked copy carries it."""
        words = json.loads(self.baked[fr.POLICY_FILE])["not_named"]
        self.assertLessEqual({"Qwen", "Hy4", "Ling-3", "DeepSeek", "Ornith", "the Coder"}, set(words))   # (the list is there: the checks that use it can fail)
        return words

    def left_out_names_in(self, text: str) -> list:
        """The names of the models the train leaves out that this text holds, in any letter case: this file's list and the policy's own."""
        low = text.lower()
        return [word for word in dict.fromkeys([*LEFT_OUT_NAMES, *self.policy_words()]) if word.lower() in low]

    def test_what_the_mcp_server_gives_an_assistant_names_the_trains_models_and_no_other(self):
        """An assistant reads the server's instructions, its tools and the model table before it does anything. The server is started as a program
        and asked over its own protocol; the families are judged by the train's own list, the words by the names of the models left out."""
        calls = [{"id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}},
                 {"id": 2, "method": "tools/list"}, {"id": 3, "method": "tools/call", "params": {"name": "strata_models", "arguments": {}}},
                 {"id": 4, "method": "tools/call", "params": {"name": "strata_install", "arguments": {"family": "qwen", "model": "Q2_0"}}}]
        done = self.program("tools/strata_mcp.py", "--root", self.wolf / "terminal", stdin="".join(json.dumps({"jsonrpc": "2.0", **c}) + "\n" for c in calls))
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        answers = {m["id"]: m["result"] for m in (json.loads(l) for l in done.stdout.splitlines() if l.startswith("{")) if "result" in m}
        self.assertEqual(sorted(answers), [1, 2, 3, 4], done.stderr[-2000:])
        told = answers[1]["instructions"]
        self.assertEqual(told, self.terminal["instructions"])
        self.assertTrue(told.startswith("This is the Wolf release of Strata. It runs these AI models locally on this computer's GPU and RAM, and no others: "
                                        "Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA). "), told)
        tools = {tool["name"]: tool for tool in answers[2]["tools"]}
        self.assertGreater(len(tools), 8)
        sizes = [size for family in (INKLING, NEMOCHONK) for size in self.terminal["sizes"][family]]
        for tool in tools.values():
            for key, prop in tool["inputSchema"].get("properties", {}).items():
                if key == "family" and "enum" in prop:
                    self.assertLessEqual(set(prop["enum"]), {INKLING, NEMOCHONK}, tool["name"])
                if key == "model" and "enum" in prop:
                    self.assertLessEqual(set(prop["enum"]), set(sizes), tool["name"])
        install = tools["strata_install"]["inputSchema"]["properties"]
        self.assertEqual((install["family"]["enum"], install["model"]["enum"]), ([INKLING, NEMOCHONK], sizes))
        self.assertFalse(answers[3].get("isError"), answers[3])
        table = json.loads(answers[3]["content"][0]["text"])
        self.assertLessEqual({row["family"] for row in table["families"]}, {INKLING, NEMOCHONK})
        for row in table["families"]:
            self.assertLessEqual({size["model"] for size in row["sizes"]}, set(self.terminal["sizes"][row["family"]]), row["family"])
        for label, text in (("the instructions", told), ("the tools", json.dumps(answers[2])), ("the model table", json.dumps(table))):
            self.assertEqual(self.left_out_names_in(text), [], label)
        self.assertTrue(answers[4].get("isError"), answers[4])                       # and an install of another family is no plan
        refusal = answers[4]["content"][0]["text"]
        self.assertNotIn("Plan:", refusal)
        self.assertTrue(f"family must be one of: {INKLING}, {NEMOCHONK}" in refusal or "is not part of the Wolf release of Strata" in refusal, refusal)

    # ---- the release
    def test_the_feed_is_the_trains_and_passes_the_audit(self):
        self.assertEqual(self.audit.returncode, 0, self.audit.stdout + self.audit.stderr[-2000:])
        self.assertEqual(self.audit.stdout.strip(), f"ok: {self.release} holds a wolf release and nothing else")
        doc = json.loads((self.release / "strata-feed.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(set(doc) - fr.FEED_HEADER), ["control", "shape_engines"])
        self.assertEqual(self.sequence, UPSTREAM_SEQUENCE * 1000 + 500 + N)
        self.assertEqual((doc["channel"], doc["sequence"], doc["expires_at"]), ("wolf", self.sequence, None))
        engines = doc["shape_engines"]["packages"]
        self.assertEqual(sorted({e["shape"] for e in engines}), ["inkling2", "nemochonk"])
        self.assertEqual(sorted({e["platform"] for e in engines}), ["linux-x86_64", "macos-arm64", "windows-x86_64"])      # every system upstream lists, the Mac's too
        self.assertEqual(len(engines), 2 * len(SYSTEMS))
        upstream = {e["url"].rsplit("/", 1)[-1]: e for e in upstream_document()["shape_engines"]["packages"]}
        for e in engines:
            self.assertTrue(e["url"].startswith("https://github.com/Niko1221/Strata/releases/download/"), e["url"])       # where upstream published it
            theirs = upstream[e["url"].rsplit("/", 1)[-1]]
            self.assertEqual({k: v for k, v in e.items() if k != "url"}, {k: v for k, v in theirs.items() if k != "url"})   # upstream's sizes and SHA-256, untouched
            if "://" not in theirs["url"]:
                self.assertEqual(e["url"], f"https://github.com/Niko1221/Strata/releases/download/{UPSTREAM_TAG}/{theirs['url']}")
        self.assertEqual(self.carried["left_out"], {"engine": len(SYSTEMS), "drafters": 2, "shapes": {"hy4": 4, "ling32": 4, "q4_lite": 4}, "members": ["control", "dsv41"]})
        self.assertEqual(sorted(p.name for p in self.release.iterdir()),
                         ["install-manifest.txt", "install.ps1", "install.sh", "strata-control-0.9.9-linux-x86_64.tar.gz", "strata-control-0.9.9-macos-arm64.tar.gz",
                          "strata-feed.json", "strata-feed.json.sig"])
        self.assertEqual(json.loads((self.release / "strata-feed.json.sig").read_text(encoding="utf-8"))["key_id"], self.key["key_id"])
        text = (self.release / "strata-feed.json").read_text(encoding="utf-8").lower()
        for word in ("qwen", "hy4", "ling32", "deepseek", "dsv41", "dflash", "strata-engine", "modelscope"):
            self.assertNotIn(word, text, word)

    def test_the_audit_refuses_the_same_folder_as_another_release(self):
        tool = REPO / "tools" / "fork" / "fork_release.py"
        for label, args, words in (
                ("another N", [self.release, "--pub", self.pub, "-n", N + 1], "the feed's sequence is"),
                ("the upstream key given as the train's", [self.release, "--pub", self.upstream_pub, "-n", N], "signed with the key"),
                ("the stable channel", [self.stable, "--pub", self.pub, "-n", N], "the feed's channel is 'stable'")):
            done = run(tool, "audit", *args[:1], "--train", "wolf", *args[1:], "--upstream-feed", self.up_feed, cwd=REPO)
            self.assertEqual(done.returncode, 1, label)
            self.assertIn(words, done.stdout, label)
            self.assertIn("must not be published as a wolf release", done.stdout, label)

    def test_the_notes_name_the_address_and_what_is_left_out(self):
        notes = self.notes.stdout
        for words in (f"sequence {self.sequence}, channel `wolf`, signed with the key `{self.key['key_id']}`", "| Inkling-2-Mini | Thinking Machines |",
                      "| NemoChonk-Nano-95B-A7B | Mistral AI |", f"curl -fsSL --connect-timeout 15 --max-time 120 {ROLLING}/install.sh -o install.sh && sh install.sh",
                      "the main engine (`engine`)", "the drafters (`drafters`)", "the frozen DeepSeek engines (`dsv41`)", "the engines of the shape `hy4`"):
            self.assertIn(words, notes)
        self.assertNotIn("releases/latest", notes)

    def test_the_baked_terminal_accepts_the_wolf_feed_and_refuses_a_stable_one(self):
        reads = self.wolf_reads
        self.assertEqual((reads["channel"], reads["trusted"]), ("wolf", sorted([UPSTREAM_KEY, self.key["key_id"]])))
        got = reads["feeds"][str(self.release)]
        self.assertEqual(got, {"ok": True, "key_id": self.key["key_id"], "sequence": self.sequence, "channel": "wolf", "engines": 0, "drafters": 0, "models": 0,
                               "shapes": ["inkling2", "nemochonk", "cascade3"], "control": ["linux-x86_64", "macos-arm64"]})
        stable = reads["feeds"][str(self.stable)]
        self.assertFalse(stable["ok"])
        self.assertIn("the feed is for the 'stable' channel, this PC follows 'wolf'", stable["why"])

    def test_a_terminal_of_another_train_refuses_the_wolf_feed_by_its_key_and_by_its_channel(self):
        tree = self.tree_reads
        self.assertEqual((tree["channel"], tree["trusted"]), ("stable", [UPSTREAM_KEY]))
        self.assertFalse(tree["feeds"][str(self.release)]["ok"])                     # the tree as it is: the key is not one it trusts
        for reads in (self.tree_reads_with_key, self.plain_reads_with_key):          # and had it trusted the key, the channel is not the one it follows
            self.assertEqual(reads["channel"], "stable")
            self.assertIn(self.key["key_id"], reads["trusted"])
            wolf_feed = reads["feeds"][str(self.release)]
            self.assertFalse(wolf_feed["ok"])
            self.assertIn("the feed is for the 'wolf' channel, this PC follows 'stable'", wolf_feed["why"])
            self.assertTrue(reads["feeds"][str(self.stable)]["ok"])                  # (the control: the same feed on its own channel is read)
        self.assertIn(MBP_RTX_KEY, self.plain_reads_with_key["builtin"])

    # ---- what the release build's smoke test asks of a packed Terminal (tools/packaging/smoke_terminal.py)
    @unittest.skipIf(os.name == "nt", "the server is stopped with a signal here; the build boxes of this train are Linux and macOS")
    def test_the_smoke_tests_server_runs_on_the_scripted_engine_and_not_on_a_real_one(self):
        cfg_dir = self.tmp / "smoke cfg"
        cfg_dir.mkdir()
        (cfg_dir / "engine.exe").write_bytes(b"not an engine")
        (cfg_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        cfg = cfg_dir / "strata-mock.json"
        cfg.write_text(json.dumps({"exe": str(cfg_dir / "engine.exe"), "tokenizer": str(cfg_dir / "tokenizer.json"), "args": [], "model_name": "mock"}), encoding="utf-8")
        home = tempfile.mkdtemp(dir=self.tmp)
        refused = run("serve/server.py", "--engine", "strata", "--config", cfg, "--host", "127.0.0.1", "--port", "0", cwd=self.wolf / "terminal", timeout=120, HOME=home)
        self.assertEqual(refused.returncode, 2, refused.stdout[-2000:] + refused.stderr[-2000:])
        self.assertIn("this config runs a model that the Wolf release of Strata does not run", refused.stdout)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        log = self.tmp / "serve.log"
        with log.open("wb") as stream:
            proc = subprocess.Popen([sys.executable, "serve/server.py", "--engine", "mock", "--config", str(cfg), "--host", "127.0.0.1", "--port", str(port)],
                                    cwd=self.wolf / "terminal", env=child_env(HOME=home), stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            opener, health, deadline = urllib.request.build_opener(urllib.request.ProxyHandler({})), None, time.time() + 60
            while time.time() < deadline and proc.poll() is None:
                try:
                    with opener.open(f"http://127.0.0.1:{port}/health", timeout=3) as answer:
                        health = answer.status
                        break
                except OSError:
                    time.sleep(0.3)
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30)
        self.assertEqual(health, 200, log.read_text(encoding="utf-8", errors="replace")[-2000:])

    @unittest.skipUnless(sys.platform == "darwin", "on a Mac upstream's setup reaches its own choice of a model at once; on a PC it first looks for a graphics card")
    def test_a_setup_that_names_no_model_stops_as_the_smoke_test_expects_and_installs_nothing(self):
        install = Path(tempfile.mkdtemp(dir=self.tmp))
        # a private home and install folder, and a dead proxy as in smoke_terminal.py: should the stop ever be lost, the setup that follows reaches no host
        env = private(tempfile.mkdtemp(dir=self.tmp), STRATA_CONTROL_INSTALL="1", STRATA_INSTALL_DIR=str(install))
        for extra in ([], ["--yes"]):                                                # (with --yes upstream would pick a Qwen3.8-Flash-Next size by itself)
            done = run("setup.py", "--setup", *extra, cwd=self.wolf / "terminal", timeout=120, **env)
            said = done.stdout + done.stderr
            self.assertEqual(done.returncode, 1, said[-2000:])
            self.assertIn("setup stopped", said.lower())                             # smoke_terminal.py: "install stops without a keyboard"
            self.assertIn(NAME_THE_MODEL, said)
            self.assertEqual(self.left_out_names_in(said), [], said[-3000:])         # no name of a model the train leaves out: this file's list and the policy's "not_named"
        refused = run("setup.py", "--setup", "--family", "qwen", "--model", "q2_0", "--yes", cwd=self.wolf / "terminal", timeout=120, **env)
        self.assertEqual(refused.returncode, 2, refused.stdout[-2000:])
        self.assertIn("The model family qwen is not part of the Wolf release of Strata", refused.stdout)
        self.assertEqual(list(install.iterdir()), [])                                # nothing was written where setup installs

    @unittest.skipIf(os.name == "nt", "the train builds no Terminal for Windows (tools/fork/trains/wolf.json \"control\"): setup's path there is not one a release takes")
    def test_a_setup_that_names_no_model_stops_on_a_pc_under_the_releases_own_name(self):
        """The release's first build box is a Linux PC with no graphics card, and tools/packaging/smoke_terminal.py asks the packed Terminal there
        for `strata install`: setup.py --setup with no model named, no keyboard, and a path on which no nvidia-smi is found. Upstream's setup
        prints "Strata - Qwen3.8-Flash-Next on a normal PC" and then stops at the first thing it misses. A Wolf Terminal stops the same way, under
        its own name. On a Mac the child is told that it runs on Linux, which takes it past the Mac's own setup: a stand-in for a PC, not a PC."""
        install = Path(tempfile.mkdtemp(dir=self.tmp))
        env = private(tempfile.mkdtemp(dir=self.tmp), STRATA_CONTROL_INSTALL="1", STRATA_INSTALL_DIR=str(install),
                      PATH=tempfile.mkdtemp(dir=self.tmp))                           # as the smoke test: a path that holds no nvidia-smi
        setup = ["setup.py"]
        if sys.platform == "darwin":
            setup = ["-c", "import runpy, sys; sys.platform = 'linux'; sys.argv[0] = 'setup.py'; runpy.run_path('setup.py', run_name='__main__')"]
        for extra in ([], ["--yes"]):
            done = run(*setup, "--setup", *extra, cwd=self.wolf / "terminal", timeout=120, **env)
            said = done.stdout + done.stderr
            self.assertEqual(done.returncode, 1, said[-2000:])
            self.assertIn("setup stopped", said.lower())                             # smoke_terminal.py: "install stops without a keyboard"
            self.assertIn("Strata - the Wolf release on a normal PC", said)
            # No name of a model the train leaves out: this file's list and every word of the policy's "not_named". Upstream's sentence for an
            # ARM64 PC (a DGX Spark) names the models it was tested with. Only the Mac stand-in gets it: the train builds no Terminal for ARM64
            # Linux (tools/fork/trains/wolf.json "control"), so that one line is left out there, as in test_fork_train_policy.py.
            rest = "\n".join(l for l in said.splitlines() if not (sys.platform == "darwin" and l.lstrip().startswith("[!]  ARM64 CPU")))
            self.assertEqual(self.left_out_names_in(rest), [], rest[-3000:])
            if "no NVIDIA GPU found" in said:
                self.assertEqual(list(install.iterdir()), [])                        # nothing was written where setup installs
            else:
                # a PC whose card answered all the same (an AMD card is read from the kernel, not found on the path): setup goes on to its own
                # choice of a model, and that is where the hook stops it
                self.assertIn(NAME_THE_MODEL, said)
                self.assertEqual(list(install.glob("strata-*.json")), [])
        refused = run(*setup, "--setup", "--family", "qwen", "--model", "q2_0", "--yes", cwd=self.wolf / "terminal", timeout=120, **env)
        self.assertEqual(refused.returncode, 2, refused.stdout[-2000:])
        self.assertIn("The model family qwen is not part of the Wolf release of Strata", refused.stdout)

    # ---- the other train: a bake without --train is what it was before trains existed
    def test_a_bake_without_a_train_is_the_mbp_rtx_bake(self):
        plain, before = self.plain_baked, self.pristine
        self.assertEqual(sorted(plain), sorted(before))                              # no file added (no policy file), none removed
        self.assertNotIn(fr.POLICY_FILE, plain)
        said = [line[len("baked "):].replace("\\", "/") for line in self.plain_bake.stdout.splitlines()]     # (the plain bake prints a path as the system writes it)
        changed = sorted(rel for rel in plain if plain[rel] != before[rel])
        self.assertEqual(sorted(said), changed)
        self.assertIn(fr.KEYS_FILE, changed)
        for rel in changed:
            if rel != fr.KEYS_FILE:
                self.assertEqual(plain[rel], before[rel].replace(b"Niko1221/Strata", b"kingdonb/Strata"), rel)       # the owner/repository replace, nothing more
                self.assertTrue(rel in fr.BAKE_FILES or rel.startswith(tuple(d + "/" for d in fr.BAKE_DIRS)), rel)
        for rel in fr.TRAIN_BAKE_FILES:
            self.assertEqual(plain[rel], before[rel], rel)                           # setup.py, strata_mcp.py and the docs page are a train's to bake
        keys = json.loads(plain[fr.KEYS_FILE])
        self.assertEqual([k["key_id"] for k in keys["keys"]], [UPSTREAM_KEY, MBP_RTX_KEY])
        fork_key = json.loads(before["tools/packaging/fork/feed-key.pub.json"])["keys"][0]
        expected = json.loads(before[fr.KEYS_FILE])
        expected["keys"].append(fork_key)
        self.assertEqual(json.loads(plain[fr.KEYS_FILE]), expected)                  # (as JSON: the plain bake writes this one file as text, so its line ends are the system's)
        self.assertIn(f'DEFAULT_FEED = "{LATEST}/strata-feed.json"'.encode(), plain["terminal/strata_cli/update_cmd.py"])
        self.assertIn(f'FEED="${{STRATA_FEED:-{LATEST}}}"'.encode(), plain["tools/packaging/install.sh"])
        self.assertIn(f"else {{ '{LATEST}' }}".encode(), plain["tools/packaging/install.ps1"])
        for rel, data in plain.items():
            if rel != fr.POLICY_MODULE and not rel.startswith("tools/fork/"):
                self.assertNotIn(fr.HOOK_MARK, data, rel)                            # no hook line anywhere
            self.assertNotIn(b"releases/download/wolf", data.replace(b"https://github.com/kingdonb/Strata/releases/download/wolf", b"") if rel.startswith("tools/fork/") else data, rel)
        for rel, text, count in fr.CHANNEL_SITES:
            self.assertEqual(plain[rel].count(text.encode()), count, rel)            # the channel stays "stable"
        for rel in before:
            if rel.startswith("terminal/data/"):
                self.assertEqual(plain[rel], before[rel], rel)                       # the package data is whole
        none, wolf_expected = self.plain_gates
        self.assertEqual((none.returncode, none.stdout.strip()), (0, "ok    this Terminal has no train policy"), none.stderr[-2000:])
        self.assertEqual(wolf_expected.returncode, 1, wolf_expected.stdout)


if __name__ == "__main__":
    unittest.main()
