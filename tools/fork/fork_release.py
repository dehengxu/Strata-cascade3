#!/usr/bin/env python3
"""The fork's release helper (kingdonb/Strata). docs/FORK.md, "Releasing from the fork", is the guide.

The tree keeps upstream's addresses and upstream's key, so it stays close to upstream and upstream's tests hold.
A fork release differs in two places only, and both are made here, at build time:

  bake TREE     Write the fork's release address and the fork's public feed key into a copy of the sources that is
                about to be packaged (the build box's checkout, never the checkout you work in). It is the same idea
                as tools/packaging/make_local_feed.py, which bakes a local address into install.sh.
  carry         Take the engine, drafter and shape-engine entries of upstream's signed feed into entry files for build-feed, with
                their addresses made absolute. The fork's feed then names upstream's packages where they are, with
                upstream's sizes and SHA-256; nothing of upstream's is built or uploaded again. Upstream's feed is
                checked against upstream's key first.
  sequence      Print the feed sequence of a fork release: upstream's sequence * 1000 + N, so it is higher than the
                one a PC accepted from upstream and stays below the fork's sequence on the next upstream release.

A release train is a second kind of fork release with rules of its own. Its data is tools/fork/trains/<name>.json (how
the release is built and what its feed may name) and <name>.policy.json (what its Terminal may offer and fetch). The
tree still holds nothing of it: `--train NAME` on the commands above writes it into the build's checkout or filters by
it, and without `--train` every command does exactly what it did before. The Wolf train is the first one
(.github/workflows/fork-wolf-release.yml runs these commands on a tag v<upstream version>-wolf.<N>):

  bake TREE --train NAME      The train's release address (a rolling release at a fixed tag, never releases/latest) and
                              that release's page where a Terminal names the releases page, the
                              train's public key beside upstream's (not the mbp.rtx key), the train's feed channel in
                              place of "stable", the policy file, the policy's one-line hooks, and the train's package
                              data (files left out, download sources switched off, texts that name a left-out model
                              rewritten). Every file of terminal/data needs a ruling in the train file, or the bake stops.
  carry --train NAME          Only the shape engines the train names; no main engine and no drafters.
  sequence --train NAME       Upstream's sequence * 1000 + the train's offset + N.
  tag TAG                     Read a train's tag (v0.2.35-wolf.3) into lines a workflow can use; refuse anything else.
  plan                        What one run of the train's workflow does: a release or a rehearsal, its tag, the systems built.
                              A rehearsal is always N = 0. A release stops here when the train's public key file is missing.
  audit RELEASE --train NAME  The gate before anything is published: the signed feed and the files beside it hold what
                              the train allows and nothing else. Every Control archive is opened: its keys, policy file,
                              policy module, hook lines, feed channel and package data are read from the bytes that are
                              about to be signed. One plain line per problem.
  notes --train NAME          The release notes, from the feed and the train's files only.

Nothing here reads a private key and nothing uploads. Standard library plus this tree's strata_control.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import urllib.parse
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "terminal") not in sys.path:
    sys.path.insert(0, str(ROOT / "terminal"))

UPSTREAM = "Niko1221/Strata"
FORK = "kingdonb/Strata"
FORK_KEY = ROOT / "tools" / "packaging" / "fork" / "feed-key.pub.json"
#: what a Control package and the one-line installers are made from (tools/packaging/package_terminal.py PAYLOAD)
BAKE_DIRS = ("terminal/strata_cli", "terminal/strata_control", "terminal/serve")
BAKE_FILES = ("terminal/strata.py", "tools/packaging/install.sh", "tools/packaging/install.ps1")
BAKE_SUFFIXES = {".py", ".html", ".js", ".mjs", ".sh", ".ps1", ".md", ".txt"}

#: the release trains: one <name>.json each (and <name>.policy.json beside it, which load_train does not take for a train)
TRAINS = ROOT / "tools" / "fork" / "trains"
#: three more files of a Control package that name upstream's release address (package_terminal.py INSTALLER_FILES, INSTALLER_TOOLS and PAYLOAD).
#: The mbp.rtx bake leaves them as they are, so its packages stay what they were; a train bakes them too.
TRAIN_BAKE_FILES = ("terminal/setup.py", "terminal/tools/strata_mcp.py", "docs/TERMINAL_LAUNCH.md")
#: where a Terminal names the feed channel it follows: (file, the exact text, how many times). Nothing sets the channel at run time, so a train's
#: channel is written here. A count that is off means upstream changed the place: the bake stops and this table is brought up to date by hand.
CHANNEL_SITES = (
    ("terminal/strata_control/updater.py", 'channel: str = "stable"', 1),
    ("terminal/strata_control/feed_models.py", 'channel="stable"', 1),
    ("terminal/strata_control/drafting_fetch.py", 'channel="stable"', 2),
)
#: where a Terminal names the releases page it sends a person to for another package (strata_control/engine_component.py wrong_make_notice,
#: strata_control/updater.py make_guard): (file, the name the address is given to). A train writes the page of its rolling release there:
#: the repository's whole list of releases shows the other train's installers first. The mbp.rtx bake leaves it.
RELEASES_PAGE_SITE = ("terminal/strata_control/engine_component.py", "RELEASES_URL")
#: the same thing said in any other baked file would be a place the table above does not know
_CHANNEL_ELSEWHERE = re.compile(rb"""channel\W{1,12}(?:str\W{1,6})?["']stable["']""")
#: the two functions of strata_control/feed.py that read a signed feed. They check the channel only when the caller names one, so a reader that
#: names none accepts any channel a trusted key signed (upstream's "stable" too: a train's Terminal trusts upstream's key).
FEED_READERS = ("fetch", "verify_and_parse")
#: the readers that name no channel and may stay so, each read and ruled on: (file, the function the call is in). Any other one stops the bake.
#: driver_floor.py reads the NVIDIA driver floor of the main engine's entries and nothing of a model (upstream v0.2.35).
CHANNEL_FREE = (("terminal/strata_control/driver_floor.py", "read"),)
#: the folder whose every file needs a ruling in a train's file (package.keep, package.remove or package.sources): package_terminal.py copies it whole
DATA_DIR = "terminal/data"
#: a doc of a Control package that the bake does not write and still reads, for commands that name a model family (package_terminal.py PAYLOAD)
TRAIN_READ_DOCS = ("docs/MANAGEMENT_PROTOCOL.md",)
#: `--family NAME` in a doc: the name is checked against the train's families
_FAMILY_FLAG = re.compile(r"""--family(?:[ \t]+|=)["'`]?([A-Za-z0-9][A-Za-z0-9._-]*)""")
#: the policy module and the file the bake writes beside it (terminal/strata_control/train_policy.py reads it; no file, no policy)
POLICY_MODULE = "terminal/strata_control/train_policy.py"
POLICY_FILE = "terminal/strata_control/train_policy.json"
KEYS_FILE = "terminal/strata_control/update_keys.json"
#: what marks a hook line that a bake wrote (train_policy.hook_line's text carries it)
HOOK_MARK = b"_strata_train_policy"
MAIN_GUARD = b'if __name__ == "__main__":'
FEED_NAME = "strata-feed.json"
SIG_NAME = FEED_NAME + ".sig"
MANIFEST_NAME = "install-manifest.txt"
INSTALLERS = ("install.sh", "install.ps1")
#: the members of a feed that are its header, not a list of packages (tools/packaging/feed_tool.py build_feed)
FEED_HEADER = frozenset({"schema_version", "feed", "channel", "sequence", "generated_at", "expires_at"})

_TRAIN_NAME = re.compile(r"[a-z][a-z0-9]{1,23}")
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_SHAPE = re.compile(r"[a-z][a-z0-9_]*")
#: no leading zeros anywhere: v00.2.35-wolf.1 would name an upstream tag that does not exist
_TAG = re.compile(r"v((?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*))?)-([a-z][a-z0-9]*)\.(0|[1-9]\d{0,3})")
_PRODUCT_VERSION = re.compile(r'^PRODUCT_VERSION = "([^"\n]+)"', re.M)


def _bake_targets(tree: Path, extra_files: tuple = ()):
    for name in BAKE_FILES + tuple(extra_files):
        if (tree / name).is_file():
            yield tree / name
    for folder in BAKE_DIRS:
        for p in sorted((tree / folder).rglob("*")):
            if not p.is_file() or p.suffix not in BAKE_SUFFIXES:
                continue
            if "fixtures" in p.parts or p.name.startswith("test_") or p.name.endswith("_test.py"):
                continue                                  # the tests and their recorded texts keep upstream's words
            yield p


def bake(tree: Path, *, force: bool = False, train: dict | None = None, pub: Path | None = None) -> list[str]:
    tree = tree.resolve()
    if not force:
        dirty = subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True)
        if dirty.returncode == 0 and dirty.stdout.strip():
            raise SystemExit(f"{tree} has uncommitted changes: bake a clean checkout made for the build (or pass --force)")
    if train is not None:
        return _bake_train(tree, train, pub)              # a train's own address, key, channel, policy, hooks and package data
    if (tree / POLICY_FILE).exists():                     # before the first write: this bake writes as it goes
        raise SystemExit(f"{tree} was baked for a release train ({POLICY_FILE} is there): bake a fresh checkout")
    changed = []
    for p in _bake_targets(tree):
        raw = p.read_bytes()
        new = raw.replace(UPSTREAM.encode(), FORK.encode())
        if new != raw:
            p.write_bytes(new)
            changed.append(str(p.relative_to(tree)))
    keys_path = tree / "terminal" / "strata_control" / "update_keys.json"
    keys = json.loads(keys_path.read_text(encoding="utf-8-sig"))
    fork_key = json.loads(FORK_KEY.read_text(encoding="utf-8"))["keys"][0]
    if fork_key["key_id"] not in {k["key_id"] for k in keys["keys"]}:
        keys["keys"].append(fork_key)                     # upstream's key stays: its engine packages carry its signature
        keys_path.write_text(json.dumps(keys, indent=2) + "\n", encoding="utf-8")
        changed.append("terminal/strata_control/update_keys.json")
    feed_line = (tree / "terminal" / "strata_cli" / "update_cmd.py").read_text(encoding="utf-8")
    want = f'DEFAULT_FEED = "https://github.com/{FORK}/releases/latest/download/strata-feed.json"'
    if want not in feed_line:
        raise SystemExit("bake did not find DEFAULT_FEED in terminal/strata_cli/update_cmd.py: upstream moved it; update tools/fork/fork_release.py")
    for name in ("tools/packaging/install.sh", "tools/packaging/install.ps1"):
        if f"https://github.com/{FORK}/releases/latest/download" not in (tree / name).read_text(encoding="utf-8"):
            raise SystemExit(f"bake did not find the release address in {name}: upstream moved it; update tools/fork/fork_release.py")
    return changed


# ---------------------------------------------------------------------------------------------- release trains: the data

def train_names(folder: Path | None = None) -> list[str]:
    """The trains this tree has: the <name>.json files of tools/fork/trains (a <name>.policy.json is a train's second file, not a train)."""
    return sorted(p.stem for p in (folder or TRAINS).glob("*.json") if "." not in p.stem)


def _inside(base: Path, rel) -> bool:
    """Is `rel` a plain relative path that stays inside `base` (no drive, no leading slash, no ..)?"""
    if not isinstance(rel, str) or not rel or "\\" in rel or rel.startswith("/") or ".." in rel.split("/"):
        return False
    return base.resolve() in (base / rel).resolve().parents


def load_train(name: str, folder: Path | None = None) -> dict:
    """The train file tools/fork/trains/<name>.json, checked: every field the commands below read is there and of the kind they expect. Everything
    wrong is said in one message, with the file's path. The result is the file's content plus `rolling_url` (the release folder the installers and
    `strata update` read) and `max_n` (the highest N a tag of the train may carry)."""
    folder = folder or TRAINS
    if not isinstance(name, str) or not _TRAIN_NAME.fullmatch(name):
        raise SystemExit(f"{name!r} is not a train name (lower-case letters and digits); this tree has: {', '.join(train_names(folder)) or 'none'}")
    path = folder / f"{name}.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise SystemExit(f"there is no release train {name!r}: {path} is missing; this tree has: {', '.join(train_names(folder)) or 'none'}") from None
    except ValueError as exc:
        raise SystemExit(f"{path} is not valid JSON ({exc})") from None
    if not isinstance(doc, dict):
        raise SystemExit(f"{path} must hold one JSON object")
    bad: list[str] = []
    release = doc.get("release") if isinstance(doc.get("release"), dict) else {}
    feed = doc.get("feed") if isinstance(doc.get("feed"), dict) else {}
    package = doc.get("package") if isinstance(doc.get("package"), dict) else {}
    if doc.get("train") != name:
        bad.append(f'"train" must be {name!r}, the file\'s own name')
    if not isinstance(doc.get("title"), str) or not doc.get("title", "").strip():
        bad.append('"title" must be the name people read')
    suffix = doc.get("tag_suffix")
    if not isinstance(suffix, str) or not re.fullmatch(r"[a-z][a-z0-9]*", suffix) or suffix == "mbp":
        bad.append('"tag_suffix" must be one lower-case word (and not mbp, which starts the other train\'s tags)')
    offset = doc.get("sequence_offset")
    if not isinstance(offset, int) or isinstance(offset, bool) or not 1 <= offset <= 998:
        bad.append('"sequence_offset" must be a whole number from 1 to 998 (the sequence is upstream\'s * 1000 + the offset + N)')
    channel = doc.get("channel")
    if not isinstance(channel, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", channel) or channel == "stable":
        bad.append('"channel" must be one lower-case word other than stable (upstream\'s and the mbp.rtx train\'s channel)')
    repository = release.get("repository")
    if not isinstance(repository, str) or not _REPOSITORY.fullmatch(repository):
        bad.append('"release.repository" must be owner/name')
    rolling = release.get("rolling_tag")
    if not isinstance(rolling, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", rolling) or rolling == "latest" or rolling.endswith("json"):
        bad.append('"release.rolling_tag" must be one lower-case word (not latest): the fixed tag whose release holds the newest files')
    for key in ("public_key", "policy"):
        if not _inside(ROOT, doc.get(key)):
            bad.append(f'"{key}" must be a path inside the repository, written from its top')
    shapes = feed.get("shapes")
    if not isinstance(shapes, list) or not shapes or not all(isinstance(s, str) and _SHAPE.fullmatch(s) for s in shapes) or len(set(shapes)) != len(shapes):
        bad.append('"feed.shapes" must list the model shapes whose engines the feed carries')
    for key in ("main_engine", "drafters", "mac_engines"):
        if not isinstance(feed.get(key), bool):
            bad.append(f'"feed.{key}" must be true or false')
    for key, what in (("main_engine", "the main engine"), ("drafters", "drafters")):
        if feed.get(key) is True:
            bad.append(f'"feed.{key}" is true, and this tool builds no train feed with {what}: carry and audit would have to learn it first')
    words = feed.get("refuse_in_names")
    if not isinstance(words, list) or not all(isinstance(w, str) and w and w == w.lower() for w in words):
        bad.append('"feed.refuse_in_names" must list, in lower case, the words no package name or address in the feed may hold')
    rows = doc.get("control")
    if not isinstance(rows, list) or not rows:
        bad.append('"control" must list the systems a Control package is built for')
    else:
        for row in rows:
            if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and re.fullmatch(r"[A-Za-z0-9._-]+", row.get(k) or "") for k in ("os", "target", "platform")):
                bad.append('every "control" row needs os (the runner), target (package_terminal.py --target) and platform (the feed\'s name)')
            elif row.get("rehearsal") not in ("always", "on-request"):
                bad.append(f'the "control" row for {row["platform"]} needs "rehearsal": "always" or "on-request"')
        if not any(isinstance(row, dict) and row.get("rehearsal") == "always" for row in rows):
            bad.append('one "control" row must have "rehearsal": "always", or a rehearsal builds nothing')
    remove = package.get("remove")
    if not isinstance(remove, list) or not all(_inside(ROOT, r) and r.startswith("terminal/") for r in remove):
        bad.append('"package.remove" must list paths under terminal/')
    sources = package.get("sources")
    if not isinstance(sources, dict):
        bad.append('"package.sources" must be an object: file -> what to change')
    else:
        for rel, rule in sources.items():
            if not _inside(ROOT, rel) or not rel.startswith("terminal/data/") or not rel.endswith("-sources.json"):
                bad.append(f'"package.sources": {rel!r} is not a terminal/data/*-sources.json file')
            elif not isinstance(rule, dict) or len(rule) != 1 or not (isinstance(rule.get("set"), dict) and rule["set"]
                                                                      or isinstance(rule.get("keep_hosts"), list) and rule["keep_hosts"]
                                                                      and all(isinstance(h, str) and h for h in rule["keep_hosts"])):
                bad.append(f'"package.sources": {rel} needs either "set" (values to write) or "keep_hosts" (the hosts whose sources stay)')
    keep = package.get("keep")
    if not isinstance(keep, list) or not keep or not all(_inside(ROOT, r) and r.startswith(DATA_DIR + "/") for r in keep) or len(set(keep)) != len(keep):
        bad.append(f'"package.keep" must list the files of {DATA_DIR}/ a package of the train keeps, each once')
    elif isinstance(remove, list) and isinstance(sources, dict):
        for rel in keep:
            if rel in sources or any(isinstance(r, str) and (rel == r or rel.startswith(r + "/")) for r in remove):
                bad.append(f'"package.keep": {rel} is also in "package.remove" or "package.sources": one ruling per file')
    replace = package.get("replace", {})
    if not isinstance(replace, dict):
        bad.append('"package.replace" must be an object: file -> a list of [the exact text, the text to write in its place]')
    else:
        for rel, pairs in replace.items():
            if not _inside(ROOT, rel):
                bad.append(f'"package.replace": {rel!r} is not a path inside the repository, written from its top')
            elif not isinstance(pairs, list) or not pairs or not all(
                    isinstance(pair, list) and len(pair) == 2 and all(isinstance(t, str) and "\n" not in t and "\r" not in t for t in pair)
                    and pair[0].strip() and pair[0] != pair[1] for pair in pairs):
                bad.append(f'"package.replace": {rel} needs a list of [the exact text, the text to write in its place], each within one line')
    if bad:
        raise SystemExit(f"{path}: " + "; ".join(bad))
    out = dict(doc)
    out["rolling_url"] = f"https://github.com/{repository}/releases/download/{rolling}"
    out["max_n"] = 999 - offset
    return out


def load_policy(train: dict) -> tuple[bytes, dict]:
    """The train's policy file as (its exact bytes, its content). The bake copies the bytes; the notes and the audit read the families and the
    network rules. Checked here: it is this train's, every family has a title, and the families' shapes are the feed's shapes, so that the feed
    never carries an engine for a family the Terminal does not offer, and the Terminal never offers a family the feed has no engine for."""
    path = ROOT / train["policy"]
    try:
        raw = path.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except OSError:
        raise SystemExit(f"the {train['train']} train's policy file {path} is missing") from None
    except ValueError as exc:
        raise SystemExit(f"{path} is not valid JSON ({exc})") from None
    families = doc.get("families") if isinstance(doc, dict) else None
    if not isinstance(doc, dict) or doc.get("train") != train["train"]:
        raise SystemExit(f'{path} is not the {train["train"]} train\'s policy ("train" must be {train["train"]!r})')
    if not isinstance(families, list) or not families or not all(isinstance(f, dict) and isinstance(f.get("title"), str) and f["title"].strip() for f in families):
        raise SystemExit(f'{path}: "families" must list the model families the train offers, each with a title')
    named = {f["shape"] for f in families if isinstance(f.get("shape"), str)}
    if named and named != set(train["feed"]["shapes"]):
        raise SystemExit(f"{path} names the shapes {sorted(named)} and {TRAINS / (train['train'] + '.json')} the shapes {sorted(train['feed']['shapes'])}: "
                         "the two files must agree, or the feed and the Terminal disagree about what is offered")
    return raw, doc


def read_public_key(path: Path) -> dict:
    """The one public key of a file made by `feed_tool.py keygen` (feed-key.pub.json), as {"alg", "key_id", "public"}; refused when it is not exactly one valid key."""
    from strata_control import signing
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"the public key file {path} cannot be read ({type(exc).__name__})") from None
    entries = doc.get("keys") if isinstance(doc, dict) else doc
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
        raise SystemExit(f"{path} must hold exactly one public key (the feed-key.pub.json that `feed_tool.py keygen` writes)")
    if "seed" in entries[0]:
        raise SystemExit(f"{path} holds a secret key: only the public file (feed-key.pub.json) belongs here")
    try:
        key_id, _ = signing.parse_public(entries[0])
    except signing.SignatureError as exc:
        raise SystemExit(f"{path}: {exc}") from None
    return {"alg": entries[0]["alg"], "key_id": key_id, "public": entries[0]["public"]}


def train_public_key(train: dict, pub: Path | None = None) -> dict:
    """The key a train's feed is signed with: the file the train names, or `pub` (a rehearsal's throwaway key, a test's). Never the mbp.rtx key:
    a machine of one train must not accept the other train's feed."""
    path = Path(pub) if pub is not None else ROOT / train["public_key"]
    if pub is None and not path.is_file():
        raise SystemExit(f"the {train['train']} train has no public key yet: {train['public_key']} is missing. Make the key pair once, on a machine you trust: "
                         "`python tools/packaging/feed_tool.py keygen --out KEYDIR` (KEYDIR outside any git checkout), copy KEYDIR/feed-key.pub.json "
                         f"to {train['public_key']} and commit it. KEYDIR/feed-key.json is the secret: it goes into the release environment's secret, "
                         "never into the repository. (A rehearsal or a test names a throwaway public key with --pub FILE.)")
    key = read_public_key(path)
    if FORK_KEY.is_file() and key["key_id"] == read_public_key(FORK_KEY)["key_id"]:
        raise SystemExit(f"{path} is the mbp.rtx train's key ({key['key_id']}): the {train['train']} train needs a key of its own")
    return key


# ---------------------------------------------------------------------------------------------- release trains: the bake

class _Checkout:
    """The files of the checkout being baked, with the changes made so far kept in memory. Nothing is written before every step has passed its
    checks, so a bake that stops leaves the checkout as it was."""

    def __init__(self, root: Path):
        self.root = root
        self.new: dict[str, bytes] = {}
        self.gone: list[str] = []

    def read(self, rel: str) -> bytes:
        if rel in self.new:
            return self.new[rel]
        try:
            return (self.root / rel).read_bytes()
        except OSError:
            raise SystemExit(f"bake did not find {rel}: upstream moved it; update tools/fork/fork_release.py") from None

    def write(self, rel: str, data: bytes) -> None:
        if rel in self.new or not (self.root / rel).is_file() or data != (self.root / rel).read_bytes():
            self.new[rel] = data

    def apply(self) -> list[str]:
        for rel, data in self.new.items():
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_bytes(data)
        for rel in self.gone:
            path = self.root / rel
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        return list(self.new) + [f"{rel} (removed)" for rel in self.gone]


def _policy_module(tree: Path):
    """terminal/strata_control/train_policy.py, imported from this tool's own tree. It owns the table of hook places (HOOK_SITES) and the text of a
    hook line (hook_line), so the bake and the module's self-test cannot drift apart. A bake of another checkout is refused when that checkout
    carries a different module, because the table read here would not be the one that ships."""
    ours, theirs = ROOT / POLICY_MODULE, tree / POLICY_MODULE
    if not theirs.is_file():
        raise SystemExit(f"{tree} has no {POLICY_MODULE}: a train's Terminal needs the policy module")
    if tree != ROOT and (not ours.is_file() or ours.read_bytes() != theirs.read_bytes()):
        raise SystemExit(f"{theirs} differs from this tool's own {POLICY_MODULE}: run the bake with the fork_release.py of the checkout being baked")
    return _own_policy_module()


def _own_policy_module():
    """This tool's own tree's policy module (the audit reads its table of hook places to check an archive against)."""
    if not (ROOT / POLICY_MODULE).is_file():
        raise SystemExit(f"this tree has no {POLICY_MODULE}: a train's Terminal needs the policy module")
    from strata_control import train_policy
    return train_policy


def rolling_page(train: dict) -> str:
    """The page of a train's rolling release: where a person finds the train's own files, and no other train's."""
    return f"https://github.com/{train['release']['repository']}/releases/tag/{train['release']['rolling_tag']}"


def _releases_page_texts(train: dict) -> tuple[str, str]:
    """The line of RELEASES_PAGE_SITE's file that names the releases page: (as the owner/repository rewrite leaves it, as a Terminal of the
    train has it). The bake writes the second in place of the first, and the audit looks for the second in every archive."""
    name = RELEASES_PAGE_SITE[1]
    return f'{name} = "https://github.com/{train["release"]["repository"]}/releases"', f'{name} = "{rolling_page(train)}"'


def _addressed(raw: bytes, train: dict) -> bytes:
    """`raw` with a train's owner/repository and release address in place of upstream's: the first rewrite of every baked file."""
    repository = train["release"]["repository"]
    latest = f"https://github.com/{repository}/releases/latest/download"
    return raw.replace(UPSTREAM.encode(), repository.encode()).replace(latest.encode(), train["rolling_url"].encode())


def _hook_sites(tree: Path) -> list[tuple[str, str, str]]:
    """(file, where, the line to insert) for every hook of the policy module."""
    module = _policy_module(tree)
    return [(str(site["file"]), str(site["where"]), module.hook_line(site["hook"])) for site in module.HOOK_SITES]


def _insert_hook(raw: bytes, where: str, line: str, rel: str) -> bytes:
    """`raw` with the hook line added at "eof" (the end of the file) or "before_main" (right before the last `if __name__ == "__main__":` line)."""
    if not isinstance(line, str) or not line.strip() or "\n" in line or "\r" in line or "train_policy" not in line:
        raise SystemExit(f"the hook line for {rel} is not one line that calls train_policy: {line!r}")
    if HOOK_MARK in raw:
        raise SystemExit(f"{rel} already carries a train policy hook: this checkout was baked before; bake a fresh one")
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    text = line.encode("utf-8") + newline
    if where == "eof":
        return raw + (b"" if not raw or raw.endswith(b"\n") else newline) + text
    if where == "before_main":
        lines = raw.splitlines(keepends=True)
        at = [i for i, one in enumerate(lines) if one.rstrip(b"\r\n") == MAIN_GUARD]
        if not at:
            raise SystemExit(f'bake did not find the line `{MAIN_GUARD.decode()}` in {rel}: upstream changed how the file starts; '
                             "the train's hook needs a new place (terminal/strata_control/train_policy.py HOOK_SITES)")
        lines.insert(at[-1], text)
        return b"".join(lines)
    raise SystemExit(f'the hook for {rel} is to go "{where}": this tool knows "eof" and "before_main"')


def _parsed(rel: str, data: bytes) -> ast.Module:
    """A Python file as a syntax tree (SyntaxError or ValueError when it is not one)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                   # upstream's own SyntaxWarnings are not this tool's news
        return ast.parse(data, rel)


def _hook_problem(rel: str, data: bytes, line: str, tree: ast.Module | None = None) -> str | None:
    """What is wrong with a Python file's hook line as code; None when it is live. The line must be there once and be top-level code. A line that
    landed inside a string (a script template with its own `if __name__ == "__main__":` line) or inside a block compiles and never runs, so
    the text checks and the compile check both pass it. `tree` is the file already parsed, when the caller has it."""
    at = [number for number, one in enumerate(data.splitlines(), 1) if one == line.encode("utf-8")]
    if len(at) != 1:
        return f"the hook line is in {rel} {len(at)} times, not once"
    try:
        tree = tree if tree is not None else _parsed(rel, data)
    except (SyntaxError, ValueError) as exc:
        return f"{rel} is not valid Python ({type(exc).__name__}), so its hook line cannot run"
    live = any(isinstance(node, ast.ImportFrom) and node.lineno == at[0] and node.level == 0 and node.module == "strata_control"
               and any(alias.name == "train_policy" for alias in node.names) for node in tree.body)
    return None if live else f"the hook line in {rel} is not top-level code (it landed inside a string or a block)"


def _channel_free_reads(rel: str, data: bytes, tree: ast.Module | None = None) -> list[tuple[str, int]]:
    """(the function the call is in, its line) for every call in this Python file that reads the signed feed and names no channel: a call of
    fetch or verify_and_parse on the feed module (feedmod, feed, or the name the file imports it under) with no `channel=` and no `**` keywords.
    A channel given as None or "" is no channel. `tree` is the file already parsed, when the caller has it."""
    if b"feed" not in data or not any(reader.encode() in data for reader in FEED_READERS):
        return []                                         # the file names neither the feed module nor one of its two readers
    try:
        tree = tree if tree is not None else _parsed(rel, data)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise SystemExit(f"{rel} cannot be read as Python ({type(exc).__name__}), so its feed readers cannot be checked; nothing was written") from None
    modules, bare = {"feedmod", "feed"}, set()            # the names the feed module goes by here, and its readers imported by name
    calls: list[tuple[str, ast.Call]] = []
    todo: list[tuple[ast.AST, str]] = [(tree, "")]
    while todo:                                           # a loop, not recursion: setup.py has expressions deeper than the recursion limit
        node, inside = todo.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Call):
                calls.append((inside, child))
            elif isinstance(child, ast.ImportFrom):
                module = child.module or ""
                for alias in child.names:
                    if alias.name == "feed" and module in ("", "strata_control"):
                        modules.add(alias.asname or alias.name)
                    elif alias.name in FEED_READERS and module.rsplit(".", 1)[-1] == "feed":
                        bare.add(alias.asname or alias.name)
            elif isinstance(child, ast.Import):
                modules.update(alias.asname for alias in child.names if alias.asname and alias.name.rsplit(".", 1)[-1] == "feed")
            todo.append((child, child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else inside))
    found: list[tuple[str, int]] = []
    for inside, call in calls:
        func = call.func
        reads = (isinstance(func, ast.Attribute) and func.attr in FEED_READERS
                 and (isinstance(func.value, ast.Name) and func.value.id in modules or isinstance(func.value, ast.Attribute) and func.value.attr in modules)
                 or isinstance(func, ast.Name) and func.id in bare)
        named = any(k.arg is None or k.arg == "channel" and not (isinstance(k.value, ast.Constant) and not k.value.value) for k in call.keywords)
        if reads and not named:
            found.append((inside, call.lineno))
    return sorted(found, key=lambda one: one[1])


def _family_commands(text: str, policy: dict) -> list[str]:
    """The `--family NAME` commands of a doc whose NAME is not a family of the train. The rule is the allow-list: any name but the train's own is
    reported. One exception keeps a placeholder readable: a word in capitals (`--family NAME`) passes unless the policy lists it as left out."""
    allowed = {str(f.get("id") or "").lower() for f in policy.get("families", []) if isinstance(f, dict)} - {""}
    excluded = {str(x).lower() for x in policy.get("excluded", []) if isinstance(x, str)}
    found = []
    for hit in _FAMILY_FLAG.finditer(text):
        word = hit.group(1).rstrip(".")
        if word.lower() in allowed or word.isupper() and word.lower() not in excluded:
            continue
        found.append(hit.group(0))
    return found


def _compiles(rel: str, data: bytes, what: str = "with the train's hook line in it") -> ast.Module:
    """Stop unless this Python file compiles as the bake is about to write it (`what` says after which change); the file parsed, for the
    checks that follow."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                   # upstream's own SyntaxWarnings are not this step's news
        try:
            tree = ast.parse(data, rel)
            compile(tree, rel, "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as exc:
            raise SystemExit(f"{rel} is not valid Python {what} (line {getattr(exc, 'lineno', None)}: {getattr(exc, 'msg', exc)}); "
                             "nothing was written") from None
    return tree


def _switch_sources(raw: bytes, rule: dict, rel: str) -> bytes:
    """One terminal/data/*-sources.json with a train's rule applied: {"set": {...}} writes those values over the file's own (the release switch
    `released`, the `sources` list); {"keep_hosts": [...]} keeps the sources hosted there and drops the others. The note stays."""
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
    except ValueError as exc:
        raise SystemExit(f"{rel} is not valid JSON ({exc})") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("sources"), list):
        raise SystemExit(f"{rel} has no list of sources any more: upstream changed the file; update the train's package.sources")
    if "set" in rule:
        unknown = sorted(k for k in rule["set"] if k not in doc)
        if unknown:
            raise SystemExit(f"{rel} has no {' or '.join(repr(k) for k in unknown)} to set: upstream changed the file's switches; update the train's package.sources")
        doc.update(rule["set"])
    else:
        hosts = {h.lower() for h in rule["keep_hosts"]}
        kept = [s for s in doc["sources"] if isinstance(s, dict) and (urllib.parse.urlparse(str(s.get("base") or "")).hostname or "") in hosts]
        if not kept:
            raise SystemExit(f"{rel} has no source on {', '.join(sorted(hosts))}: the family would have nowhere to download from; update the train's package.sources")
        doc["sources"] = kept
    return (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def _bake_train(tree: Path, train: dict, pub: Path | None) -> list[str]:
    name, repository, channel = train["train"], train["release"]["repository"], train["channel"]
    rolling = train["rolling_url"]
    if (tree / POLICY_FILE).exists():
        raise SystemExit(f"{tree} was baked before ({POLICY_FILE} is there): bake a fresh checkout, never the same one twice")
    key = train_public_key(train, pub)
    policy_bytes, policy = load_policy(train)
    hooks = _hook_sites(tree)                             # read before anything is written: the module must not see a half-made policy
    work = _Checkout(tree)

    # 1. the owner/repository, then the release address: the rolling release of the train, never releases/latest (that one is the mbp.rtx train's)
    targets = [p.relative_to(tree).as_posix() for p in _bake_targets(tree, TRAIN_BAKE_FILES)]
    for rel in targets:
        raw = work.read(rel)
        new = _addressed(raw, train)
        if rel in ("tools/packaging/install.sh", "tools/packaging/install.ps1"):
            new = new.replace(b'(the "latest" release\'s files)', f'(the "{train["release"]["rolling_tag"]}" release\'s files)'.encode())   # the installer's own words about its address
        work.write(rel, new)
    for rel, want in (("terminal/strata_cli/update_cmd.py", f'DEFAULT_FEED = "{rolling}/{FEED_NAME}"'),
                      ("tools/packaging/install.sh", f'FEED="${{STRATA_FEED:-{rolling}}}"'),
                      ("tools/packaging/install.ps1", f"else {{ '{rolling}' }}"),
                      ("docs/TERMINAL_LAUNCH.md", f"{rolling}/install.sh"),
                      ("docs/TERMINAL_LAUNCH.md", f"{rolling}/install.ps1"),
                      ("terminal/setup.py", f'PREBUILT_URL = "{rolling}/"')):
        if want.encode() not in work.read(rel):
            raise SystemExit(f"bake did not find the release address in {rel} (it should now read `{want}`): upstream moved it; update tools/fork/fork_release.py")
    stale = re.compile(rb"github\.com/(?:" + re.escape(UPSTREAM.encode()) + rb"|" + re.escape(repository.encode()) + rb")/releases/latest")
    for rel in targets:
        if stale.search(work.read(rel)):
            raise SystemExit(f"{rel} still names a releases/latest address after the bake: upstream wrote it in a new way; update tools/fork/fork_release.py")
    # ... and the releases page a Terminal sends a person to: the rolling release's own page. The repository's whole list of releases is the
    # other train's too, so no baked file may still name it.
    page_rel, (page_old, page_new) = RELEASES_PAGE_SITE[0], _releases_page_texts(train)
    raw = work.read(page_rel)
    if raw.count(page_old.encode()) != 1:
        raise SystemExit(f"bake expected `{page_old}` once in {page_rel} and found it {raw.count(page_old.encode())} times: upstream changed where a Terminal "
                         "names the releases page; read the file and update RELEASES_PAGE_SITE in tools/fork/fork_release.py")
    work.write(page_rel, raw.replace(page_old.encode(), page_new.encode()))
    whole_list = re.compile(rb"github\.com/" + re.escape(repository.encode()) + rb"/releases(?!/[\w-]|[\w-])")
    for rel in targets:
        if whole_list.search(work.read(rel)):
            raise SystemExit(f"{rel} still names the repository's whole releases page after the bake (the {name} train's own is {rolling_page(train)}): "
                             "upstream wrote it in a new place; read it and update tools/fork/fork_release.py")

    # 2. the keys a Terminal of the train trusts: upstream's (its engine packages carry its signature) and the train's. Not the mbp.rtx key.
    keys = json.loads(work.read(KEYS_FILE).decode("utf-8-sig"))
    have = [k.get("key_id") for k in keys.get("keys", [])]
    other = read_public_key(FORK_KEY)["key_id"] if FORK_KEY.is_file() else None
    if other in have or key["key_id"] in have:
        raise SystemExit(f"{tree}/{KEYS_FILE} already holds a fork key: this checkout was baked before; bake a fresh one")
    keys["keys"].append(key)
    work.write(KEYS_FILE, (json.dumps(keys, indent=2) + "\n").encode("utf-8"))

    # 3. the feed channel: a Terminal of the train refuses a "stable" feed (upstream's, the mbp.rtx train's), and their Terminals refuse this one
    listed = {rel for rel, _, _ in CHANNEL_SITES}
    for rel, text, count in CHANNEL_SITES:
        raw = work.read(rel)
        if raw.count(text.encode()) != count or raw.count(b'"stable"') + raw.count(b"'stable'") != count:
            raise SystemExit(f"bake expected `{text}` {count} time(s) in {rel} and no other \"stable\" there: upstream changed where the feed channel is named; "
                             "read the file and update CHANNEL_SITES in tools/fork/fork_release.py")
        work.write(rel, raw.replace(text.encode(), text.replace('"stable"', f'"{channel}"').encode()))
    for rel in targets:
        if rel.endswith(".py") and rel not in listed and _CHANNEL_ELSEWHERE.search(work.read(rel)):
            raise SystemExit(f"{rel} names the \"stable\" feed channel and CHANNEL_SITES does not know the place: read it and decide whether the train needs it rewritten "
                             "(tools/fork/fork_release.py)")

    # 4. the policy file, byte for byte, and the one-line hooks that make upstream's files ask the policy module
    work.write(POLICY_FILE, policy_bytes)
    seen: set[str] = set()
    trees: dict[str, ast.Module] = {}
    for rel, where, line in hooks:
        if not _inside(tree, rel) or rel in seen:
            raise SystemExit(f"the policy module's HOOK_SITES names {rel!r} twice or outside the checkout")
        seen.add(rel)
        if not (tree / rel).is_file():
            raise SystemExit(f"bake did not find {rel}, where the train's hook goes: upstream moved or removed it; the hook needs a new place ({POLICY_MODULE} HOOK_SITES)")
        new = _insert_hook(work.read(rel), where, line, rel)
        if rel.endswith(".py"):
            trees[rel] = _compiles(rel, new)
            dead = _hook_problem(rel, new, line, trees[rel])
            if dead:
                raise SystemExit(f"{dead}; nothing was written")
        work.write(rel, new)
    # ... and the channel once more, now that every file has its last text: a reader of the feed that names no channel at all takes any feed a
    # trusted key signed, upstream's "stable" one too. The files the bake rewrites and the files it hooks are read.
    for rel in dict.fromkeys(targets + sorted(seen)):
        for inside, lineno in (_channel_free_reads(rel, work.read(rel), trees.get(rel)) if rel.endswith(".py") else ()):
            if (rel, inside) not in CHANNEL_FREE:
                raise SystemExit(f"{rel} reads the feed without a channel (line {lineno}{', in ' + inside if inside else ''}): decide whether a train's Terminal may, "
                                 "and add it to CHANNEL_SITES or CHANNEL_FREE in tools/fork/fork_release.py")

    # 5. the package data: files a Terminal of the train has no use for, and the download sources of families it does not offer.
    #    package_terminal.py copies terminal/data whole, so every file there needs a ruling: a new file of upstream's stops the bake.
    package = train["package"]
    for rel, rule in package["sources"].items():
        work.write(rel, _switch_sources(work.read(rel), rule, rel))
    for rel in package["remove"]:
        if not (tree / rel).exists():
            raise SystemExit(f"the {name} train leaves out {rel}, which is not in the checkout: upstream moved or removed it; update the train's package.remove")
        if any(other_rel == rel or other_rel.startswith(rel + "/") for other_rel in work.new):
            raise SystemExit(f"the {name} train both changes and leaves out {rel}: its file is wrong")
        work.gone.append(rel)
    for rel in package["keep"]:
        if not (tree / rel).is_file():
            raise SystemExit(f"the {name} train keeps {rel}, which is not a file of the checkout: upstream moved or removed it; update the train's package.keep")
    for path in sorted((tree / DATA_DIR).rglob("*")):
        rel = path.relative_to(tree).as_posix()
        if path.is_dir() and not path.is_symlink() or data_ruling(train, rel):
            continue
        raise SystemExit(f"the {name} train has no ruling on {rel}: read what it is, then add it to package.keep or package.remove in "
                         f"tools/fork/trains/{name}.json (a file made from a model the train leaves out is left out)")

    # 6. the words of the package: example commands and sentences that name a model the train leaves out are rewritten, each exact text found
    #    once. Only commands are checked afterwards (`--family NAME`); no check reads the other words of a file.
    for rel, pairs in package.get("replace", {}).items():
        if rel not in targets:
            raise SystemExit(f"the {name} train rewrites text in {rel}, which is not a file the bake writes: update the train's package.replace")
        raw = work.read(rel)
        for old, new in pairs:
            if raw.count(old.encode("utf-8")) != 1:
                raise SystemExit(f"bake expected `{old}` once in {rel} and found it {raw.count(old.encode('utf-8'))} times: upstream changed the text; "
                                 "read the file and update the train's package.replace")
            raw = raw.replace(old.encode("utf-8"), new.encode("utf-8"))
        if rel.endswith(".py"):
            _compiles(rel, raw, "after the train's package.replace rows")   # a row that breaks a program's file stops here, with nothing written
        work.write(rel, raw)
    for rel in [r for r in targets if r.endswith(".md")] + [r for r in TRAIN_READ_DOCS if (tree / r).is_file()]:
        named = _family_commands(work.read(rel).decode("utf-8", errors="replace"), policy)
        if named:
            raise SystemExit(f"{rel} is part of the package and still tells the reader to run `{named[0]}` ({len(named)} such command(s)): "
                             f"the {name} train does not offer that family; add the text to the train's package.replace")
    return work.apply()


def data_ruling(train: dict, rel: str) -> str | None:
    """How a train rules on one file of terminal/data (a path from the repository's top): "keep", "sources" (kept, with its download sources
    switched), "remove", or None when the train's file says nothing about it."""
    package = train["package"]
    if rel in package["keep"]:
        return "keep"
    if rel in package["sources"]:
        return "sources"
    if any(rel == r or rel.startswith(r + "/") for r in package["remove"]):
        return "remove"
    return None


# ---------------------------------------------------------------------------------------------- upstream's feed, carried

def carry(feed_path: Path, sig_path: Path, tag: str, out: Path, *, skip_platforms: tuple | None = None, train: dict | None = None,
          trusted: dict | None = None) -> dict:
    """`trusted` ({key_id: public key bytes}) stands in for upstream's key in a test; nothing on the command line sets it."""
    from strata_control import feed as feedmod, signing
    payload, sig = feed_path.read_bytes(), sig_path.read_bytes()
    if train is not None and trusted is None and (ROOT / POLICY_FILE).exists():
        raise SystemExit("carry checks upstream's feed against upstream's key alone: run it from a checkout that was not baked (this one trusts a train's key too)")
    upstream_keys = dict(trusted) if trusted is not None else {k: v for k, v in signing.load_trusted_keys(environ={}).items()}
    feedmod.verify_and_parse(payload, sig, source=str(feed_path), trusted=upstream_keys)     # raises when the signature is not upstream's
    doc = json.loads(payload)
    base = f"https://github.com/{UPSTREAM}/releases/download/{tag}/"
    if train is not None:
        return _carry_train(doc, base, out, train, skip_platforms)
    if skip_platforms is None:
        skip_platforms = ("macos-arm64",)
    done = {"engine": [], "drafters": [], "shapes": [], "skipped": []}
    # shape_engines (0.2.18): the engine programs of models with a shape of their own (Hy4-Flash); build-feed takes them with --shapes
    for member, where in (("engine", "engine"), ("drafters", "drafters"), ("shape_engines", "shapes")):
        folder = out / where
        folder.mkdir(parents=True, exist_ok=True)
        for e in (doc.get(member) or {}).get("packages", []):
            if member in ("engine", "shape_engines") and e.get("platform") in skip_platforms:
                done["skipped"].append(f"{e['platform']} {e.get('backend')} {e.get('version')}")
                continue
            e = dict(e)
            if "://" not in e["url"]:
                e["url"] = base + e["url"]
            name = e["url"].rsplit("/", 1)[1]
            (folder / (name + ".entry.json")).write_text(json.dumps(e, indent=1) + "\n", encoding="utf-8")
            done[where].append(name)
    done["upstream_sequence"] = doc["sequence"]
    return done


def _packages(doc: dict, member: str) -> list:
    value = doc.get(member)
    found = value.get("packages") if isinstance(value, dict) else None
    return found if isinstance(found, list) else []


def _carry_train(doc: dict, base: str, out: Path, train: dict, skip_platforms: tuple | None) -> dict:
    """A train's carry: entry files for the shape engines whose shape the train names, on every system upstream lists (the Mac's too when the train
    says so), and for nothing else. The summary says what was left out, so the release's log shows it."""
    shapes = train["feed"]["shapes"]
    if skip_platforms is None:
        skip_platforms = () if train["feed"]["mac_engines"] else ("macos-arm64",)
    folder = out / "shapes"
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.glob("*.entry.json")):
        raise SystemExit(f"{folder} already holds entry files: carry into an empty folder, or an entry of an earlier run ends up in the feed")
    done = {"engine": [], "drafters": [], "shapes": [], "skipped": [], "train": train["train"]}
    carried: dict[str, int] = {s: 0 for s in shapes}
    other: dict[str, int] = {}
    entries: list[tuple[str, dict]] = []
    for e in _packages(doc, "shape_engines"):
        shape = e.get("shape")
        if shape not in shapes:
            other[str(shape)] = other.get(str(shape), 0) + 1
            continue
        if e.get("platform") in skip_platforms:
            done["skipped"].append(f"{shape} {e['platform']} {e.get('backend')} {e.get('version')}")
            continue
        e = dict(e)
        if "://" not in e["url"]:
            e["url"] = base + e["url"]
        name = e["url"].rsplit("/", 1)[1]
        if name in done["shapes"]:
            raise SystemExit(f"upstream's feed lists {name} twice: one entry file would replace the other")
        entries.append((name, e))
        done["shapes"].append(name)
        carried[shape] += 1
    fork_shapes = set(train["feed"].get("fork_shapes") or ())
    missing = [s for s in shapes if not carried[s] and s not in fork_shapes]
    if missing:
        raise SystemExit(f"upstream's feed has no engine for the shape {', '.join(missing)}: the {train['train']} train would offer a model that cannot run")
    for name, e in entries:                               # written only now: a carry that stops leaves no entry file behind
        (folder / (name + ".entry.json")).write_text(json.dumps(e, indent=1) + "\n", encoding="utf-8")
    done["carried"] = carried
    done["left_out"] = {"engine": len(_packages(doc, "engine")), "drafters": len(_packages(doc, "drafters")), "shapes": dict(sorted(other.items())),
                        "members": sorted(k for k in doc if k not in FEED_HEADER and k not in ("engine", "drafters", "shape_engines"))}
    done["upstream_sequence"] = doc["sequence"]
    return done


# ---------------------------------------------------------------------------------------------- sequence, tag, plan

def train_sequence(train: dict, upstream_sequence: int, n: int) -> int:
    """The feed sequence of the train's release N on an upstream release: upstream's * 1000 + the train's offset + N. It is above the mbp.rtx train's
    on the same base (upstream's * 1000 + N) for as long as that train's N stays below the offset, and below every fork sequence on the next upstream
    release. N is 0 for a rehearsal, which is never published."""
    if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= train["max_n"]:
        raise SystemExit(f"N is 1 to {train['max_n']} for the {train['train']} train (0 is a rehearsal's)")
    if not isinstance(upstream_sequence, int) or isinstance(upstream_sequence, bool) or upstream_sequence < 0:
        raise SystemExit("upstream's feed has no usable sequence")
    return upstream_sequence * 1000 + train["sequence_offset"] + n


def parse_tag(tag: str, train: dict | None = None, *, rehearsal: bool = False, folder: Path | None = None) -> dict:
    """A train's tag, v<upstream version>-<the train's suffix>.<N>, as {"tag", "train", "upstream_version", "upstream_tag", "n", ...}; anything else is
    refused in plain words. With `train` the tag must be that train's. N is 1 or more for a release; 0 is allowed only for a rehearsal."""
    found = _TAG.fullmatch(tag) if isinstance(tag, str) else None
    if not found:
        raise SystemExit(f"{tag!r} is not a train's tag: it must read v<upstream version>-<train>.<N>, for example v0.2.35-wolf.3")
    version, suffix, n = found.group(1), found.group(2), int(found.group(3))
    if train is None:
        for name in train_names(folder):
            candidate = load_train(name, folder)
            if candidate["tag_suffix"] == suffix:
                train = candidate
                break
        else:
            raise SystemExit(f"{tag!r} names no train of this tree (-{suffix}.): the trains are {', '.join(train_names(folder)) or 'none'}")
    elif train["tag_suffix"] != suffix:
        raise SystemExit(f"{tag!r} is not a tag of the {train['train']} train (its tags read v<upstream version>-{train['tag_suffix']}.<N>)")
    if n > train["max_n"] or (n == 0 and not rehearsal):
        raise SystemExit(f"{tag!r}: N is 1 to {train['max_n']} for the {train['train']} train (0 is a rehearsal's and is never released)")
    return {"tag": tag, "train": train["train"], "upstream_version": version, "upstream_tag": f"v{version}", "n": n, "channel": train["channel"],
            "repository": train["release"]["repository"], "rolling_tag": train["release"]["rolling_tag"], "rolling_url": train["rolling_url"],
            "public_key": train["public_key"]}


def product_version(tree: Path) -> str:
    """PRODUCT_VERSION of terminal/strata_cli/__init__.py in `tree`, read as text (the tree may be another checkout than this tool's)."""
    path = Path(tree) / "terminal" / "strata_cli" / "__init__.py"
    try:
        found = _PRODUCT_VERSION.search(path.read_text(encoding="utf-8"))
    except OSError:
        found = None
    if not found:
        raise SystemExit(f"{path} names no PRODUCT_VERSION: is {tree} a Strata checkout?")
    return found.group(1)


def check_base(info: dict, tree: Path) -> None:
    """Stop when the tag's base is not the tree's version: a tag v0.2.35-wolf.1 on a commit that is still 0.2.34 would carry upstream's 0.2.35 engines
    with a 0.2.34 Terminal."""
    have = product_version(tree)
    if have != info["upstream_version"]:
        raise SystemExit(f"the tag {info['tag']} says upstream {info['upstream_version']}, and this tree is Strata {have} (terminal/strata_cli/__init__.py): "
                         "tag the commit that has that upstream release merged, or name the tag after this tree's version")


def plan(train: dict, *, event: str, ref_type: str, ref_name: str, tree: Path, input_tag: str = "", input_mac: str = "", repository: str = "") -> dict:
    """What one run of the train's workflow does, from what GitHub says started it. A pushed tag is a release: its name is read, N must be 1 or more,
    and the repository must be the train's. Anything else (a push to a rehearsal branch, a run by hand) is a rehearsal: the tag is the one given by
    hand, or v<the tree's version>-<suffix>.0. A rehearsal is always N = 0: with a real N its folder would carry that release's name and sequence,
    signed with a throwaway key. Either way the tag's base must be the tree's version. A release also needs the train's public key file, and
    the plan stops here when it is missing, before any build job (a Mac runner among them) starts. The Mac's Control package is built for a
    release, and in a rehearsal only when asked for (the fork uses GitHub's Mac runners sparingly)."""
    release = event == "push" and ref_type == "tag"
    if release:
        info = parse_tag(ref_name, train)
        if repository and repository != train["release"]["repository"]:
            raise SystemExit(f"the tag was pushed to {repository}, and the {train['train']} train releases from {train['release']['repository']}: nothing is built here")
    else:
        wanted = (input_tag or "").strip() or f"v{product_version(tree)}-{train['tag_suffix']}.0"
        info = parse_tag(wanted, train, rehearsal=True)
        if info["n"] != 0:
            raise SystemExit(f"a rehearsal is always N = 0 ({wanted!r} names release {info['n']}): a rehearsal must not look like a release. "
                             f"Leave the tag out, or give v<the tree's version>-{train['tag_suffix']}.0")
    check_base(info, tree)
    if release:
        train_public_key(train)                           # stops with the steps to make the key; a rehearsal brings a throwaway key of its own
    mac = release or str(input_mac).strip().lower() == "true"
    rows = [{k: row[k] for k in ("os", "target", "platform")} for row in train["control"] if mac or row["rehearsal"] == "always"]
    return {"release": release, **info, "mac": mac, "control_matrix": rows}


def output_lines(values: dict) -> str:
    """`key=value` lines, one per entry, as a workflow step appends them to $GITHUB_OUTPUT: true/false for a yes or no, compact JSON for a list."""
    lines = []
    for key, value in values.items():
        text = ("true" if value else "false") if isinstance(value, bool) else json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else str(value)
        if "\n" in text or "\r" in text:
            raise SystemExit(f"the value of {key} has a line break in it")
        lines.append(f"{key}={text}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------- the audit before publishing

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _archive_files(archive: Path, wanted: tuple, folders: tuple = ()) -> tuple[dict, list[str]]:
    """What a Control archive (tar.gz, tar.xz or zip) holds, with paths counted from the folder that has strata.py (the archive's top, or the one
    folder everything sits in): ({path: bytes} for the files named in `wanted` and for every file under one of `folders`, the paths of all
    members that are not a folder). ValueError when no strata.py says where the Terminal starts."""
    import tarfile
    import zipfile
    under = tuple(folder + "/" for folder in folders)
    members: list[tuple[str, bytes | None]] = []

    def read_it(path: str) -> bool:
        return path in wanted or path.startswith(under)

    def add(member: str, is_file: bool, read) -> None:
        path = member[2:] if member.startswith("./") else member
        below = path.split("/", 1)[1] if "/" in path else path                       # the path without the one folder everything may sit in
        members.append((path, read() if is_file and (read_it(path) or read_it(below)) else None))

    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if not member.endswith("/"):
                    add(member, True, lambda: zf.read(member))
    else:
        with tarfile.open(archive) as tar:
            for member in tar:
                if not member.isdir():
                    add(member.name, member.isfile(), lambda: tar.extractfile(member).read())
    paths = [path for path, _ in members]
    top = ""
    if "strata.py" not in paths:
        tops = sorted({path.split("/", 1)[0] for path in paths if path.count("/") == 1 and path.endswith("/strata.py")})
        if len(tops) != 1:
            raise ValueError("no strata.py at its top")
        top = tops[0] + "/"
    return ({path[len(top):]: data for path, data in members if data is not None and path.startswith(top) and read_it(path[len(top):])},
            [path[len(top):] for path in paths if path.startswith(top)])


def _packed(rel: str) -> str:
    """Where a file of the repository sits in a Control package: terminal/x is x there, and docs/x stays docs/x (package_terminal.py)."""
    return rel[len("terminal/"):] if rel.startswith("terminal/") else rel


def _audit_archive(archive: Path, train: dict, key_id: str, policy_bytes: bytes, policy: dict, say) -> None:
    """What is inside one Control archive, read from the bytes that are about to be signed: the keys it trusts, the policy it carries, the address
    and the channel it reads, the policy module and its hook line in every file the module names, and the package data. A policy file with
    nothing that reads it would offer every family, so the files that read it are checked too."""
    from strata_control import signing
    module = _own_policy_module()
    sites = [(_packed(str(site["file"])), site) for site in module.HOOK_SITES]
    wanted = (KEYS_FILE, POLICY_FILE, POLICY_MODULE, "terminal/strata_cli/update_cmd.py", RELEASES_PAGE_SITE[0], *(rel for rel, _, _ in CHANNEL_SITES))
    data_dir, name = _packed(DATA_DIR), archive.name
    try:
        inside, members = _archive_files(archive, tuple(dict.fromkeys([_packed(w) for w in wanted] + [rel for rel, _ in sites])), (data_dir, "docs"))
    except Exception as exc:                              # noqa: BLE001 - whatever is wrong with the archive is one line of the audit
        say(f"{name} cannot be read as a Control archive ({type(exc).__name__}: {exc})")
        return
    keys, policy_file, update_cmd = (inside.get(_packed(w)) for w in (KEYS_FILE, POLICY_FILE, "terminal/strata_cli/update_cmd.py"))
    try:
        ids = {k["key_id"] for k in json.loads((keys or b"{}").decode("utf-8-sig")).get("keys", [])}
    except (ValueError, KeyError, TypeError, AttributeError):
        ids = set()
    builtin = set(signing.load_trusted_keys(environ={}))  # upstream's keys in an unbaked checkout; the train's key is added either way
    mbp_rtx = read_public_key(FORK_KEY)["key_id"] if FORK_KEY.is_file() else None
    if mbp_rtx in ids:
        say(f"{name} trusts the mbp.rtx train's key {mbp_rtx}")
    if ids - {mbp_rtx} != builtin | {key_id}:
        say(f"{name} trusts the keys {', '.join(sorted(ids)) or 'none'}: a {train['train']} Terminal trusts upstream's ({', '.join(sorted(builtin - {key_id}))}) and {key_id}, no other")
    if policy_file is None:
        say(f"{name} carries no train policy ({_packed(POLICY_FILE)}): it would offer every model family")
    elif policy_file != policy_bytes:
        say(f"{name} carries a policy that is not this tree's {train['policy']}")
    if f'DEFAULT_FEED = "{train["rolling_url"]}/{FEED_NAME}"'.encode() not in (update_cmd or b""):
        say(f"{name} does not read its updates from {train['rolling_url']}")
    if _releases_page_texts(train)[1].encode() not in (inside.get(_packed(RELEASES_PAGE_SITE[0])) or b""):
        say(f"{name} does not send a person to {rolling_page(train)} for another package ({_packed(RELEASES_PAGE_SITE[0])})")

    # the channel, in every place the bake writes it
    for rel, text, count in CHANNEL_SITES:
        raw = inside.get(_packed(rel)) or b""
        if raw.count(text.replace('"stable"', f'"{train["channel"]}"').encode()) != count or b'"stable"' in raw or b"'stable'" in raw:
            say(f"{name} does not follow the {train['channel']} feed channel in {_packed(rel)}")

    # the policy module, and its one-line hook in every file its table names: without them the policy file is read by nothing
    theirs = inside.get(_packed(POLICY_MODULE))
    if theirs is None:
        say(f"{name} has no policy module ({_packed(POLICY_MODULE)}): nothing in it would read the train policy")
    elif theirs != _addressed((ROOT / POLICY_MODULE).read_bytes(), train):
        say(f"{name} carries a policy module that is not this tree's {POLICY_MODULE}")
    for rel, site in sites:
        raw = inside.get(rel)
        if raw is None:
            say(f"{name} has no train policy hook in {rel}: the file is not in the archive")
            continue
        problem = module.site_problem_in(raw.decode("utf-8-sig", errors="replace"), site)
        if problem is None and rel.endswith(".py"):
            problem = _hook_problem(rel, raw, module.hook_line(site["hook"]))
        if problem:
            say(f"{name} has no train policy hook in {rel}: {problem}")

    # the package data: nothing the train leaves out or has no ruling on, and the download sources switched as the train's file says
    for member in sorted(m for m in members if m.startswith(data_dir + "/")):
        ruling = data_ruling(train, "terminal/" + member)
        if ruling == "remove":
            say(f"{name} still carries {member}, which the {train['train']} train leaves out")
        elif ruling is None:
            say(f"{name} carries {member}, which the {train['train']} train has no ruling on (package.keep)")
    for rel, rule in train["package"]["sources"].items():
        try:
            want = _switch_sources((ROOT / rel).read_bytes(), rule, rel)
        except OSError:
            say(f"this tree has no {rel} to compare {name} with")
            continue
        if inside.get(_packed(rel)) != want:
            say(f"{name} does not carry {_packed(rel)} with its download sources switched as the {train['train']} train's file says")

    # the docs in the package: no command that names a family the train does not offer
    for member in sorted(m for m in inside if m.startswith("docs/") and m.endswith(".md")):
        named = _family_commands(inside[member].decode("utf-8", errors="replace"), policy)
        if named:
            say(f"{name} carries {member}, which tells the reader to run `{named[0]}`: the {train['train']} train does not offer that family")


def audit(release: Path, train: dict, pub: Path, upstream_feed: Path, *, n: int | None = None) -> list[str]:
    """Every reason `release` (the flat folder that is about to be uploaded) must not be published as a release of the train; an empty list when there
    is none. `feed_tool.py verify-feed` alone is not this check: it also accepts a feed signed with upstream's key, and it looks at neither the
    channel, the sequence nor what the feed lists."""
    from strata_control import feed as feedmod, signing
    release, name = Path(release), train["train"]
    problems: list[str] = []
    say = problems.append
    feed_path, sig_path = release / FEED_NAME, release / SIG_NAME
    for path in (feed_path, sig_path):
        if not path.is_file():
            say(f"{path.name} is missing from {release}")
    if problems:
        return problems
    payload, sig_raw = feed_path.read_bytes(), sig_path.read_bytes()
    key = train_public_key(train, pub)
    key_id, public = signing.parse_public(key)
    policy_bytes, policy = load_policy(train)

    # the signature: made by exactly this key
    signed = False
    try:
        signature = json.loads(sig_raw.decode("utf-8-sig"))
    except (ValueError, UnicodeError):
        signature = None
        say(f"{SIG_NAME} is not a signature file")
    if isinstance(signature, dict):
        if signature.get("key_id") != key_id:
            say(f"the feed is signed with the key {signature.get('key_id')!r}, not with the {name} train's key {key_id}")
        else:
            try:
                signing.verify_bytes({key_id: public}, payload, signature)
                signed = True
            except signing.SignatureError as exc:
                say(f"the feed's signature does not hold for the {name} train's key {key_id}: {exc}")
    elif signature is not None:
        say(f"{SIG_NAME} is not a signature file")
    try:
        doc = json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeError):
        doc = None
    if not isinstance(doc, dict):
        say(f"{FEED_NAME} is not a JSON object")
        return problems
    if signed:
        try:
            feedmod.verify_and_parse(payload, sig_raw, source=str(feed_path), trusted={key_id: public})
        except feedmod.FeedError as exc:
            say(f"a Terminal would refuse the feed: {exc}")

    # the header: the train's channel, a sequence in the train's range, no expiry
    if doc.get("channel") != train["channel"]:
        say(f"the feed's channel is {doc.get('channel')!r}, the {name} train's is {train['channel']!r}")
    upstream_doc: dict = {}
    try:
        upstream_doc = json.loads(Path(upstream_feed).read_text(encoding="utf-8"))
        upstream_sequence = upstream_doc["sequence"]
        low, high = train_sequence(train, upstream_sequence, 1), train_sequence(train, upstream_sequence, train["max_n"])
    except (OSError, ValueError, KeyError, TypeError):
        upstream_doc, upstream_sequence = {}, None
        say(f"upstream's feed {upstream_feed} cannot be read, so the sequence and the engines cannot be checked")
    sequence = doc.get("sequence")
    if upstream_sequence is not None:
        if n is not None:
            want = train_sequence(train, upstream_sequence, n)
            if sequence != want:
                say(f"the feed's sequence is {sequence!r}; release {n} of the {name} train on upstream's sequence {upstream_sequence} is {want}")
        elif not isinstance(sequence, int) or isinstance(sequence, bool) or not low <= sequence <= high:
            say(f"the feed's sequence is {sequence!r}; the {name} train's on upstream's sequence {upstream_sequence} are {low} to {high}")
    if doc.get("expires_at") is not None:
        say(f"the feed expires ({doc.get('expires_at')}): a train's feed has no expiry, or installs stop when no release follows in time")

    # the members: Control and the shape engines, nothing else
    extra = sorted(k for k in doc if k not in FEED_HEADER and k not in ("control", "shape_engines"))
    for member in extra:
        say(f"the feed has a member {member!r} ({len(_packages(doc, member))} packages): a {name} feed lists Control and shape engines only")
    engines, controls = _packages(doc, "shape_engines"), _packages(doc, "control")
    if not engines:
        say("the feed lists no shape engines: no model of the train could run")
    if not controls:
        say("the feed lists no Control package: the installers would have nothing to install")
    shapes = train["feed"]["shapes"]
    network = policy.get("network") if isinstance(policy.get("network"), dict) else {}
    patterns = [re.compile(p) for p in network.get("release_assets", []) if isinstance(p, str)]
    repositories = [r for r in network.get("release_repositories", []) if isinstance(r, str)] or [UPSTREAM]
    # upstream's own entries, as (every field but the address, the file's name, the address as upstream wrote it): carry changes nothing but
    # a relative address, so an engine entry of this feed must be one of them
    theirs = [({k: v for k, v in u.items() if k != "url"}, str(u.get("url") or "").rsplit("/", 1)[-1], str(u.get("url") or ""))
              for u in _packages(upstream_doc, "shape_engines") if isinstance(u, dict)]
    fork_shapes = set(train["feed"].get("fork_shapes") or ())
    fork_named = set()
    for e in engines:
        label = f"{e.get('shape')} {e.get('platform')} {e.get('backend')} {e.get('variant') or ''}".strip() if isinstance(e, dict) else repr(e)
        if not isinstance(e, dict) or e.get("shape") not in shapes:
            say(f"the feed lists an engine of the shape {e.get('shape')!r} ({label}): the {name} train carries {', '.join(shapes)} only" if isinstance(e, dict)
                else f"the feed lists a shape engine that is not an object: {label}")
            continue
        url = str(e.get("url") or "")
        if e.get("shape") in fork_shapes:
            if "/" in url or not url.startswith("strata-"):
                say(f"the fork engine {label} is at {url!r}: expected a flat release asset name")
            else:
                fork_named.add(url)
            continue
        parsed = urllib.parse.urlparse(url)
        parts = parsed.path.split("/")
        if parsed.scheme != "https" or parsed.hostname != "github.com" or len(parts) < 7 or parts[3:5] != ["releases", "download"]:
            say(f"the engine {label} is at {url!r}: a carried engine is named where upstream published it (https://github.com/{UPSTREAM}/releases/download/...)")
            continue
        if "/".join(parts[1:3]) not in repositories:
            say(f"the engine {label} is in the repository {'/'.join(parts[1:3])}, which a Terminal of the train does not download from ({', '.join(repositories)})")
        if patterns and not any(p.search(parts[-1]) for p in patterns):
            say(f"the engine {label} is the file {parts[-1]}, which the train's policy does not let a Terminal download")
        if any(part in ("", ".", "..") for part in parts[1:]) or parsed.query or parsed.fragment or parsed.params:
            say(f"the engine {label} is at {url!r}: the address has an empty or a dot part, or something after the file name")
        if upstream_sequence is not None:
            fields = {k: v for k, v in e.items() if k != "url"}
            same = [written for other, file_name, written in theirs if other == fields and file_name == parts[-1]]
            if not same:
                say(f"the engine {label} ({parts[-1]}) is not an entry of upstream's feed: its size, SHA-256 or another field differs, or upstream lists no such file")
            elif not any(url == written if "://" in written else parts[1:3] == UPSTREAM.split("/") and len(parts) == 7 for written in same):
                say(f"the engine {label} is at {url!r}, which is not where upstream's feed has that file "
                    f"({same[0] if '://' in same[0] else f'https://github.com/{UPSTREAM}/releases/download/<the release>/{same[0]}'})")
    have = {c.get("platform") for c in controls if isinstance(c, dict) and isinstance(c.get("platform"), str)}
    built = [row["platform"] for row in train["control"]]
    for platform in [row["platform"] for row in train["control"] if n != 0 or row["rehearsal"] == "always"]:      # N = 0 is a rehearsal: its Mac row is on request
        if platform not in have:
            say(f"the feed has no Control for {platform}, which the {name} train builds: installs on that system would stop")
    for platform in sorted(have - set(built)):
        say(f"the feed has a Control for {platform}, which is not a system the {name} train builds")
    for platform in sorted(have):
        for shape in shapes:
            if shape in fork_shapes:
                continue
            if not any(isinstance(e, dict) and e.get("shape") == shape and e.get("platform") == platform for e in engines):
                say(f"the feed has a Control for {platform} and no {shape} engine for it: that system would be offered a model that cannot run")
    for member in sorted(set(doc) - FEED_HEADER):
        for e in _packages(doc, member):
            if not isinstance(e, dict):
                continue
            text = f"{e.get('url') or ''} {e.get('name') or ''}".lower()
            for word in train["feed"]["refuse_in_names"]:
                if word in text:
                    say(f"a {member} entry names {word!r} ({(e.get('url') or e.get('name'))}): the {name} train leaves that out")
                    break

    # the Control archives: the files the feed and the install manifest name are here, whole, and are the train's
    named: dict[str, dict] = {}
    for c in controls:
        url = c.get("url") if isinstance(c, dict) else None
        if not isinstance(url, str) or not url or "/" in url or "\\" in url or url.startswith("."):
            say(f"the feed's Control package is at {url!r}: it must be a plain file name, because the installers read it from the release's own folder")
            continue
        named[url] = c
        path = release / url
        if not path.is_file():
            say(f"{url} is named by the feed and is not in {release}")
            continue
        if path.stat().st_size != c.get("size"):
            say(f"{url} is {path.stat().st_size} bytes and the feed says {c.get('size')}")
        elif _sha256(path) != c.get("sha256"):
            say(f"{url} does not have the SHA-256 the feed gives")
        else:
            _audit_archive(path, train, key_id, policy_bytes, policy, say)
    manifest = release / MANIFEST_NAME
    version = doc["control"].get("version") if isinstance(doc.get("control"), dict) else None
    if not manifest.is_file():
        say(f"{MANIFEST_NAME} is missing from {release}: the one-line installers read it")
    else:
        rows = [line.split() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        want = sorted([str(c.get("platform")), str(version), url, str(c.get("sha256")), str(c.get("size"))] for url, c in named.items())
        if sorted(rows) != want:
            say(f"{MANIFEST_NAME} does not list the feed's Control packages line for line (platform, version, file, SHA-256, size)")
    expected = {FEED_NAME, SIG_NAME, MANIFEST_NAME, *INSTALLERS, *named, *fork_named}
    for path in sorted(release.iterdir()):
        if path.name.startswith("strata-") and path.name not in expected:
            say(f"{path.name} is in {release} and the feed does not name it: remove it, or it is published beside the release")

    # the installers: the rolling address, never releases/latest
    for installer in INSTALLERS:
        path = release / installer
        if not path.is_file():
            say(f"{installer} is missing from {release}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if train["rolling_url"] not in text:
            say(f"{installer} does not read from {train['rolling_url']}: it was not baked for the {name} train")
        if "releases/latest" in text:
            say(f"{installer} names a releases/latest address: that is the mbp.rtx train's (or upstream's), never the {name} train's")
    return problems


# ---------------------------------------------------------------------------------------------- the release notes

def notes(train: dict, tag: str, release: Path, upstream_feed: Path, *, commit: str = "") -> str:
    """The notes of a train's GitHub release, in Markdown, from facts only: the tag, the signed feed in `release`, upstream's feed and the train's two
    files. It says what the release holds and what it leaves out, and nothing about why anyone should want that. The tag's base must be this
    tree's version, as for the plan: the notes name the base as a fact, and the sequence check below reads upstream's feed, not the tag."""
    info = parse_tag(tag, train, rehearsal=True)
    check_base(info, ROOT)
    _, policy = load_policy(train)
    name, title, repository, rolling = train["train"], train["title"], train["release"]["repository"], train["rolling_url"]
    try:
        doc = json.loads((Path(release) / FEED_NAME).read_text(encoding="utf-8"))
        signature = json.loads((Path(release) / SIG_NAME).read_text(encoding="utf-8-sig"))
        upstream = json.loads(Path(upstream_feed).read_text(encoding="utf-8"))
        if not all(isinstance(one, dict) for one in (doc, signature, upstream)):
            raise ValueError("a file is not a JSON object")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"the notes need the signed feed in {release} and upstream's feed {upstream_feed} ({type(exc).__name__}: {exc})") from None
    want = train_sequence(train, upstream.get("sequence"), info["n"])
    if doc.get("sequence") != want:                       # the notes state the tag's base and number as facts: they must be the feed's
        raise SystemExit(f"the tag {tag} is release {info['n']} of the {name} train on upstream's sequence {upstream.get('sequence')}, which is sequence {want}; "
                         f"the feed in {release} has sequence {doc.get('sequence')!r}: the notes would describe another release")
    controls, engines = _packages(doc, "control"), _packages(doc, "shape_engines")
    version = (doc.get("control") or {}).get("version")
    platforms = sorted(str(c.get("platform")) for c in controls)
    families = policy["families"]
    by_shape = {f.get("shape"): f for f in families}
    out: list[str] = [f"# Strata {tag}", ""]
    out.append(f"A release of the {title} train of the {repository} fork. The train is named after the Wolf Amendment." if name == "wolf"
               else f"A release of the {title} train of the {repository} fork.")
    if info["n"] == 0:
        out.append("This is a rehearsal build. It was signed with a throwaway key and was not published.")
    out += ["",
            f"- Built on upstream Strata {info['upstream_tag']}. Upstream's update feed for it has sequence {upstream.get('sequence')}.",
            f"- This release's feed: sequence {doc.get('sequence')}, channel `{doc.get('channel')}`, signed with the key `{signature.get('key_id')}`.",
            f"- Terminal (Control) {version} for {', '.join(platforms) or 'no system'}."]
    if commit:
        out.append(f"- Built from commit `{commit[:12]}`.")
    out += ["", "## Model families", "",
            "The policy file inside this Terminal allows these model families and no others. It offers them, sets them up and downloads their files:", "",
            "| Family | Maker |", "| --- | --- |"]
    out += [f"| {f['title']} | {f.get('maker') or 'not stated'} |" for f in families]
    out += ["", "## Engines", "",
            "The engine packages are upstream's. The feed names them where upstream published them, with upstream's sizes and SHA-256. "
            "Nothing of upstream's was built or uploaded again.", "",
            "| Family | Shape | System | Builds | Version |", "| --- | --- | --- | --- | --- |"]
    grouped: dict[tuple, list[str]] = {}
    for e in engines:
        build = f"{e.get('backend')} {e.get('variant') or ''}".strip()
        grouped.setdefault((str(e.get("shape")), str(e.get("platform")), str(e.get("version"))), []).append(build)
    for (shape, platform, engine_version), builds in sorted(grouped.items()):
        out.append(f"| {(by_shape.get(shape) or {}).get('title', '')} | `{shape}` | {platform} | {', '.join(sorted(builds))} | {engine_version} |")
    out += ["", "## Left out", "", f"Upstream's feed for {info['upstream_tag']} also lists the following. This release's feed does not:", ""]
    words = {"engine": "the main engine (`engine`)", "drafters": "the drafters (`drafters`)", "models": "the feed's model list (`models`)",
             "dsv41": "the frozen DeepSeek engines (`dsv41`)", "app": "the desktop app (`app`)"}
    left = []
    for member in sorted(k for k in upstream if k not in FEED_HEADER and k not in doc):
        count = len(_packages(upstream, member))
        left.append(f"- {words.get(member, f'`{member}`')}" + (f": {count} packages" if count else ""))
    other: dict[str, int] = {}
    for e in _packages(upstream, "shape_engines"):
        if e.get("shape") not in train["feed"]["shapes"]:
            other[str(e.get("shape"))] = other.get(str(e.get("shape")), 0) + 1
    left += [f"- the engines of the shape `{shape}`: {count} packages" for shape, count in sorted(other.items())]
    kept = {(e.get("shape"), e.get("platform"), e.get("backend"), e.get("variant") or "", e.get("version")) for e in engines}
    dropped = sorted({str(e.get("platform")) for e in _packages(upstream, "shape_engines") if e.get("shape") in train["feed"]["shapes"]
                      and (e.get("shape"), e.get("platform"), e.get("backend"), e.get("variant") or "", e.get("version")) not in kept})
    if dropped:
        left.append(f"- the engines of the train's own shapes for {', '.join(dropped)}")
    if "control" in upstream:
        left.append("- upstream's own Terminal packages (this release has its own, listed above)")
    out += left or ["- nothing"]
    denied = (policy.get("network") or {}).get("denied_hosts") if isinstance(policy.get("network"), dict) else None
    if isinstance(denied, list) and denied:
        out += ["", f"The policy file also names hosts this Terminal does not download from: {', '.join(str(h) for h in denied)}."]
    out += ["", "## Install", ""]
    unix = [p for p in platforms if not p.startswith("windows")]
    if unix:
        out += [f"On {' and '.join(sorted({'Linux' if p.startswith('linux') else 'macOS' for p in unix}))} ({', '.join(unix)}):", "", "```",
                f"curl -fsSL --connect-timeout 15 --max-time 120 {rolling}/install.sh -o install.sh && sh install.sh", "```", ""]
    if any(p.startswith("windows") for p in platforms):
        out += ["On Windows, in PowerShell:", "", "```", f"irm -TimeoutSec 120 {rolling}/install.ps1 | iex", "```", ""]
    else:
        out += ["This release has no Terminal for Windows. `install.ps1` is published with it and stops with that message.", ""]
    out += [f"The address does not change from release to release: `{rolling}` always holds the newest {title} release. This release's own files are also kept under the tag `{tag}`.",
            "", "## Update", "",
            f"`strata update` reads the same address. It installs a Terminal with a higher version number and the engines the feed lists.", "",
            f"Every {title} release on upstream {info['upstream_tag']} carries the same Terminal version, {version}, because the number is upstream's. "
            "`strata update` installs only a higher version. So a machine that already runs a release of this train on this base gets this one by running "
            "the installer again. The installer keeps the models and the settings. "
            f"[docs/FORK.md](https://github.com/{repository}/blob/main/docs/FORK.md), \"Names and version numbers\", explains why."]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------- the command line

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bake")
    b.add_argument("tree", type=Path)
    b.add_argument("--force", action="store_true", help="bake a tree that has uncommitted changes")
    b.add_argument("--train", metavar="NAME", help="bake for a release train (tools/fork/trains/NAME.json) instead of the mbp.rtx train: its rolling address, its key, "
                                                   "its feed channel, its policy file and hooks, its package data")
    b.add_argument("--pub", type=Path, metavar="FILE", help="with --train: the public key to trust in place of the one the train file names (a rehearsal's throwaway key)")
    c = sub.add_parser("carry")
    c.add_argument("--upstream-feed", type=Path, required=True)
    c.add_argument("--upstream-sig", type=Path, required=True)
    c.add_argument("--upstream-tag", required=True, help="the upstream release the feed was downloaded from, e.g. v0.2.14")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--with-mac-engine", action="store_true", help="also carry upstream's Metal engine (it has no Qwen3.6 path)")
    c.add_argument("--train", metavar="NAME", help="carry for a release train: only the shape engines the train names (OUT/shapes), no main engine, no drafters; "
                                                   "the summary also says what was left out")
    s = sub.add_parser("sequence")
    s.add_argument("--upstream-feed", type=Path, required=True)
    s.add_argument("-n", type=int, required=True, help="the N of -mbp.rtx.N")
    s.add_argument("--train", metavar="NAME", help="the sequence of a release train's release N: upstream's * 1000 + the train's offset + N (N is 0 for a rehearsal)")
    t = sub.add_parser("tag", help="read a train's tag into key=value lines (train, upstream_tag, n, ...); anything that is not one is refused")
    t.add_argument("tag", help="v<upstream version>-<train>.<N>, e.g. v0.2.35-wolf.3")
    t.add_argument("--train", metavar="NAME", help="the tag must be this train's (default: the train whose suffix the tag carries)")
    t.add_argument("--tree", type=Path, help="also stop unless this checkout's version (terminal/strata_cli/__init__.py PRODUCT_VERSION) is the tag's upstream version")
    t.add_argument("--rehearsal", action="store_true", help="accept N = 0, the number of a rehearsal that is never published")
    p = sub.add_parser("plan", help="what one run of a train's workflow does, as key=value lines for $GITHUB_OUTPUT: a release or a rehearsal, the tag, the systems to build")
    p.add_argument("--train", metavar="NAME", required=True)
    p.add_argument("--tree", type=Path, required=True, help="the checkout the run builds")
    p.add_argument("--event", required=True, help="github.event_name")
    p.add_argument("--ref-type", required=True, help="github.ref_type")
    p.add_argument("--ref-name", required=True, help="github.ref_name: the tag's name when a tag was pushed")
    p.add_argument("--repository", default="", help="github.repository: a pushed tag anywhere but the train's own repository builds nothing")
    p.add_argument("--input-tag", default="", help="a rehearsal's tag given by hand; it must end in .0 (default: v<the tree's version>-<train>.0)")
    p.add_argument("--input-mac", default="", help="true: a rehearsal also builds the Mac's Control package")
    u = sub.add_parser("audit", help="check a release folder against a train's rules before it is published; exit 1 with one line per problem")
    u.add_argument("release", type=Path, help="the flat folder that is about to be uploaded: strata-feed.json, its .sig, install-manifest.txt, the installers, the Control archives")
    u.add_argument("--train", metavar="NAME", required=True)
    u.add_argument("--pub", type=Path, required=True, metavar="FILE", help="the one public key the feed must be signed with")
    u.add_argument("--upstream-feed", type=Path, required=True, help="upstream's strata-feed.json for the base release: its sequence gives the train's range")
    u.add_argument("-n", type=int, help="the N of the tag: the sequence must be exactly this release's (without it: anywhere in the train's range)")
    o = sub.add_parser("notes", help="write a train release's notes (Markdown) from the signed feed, upstream's feed and the train's files")
    o.add_argument("--train", metavar="NAME", required=True)
    o.add_argument("--tag", required=True)
    o.add_argument("--release", type=Path, required=True, help="the folder that holds the release's strata-feed.json and its .sig")
    o.add_argument("--upstream-feed", type=Path, required=True)
    o.add_argument("--commit", default="", help="the commit the release was built from")
    o.add_argument("--out", type=Path, help="write here (default: print)")
    a = ap.parse_args(argv)
    if a.cmd == "bake":
        if a.pub is not None and not a.train:
            raise SystemExit("--pub goes with --train: the mbp.rtx bake always takes tools/packaging/fork/feed-key.pub.json")
        for name in bake(a.tree, force=a.force, train=load_train(a.train) if a.train else None, pub=a.pub):
            print("baked", name)
    elif a.cmd == "carry":
        if a.train:
            done = carry(a.upstream_feed, a.upstream_sig, a.upstream_tag, a.out, skip_platforms=() if a.with_mac_engine else None, train=load_train(a.train))
        else:
            done = carry(a.upstream_feed, a.upstream_sig, a.upstream_tag, a.out, skip_platforms=() if a.with_mac_engine else ("macos-arm64",))
        print(json.dumps(done, indent=1))
    elif a.cmd == "sequence":
        if a.train:
            print(train_sequence(load_train(a.train), json.loads(a.upstream_feed.read_text(encoding="utf-8"))["sequence"], a.n))
            return 0
        if not 0 < a.n < 1000:
            raise SystemExit("N is 1 to 999")
        print(json.loads(a.upstream_feed.read_text(encoding="utf-8"))["sequence"] * 1000 + a.n)
    elif a.cmd == "tag":
        info = parse_tag(a.tag, load_train(a.train) if a.train else None, rehearsal=a.rehearsal)
        if a.tree is not None:
            check_base(info, a.tree)
        sys.stdout.write(output_lines(info))
    elif a.cmd == "plan":
        sys.stdout.write(output_lines(plan(load_train(a.train), event=a.event, ref_type=a.ref_type, ref_name=a.ref_name, tree=a.tree,
                                           input_tag=a.input_tag, input_mac=a.input_mac, repository=a.repository)))
    elif a.cmd == "audit":
        train = load_train(a.train)
        problems = audit(a.release, train, a.pub, a.upstream_feed, n=a.n)
        for line in problems:
            print(line)
        if problems:
            print(f"{len(problems)} problem(s): {a.release} must not be published as a {train['train']} release")
            return 1
        print(f"ok: {a.release} holds a {train['train']} release and nothing else")
    elif a.cmd == "notes":
        text = notes(load_train(a.train), a.tag, a.release, a.upstream_feed, commit=a.commit)
        if a.out is not None:
            a.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
