"""The release train's policy: which model families this Terminal may offer, set up, fetch and start.

The kingdonb/Strata fork ships more than one release train from the same tree.  A train can carry a policy: a short list of model
families, and nothing else is offered, downloaded or started by a Terminal of that train.  The first such train is Wolf (named after
the Wolf Amendment): Inkling-2-Mini (Thinking Machines) and NemoChonk-Nano-95B-A7B (Mistral AI) only.

How it is wired, so that the tree stays upstream's:

* The policy is DATA: ``train_policy.json`` beside this file.  The tree has no such file.  ``tools/fork/fork_release.py bake . --train NAME``
  copies ``tools/fork/trains/NAME.policy.json`` there, in the build's checkout only.  No file = no policy = every function here is a
  no-op, so every other build is byte-identical in behaviour to one without this module.
* The hooks are ONE LINE each, written by the same bake step into the upstream files named in ``HOOK_SITES`` (``hook_line(name)`` is the
  line, ``hook(name, globals())`` is what it runs).  A hook wraps a few functions of the module it sits in and, in the catalog modules,
  takes the families the train does not allow out of the tables.  Without a policy file ``hook`` returns at once and changes nothing.
* A policy file that is there but cannot be used (not JSON, not UTF-8 text, a missing field) FAILS CLOSED: ``load()`` raises ``PolicyError``
  every time, and a hooked module that is being loaded ends the program with that sentence (``hook``), so the Terminal stops instead of
  running unrestricted.  Only a missing file means "no policy".
* An upstream function a hook depends on that is gone raises ``HookError``: the release's self-test fails, the release is not published.

What the hooks do (the names are the ``hook`` values of ``HOOK_SITES``):

  retired     upstream's own "this Strata no longer runs DeepSeek" checks (about 20 call sites: a typed name, a saved preset, a run
              config, the server's start, the lists) also refuse what the train does not allow, in words that name the train.
  models      the person's own files (``strata launch --model-path``, ``strata models import``): refused when upstream's own
              inspection says they are a family the train does not allow.
  model_scan  ``strata scan`` and the download service list only the train's families; a split set of another family that the scan finds
              by its file names is listed as the person's files, with nothing to start and nothing to download.
  netpolicy   the guard on every fetch built on ``netpolicy.build_opener`` (setup, updates, drafters, picture readers): it refuses a
              model repository, a release file or a host that is not the train's.
  handover    the Terminal never hands over to a newer Control of another train (or of none).
  drafting    ``strata drafting``: only the train's own drafter is planned or fetched, and only while the policy lists where it comes
              from.  (Wolf lists the two repositories of Inkling-2-Mini's DFlash 2 drafter, so a Wolf Terminal fetches it and asks for it;
              take them out and it does neither.)  Upstream's other paths there (the Qwen drafter, Qwen4's refresh) are never entered.
  setup       setup.py: the tables offer only the train's families; an install of anything else is refused before any download; a
              setup that names no model stops and asks for one (upstream would choose a Qwen size by itself); the signed feed's model
              list, the hidden image-generation option, the file inspection tool and the switches that update or move a model of
              another family are off; `--check` on a PC stops where upstream would list the sizes of its main engine's models, and
              the RAM line there names no model.  The hook also looks at main() itself: a setup path it has not seen before stops
              the hook.
  server      serve/server.py: the run config is judged BEFORE the server moves or repairs anything, and again as the server's own
              shape rule would rewrite it.  A server on the scripted engine (--engine mock: client tests, the release's smoke test) loads
              no weights, so the config it is started with is not judged as a model; its image generation section is judged all the
              same, because the server sets that up for every engine.
  mcp         tools/strata_mcp.py, the one catalog of the Terminal, the screens, the MCP tools and the web chat's tools: only the
              train's families and their sizes are listed, the recommendation is one of them or "nothing fits", the words an
              assistant is given name the train's models, and a model of another family that is still on the disk is listed apart
              and not started.
  custom      strata_cli/launch/custom.py: a build of the person's own whose base model is not the train's is not launched.
  hy4_gguf    strata_control/hy4_gguf.py: a size name of a family the train leaves out is not answered with advice to get it.
  tier_update, route_move
              ``strata models update`` and ``strata models move-to-main`` (both for one family): refused while that family is not
              the train's.
  quantscope, inspect
              tools/quantscope.py fetches with urllib itself, not through netpolicy: every address it opens is checked by the same
              rule first.  tools/strata_inspect.py (setup.py --inspect), which judges files for the models of other families, is off.

This is a rule about what a release offers and fetches by itself.  It is not a security boundary: the policy file is on the person's
own disk.

Commands (run from the folder that holds ``strata_control``):

    python -m strata_control.train_policy --show                      the active policy in plain words
    python -m strata_control.train_policy --selftest --expect wolf    the release gate: exit 0 only when the policy named wolf is active,
                                                                      every hook is in place and works, and nothing else is offered

Standard library only; this module opens no connection and starts no process.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    # (This file is the start of a process: python -m strata_control.train_policy.)
    sys.modules["_wmi"] = None

import functools
import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping

POLICY_NAME = "train_policy.json"
#: the policy file: beside this module, so it ships in every Control package (strata_control is packaged whole) and in every Control that
#: `strata update` installs.  No environment variable moves it or turns it off: a train's Terminal has one policy.
POLICY_FILE = Path(__file__).resolve().with_name(POLICY_NAME)

#: Where the bake step writes the one-line hooks.  "file" is the path in the repository.  "where" is "eof" (the line is appended at the end
#: of the file) or "before_main" (the line goes immediately before the LAST line that is exactly `if __name__ == "__main__":`).  "hook" is
#: the name given to hook().  "path" (optional) is how many folders above the file the folder with strata_control is, for a file that is
#: also started as a program from a subfolder (python tools/strata_mcp.py): its line first makes strata_control importable.
HOOK_SITES = (
    {"file": "terminal/strata_control/retired.py", "where": "eof", "hook": "retired"},
    {"file": "terminal/strata_control/models.py", "where": "eof", "hook": "models"},
    {"file": "terminal/strata_control/model_scan.py", "where": "eof", "hook": "model_scan"},
    {"file": "terminal/strata_control/netpolicy.py", "where": "eof", "hook": "netpolicy"},
    {"file": "terminal/strata_control/hy4_gguf.py", "where": "eof", "hook": "hy4_gguf"},
    {"file": "terminal/strata_cli/handover.py", "where": "eof", "hook": "handover"},
    {"file": "terminal/strata_cli/drafting_cmd.py", "where": "eof", "hook": "drafting"},
    {"file": "terminal/strata_cli/tier_update_cmd.py", "where": "eof", "hook": "tier_update"},
    {"file": "terminal/strata_cli/route_move_cmd.py", "where": "eof", "hook": "route_move"},
    {"file": "terminal/strata_cli/launch/custom.py", "where": "eof", "hook": "custom"},
    {"file": "terminal/setup.py", "where": "before_main", "hook": "setup"},
    {"file": "terminal/serve/server.py", "where": "before_main", "hook": "server"},
    {"file": "terminal/tools/strata_mcp.py", "where": "before_main", "hook": "mcp", "path": 1},
    {"file": "terminal/tools/quantscope.py", "where": "before_main", "hook": "quantscope", "path": 1},
    {"file": "terminal/tools/strata_inspect.py", "where": "before_main", "hook": "inspect", "path": 1},
)
#: What each hook changes in its module: the names that have to be there.  A hook stops with HookError when one is gone (_need), and the bake
#: helpers and the self-test look for the same names in the file's text (needs_problem_in), so a function upstream renamed is found before a
#: release is published and not at the first start of the module.  A name with a dot is a method of a class of that module.
HOOK_NEEDS = {
    "retired": ("is_name", "config_reason", "config_file_reason", "folder_reason", "read_config", "title", "refusal", "row_line", "own_files", "server_line", "left_as_is",
                "WHY", "TAG", "REFUSED", "NEXT", "ROW", "ROW_FILES", "NOT_OFFERED", "OWN_FILES", "OWN_FILES_NOSIZE", "SERVER", "LEFT_AS_IS"),
    "models": ("plan_import", "ProfileError"),
    "model_scan": ("build_sets", "_generic_sets"),
    "netpolicy": ("build_opener", "urllib"),
    "hy4_gguf": ("canonical", "FAMILY"),
    "handover": ("find_target", "maybe_hand_over"),
    "drafting": ("run", "_is_inkling_drafting", "_inkling_missing_drafter"),
    "tier_update": ("run", "check", "run_update"),
    "route_move": ("run", "check", "run_move"),
    "custom": ("find", "use_installed"),
    "setup": ("main", "say", "fail", "FAMILIES", "INKLING_FAMILIES", "NEMOCHONK_FAMILIES", "QWEN4_FAMILIES", "model_alias", "sizes_of_family", "menu_families", "feed_models_setup",
              "setup_images", "inkling_fetch_dflash2", "inkling_family", "intel_control_setup", "prepare_pack_only", "mac_setup", "mac_control_setup", "sycl_setup",
              "MODELS", "model_fit_label", "confirm_risk", "ok", "warn"),
    "server": ("main", "_main", "_autocorrect_shape_config"),
    "mcp": ("Strata", "Tools", "FALLBACK_FAMILIES", "ToolError", "INSTRUCTIONS", "tool_defs", "config_tag", "Strata.setup_module", "Strata.tables", "Strata.own_families",
            "Strata.recommend", "Strata._mac_recommend", "Strata.model_table", "Strata.engine_gpus", "Strata.sizes_of", "Strata.installed", "Strata.configs", "Strata.find_config",
            "Strata.read_config", "Tools.install_plan", "Tools.strata_start"),
    "quantscope": ("http", "resolve", "main"),
    "inspect": ("main",),
}
MAIN_LINE = 'if __name__ == "__main__":'
_HOOK_CALL = ('from strata_control import train_policy as _strata_train_policy; _strata_train_policy.hook("{name}", globals())'
              '  # train policy: written by tools/fork/fork_release.py bake --train')
#: put in front of the line of a site with "path": a program started from a subfolder has only that subfolder on sys.path.  The folder is
#: APPENDED, so nothing that was importable before resolves differently.
_HOOK_PATH = ('import sys as _strata_sys, pathlib as _strata_pathlib; '
              '_strata_sys.path.append(str(_strata_pathlib.Path(__file__).resolve().parents[{up}])); ')
#: the mark on a function this module wrapped (never wrapped twice; the self-test reads it)
_MARK = "__train_policy__"
_START_MODES = ("refuse", "allow")
_NET_MODES = ("off", "log", "enforce")
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_FAMILY_TABLE = re.compile(r"^(?:[A-Z][A-Z0-9]*_)*FAMILIES$")   # setup.py's FAMILIES, OWN_PATH_FAMILIES, HY4_FAMILIES ...; strata_mcp.py's FALLBACK_FAMILIES (not _FEED_FAMILIES, a cache)
_GITHUB = ("github.com", "www.github.com")
_HUB_MARKS = ("resolve", "raw", "blob")
_SAID_KEEP = 200


class PolicyError(RuntimeError):
    """The policy file is there but cannot be used.  Raised by every load(), so a Terminal with a broken policy does not run unrestricted."""


class HookError(RuntimeError):
    """A hook cannot be applied: its name is unknown, or the upstream function or table it changes is not there any more."""


# ------------------------------------------------------------------------------------------------------------- loading
_state: dict = {"read": False, "policy": None, "error": None}
_scripted: list = []            # the (arch, exe) of the run configs this process serves on the scripted engine (hook "server"): they load no weights
_applied: dict = {}             # hook name -> the module names it was applied to, in order (the self-test and --show read it)
_pruned: dict = {}              # module name -> {table name: [family ids taken out]}
_net_log: list = []             # network mode "log": the last fetches the rule would have refused (url, reason)
_NET_LOG_KEEP = 200
_said: list = []                # network mode "enforce": the addresses whose refusal this process has already said on stderr (each is said once)
_mock_servers: list = []        # one entry per server that runs on the scripted engine in this process (hook "server")


def reset() -> None:
    """Forget what was read, so the next load() reads the file again (tests; nothing in the Terminal calls it)."""
    _state.update(read=False, policy=None, error=None)
    _refusal_type.cache_clear()


def _strings(value: Any, what: str, need: bool = False) -> tuple:
    if value is None and not need:
        return ()
    if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value) or (need and not value):
        raise PolicyError(f"{what} must be a list of names" + (" with at least one" if need else ""))
    return tuple(x.strip() for x in value)


def _check(data: Any) -> dict:
    """The policy as this module uses it, from the file's JSON; PolicyError names the first thing that is wrong."""
    if not isinstance(data, dict):
        raise PolicyError("it is not a JSON object")
    train = data.get("train")
    if not isinstance(train, str) or not _ID.fullmatch(train):
        raise PolicyError('"train" must be the train\'s name in lower case (wolf)')
    raw = data.get("families")
    if not isinstance(raw, list) or not raw:
        raise PolicyError('"families" must list at least one model family')
    families: dict = {}
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise PolicyError(f'"families" entry {i + 1} needs an "id"')
        fid = item["id"].strip()
        if fid in families:
            raise PolicyError(f'"families" lists {fid} twice')
        arch, programs = _strings(item.get("arch"), f"{fid}: arch"), _strings(item.get("programs"), f"{fid}: programs")
        if not arch and not programs:
            raise PolicyError(f"{fid}: needs an arch or a program, or no run config of it could be told from another model's")
        for key in ("title", "maker", "shape"):
            if item.get(key) is not None and not isinstance(item[key], str):
                raise PolicyError(f"{fid}: {key} must be text")
        families[fid] = {"id": fid, "title": (item.get("title") or fid).strip(), "maker": (item.get("maker") or "").strip(), "shape": (item.get("shape") or "").strip(),
                         "arch": arch, "programs": tuple(p.lower() for p in programs), "repos": tuple(r.lower().strip("/") for r in _strings(item.get("repos"), f"{fid}: repos")),
                         "repos_as_written": _strings(item.get("repos"), f"{fid}: repos")}
    order = _strings(data.get("recommend"), '"recommend"') or tuple(families)
    unknown = [f for f in order if f not in families]
    if unknown:
        raise PolicyError(f'"recommend" names {unknown[0]}, which is not one of the families')
    start = data.get("start_excluded", "refuse")
    if start not in _START_MODES:
        raise PolicyError('"start_excluded" must be "refuse" or "allow"')
    net = data.get("network", {})
    if not isinstance(net, dict):
        raise PolicyError('"network" must be an object')
    mode = net.get("mode", "enforce")
    if mode not in _NET_MODES:
        raise PolicyError('"network": "mode" must be "off", "log" or "enforce"')
    assets = []
    for pattern in _strings(net.get("release_assets"), '"network": release_assets'):
        try:
            assets.append(re.compile(pattern))
        except re.error as exc:
            raise PolicyError(f'"network": the release_assets pattern {pattern!r} is not a regular expression ({exc})') from None
    title = data.get("title")
    if title is not None and (not isinstance(title, str) or not title.strip()):
        raise PolicyError('"title" must be text')
    excluded = tuple(x.lower() for x in _strings(data.get("excluded"), '"excluded"'))
    both = [x for x in excluded if x in families]
    if both:
        raise PolicyError(f'{both[0]} is in "families" and in "excluded"')
    not_named = _strings(data.get("not_named"), '"not_named"')
    return {"train": train, "title": (title or train.capitalize()).strip(), "families": families, "recommend": order, "start_excluded": start, "excluded": excluded,
            "not_named": not_named,
            "network": {"mode": mode, "denied_hosts": tuple(h.lower().strip(".") for h in _strings(net.get("denied_hosts"), '"network": denied_hosts')),
                        "release_repositories": tuple(r.lower().strip("/") for r in _strings(net.get("release_repositories"), '"network": release_repositories')),
                        "release_assets": tuple(assets)}}


def load() -> dict | None:
    """The policy of this Terminal's train, or None when it has none (no train_policy.json beside this module).  Read once.

    A file that is there but cannot be used raises PolicyError, now and at every later call: a Terminal whose policy is damaged stops with
    that sentence, it does not become a Terminal without a policy."""
    if not _state["read"]:
        policy = error = None
        try:
            text = POLICY_FILE.read_text(encoding="utf-8-sig")
        except (FileNotFoundError, NotADirectoryError):
            text = None
        except UnicodeDecodeError:                      # (a ValueError, not an OSError: without this line it would leave here as itself, with no file name)
            text, error = None, "it is not UTF-8 text"
        except OSError as exc:
            text, error = None, f"it cannot be read ({exc.strerror or exc})"
        if text is not None:
            try:
                policy = _check(json.loads(text))
            except PolicyError as exc:
                error = str(exc)
            except ValueError as exc:
                error = f"it is not JSON ({exc})"
        _state.update(read=True, policy=policy, error=error)
    if _state["error"]:
        raise PolicyError(f"The release policy of this Strata ({POLICY_FILE}) cannot be used: {_state['error']}. Strata does not run without it. "
                          "Install Strata again with the installer of your release.")
    return _state["policy"]


def active() -> bool:
    """Is this Terminal under a train policy."""
    return load() is not None


def name() -> str | None:
    """The train's name (wolf), or None without a policy."""
    policy = load()
    return policy["train"] if policy else None


def title() -> str | None:
    """The train's name as people read it (Wolf), or None without a policy."""
    policy = load()
    return policy["title"] if policy else None


def families() -> tuple:
    """The ids of the model families the train allows, in the file's order; () without a policy (which allows every family)."""
    policy = load()
    return tuple(policy["families"]) if policy else ()


def family(family_id: Any) -> dict | None:
    """One allowed family's entry ({"id", "title", "maker", "shape", "arch", "programs", "repos" (lower case), "repos_as_written"}), or None."""
    policy = load()
    return policy["families"].get(family_id.strip()) if policy and isinstance(family_id, str) else None


def allowed_family(family_id: Any) -> bool:
    """May this Terminal offer, set up and start this family.  Without a policy every family is allowed."""
    policy = load()
    if policy is None:
        return True
    return isinstance(family_id, str) and family_id.strip() in policy["families"]


def recommend_order() -> tuple:
    """The allowed families in the order a recommendation tries them."""
    policy = load()
    return tuple(policy["recommend"]) + tuple(f for f in policy["families"] if f not in policy["recommend"]) if policy else ()


def names_left_out(text: Any) -> list:
    """The words of the policy's "not_named" list that this text holds (letter case does not count).  They are the names of the models the train
    leaves out, as people write them.  This is about WORDING only: the text an assistant is given must hold none of them.  Nothing is allowed
    or refused by this list."""
    policy = load()
    low = str(text or "").lower()
    return [w for w in policy["not_named"] if w.lower() in low] if policy else []


def offer_words() -> str:
    """"Inkling-2-Mini (Thinking Machines) and NemoChonk-Nano-95B-A7B (Mistral AI)": what the train offers, for a sentence."""
    policy = load()
    if policy is None:
        return ""
    names = [f["title"] + (f" ({f['maker']})" if f["maker"] else "") for f in policy["families"].values()]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# --------------------------------------------------------------------------------------------------- names and run configs
def family_refused(family_id: Any) -> bool:
    """A value that IS a family id (setup's --family, a tool's family argument) and that the train does not allow.  Nothing named = not refused."""
    return active() and isinstance(family_id, str) and bool(family_id.strip()) and not allowed_family(family_id)


def name_refused(word: Any, family_id: Any = None) -> bool:
    """A typed or saved name that the train does not offer, for the places that cannot tell a family id from a size name (retired.is_name).

    With the family the request names: that family decides, whatever the size is called (a saved preset of another train names its family).
    Alone: only a word the policy lists under "excluded" (the ids of the families the train leaves out) is refused.  A size name alone is never
    refused here, because many are shared (UD-Q4_K_XL is a Qwen and an Inkling size, Ultra and Compact are Qwen4 and NemoChonk sizes) and
    the catalog, which holds only the train's families, answers it."""
    policy = load()
    if policy is None or not isinstance(word, str) or not word.strip():
        return False
    if isinstance(family_id, str) and family_id.strip():
        return not allowed_family(family_id)
    w = word.strip().lower()
    return w not in policy["families"] and w in policy["excluded"]


def _base(exe: Any) -> str:
    """The program's file name, whichever separator the config was written with (serve/inkling_kind.py _base)."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def _arch_family(arch: str) -> str | None:
    policy = load()
    return next((fid for fid, f in policy["families"].items() if arch in f["arch"]), None) if policy else None


def _exe_family(exe: str) -> str | None:
    """The allowed family whose engine program this is: `component:<program>`, or a file whose name starts with the program's name (as
    serve/inkling_kind.py and serve/nemochonk_kind.py tell their engines)."""
    policy = load()
    if policy is None:
        return None
    low, base = exe.strip().lower(), _base(exe)
    return next((fid for fid, f in policy["families"].items() if any(low == "component:" + p or base.startswith(p) for p in f["programs"])), None)


def _arch_exe(cfg: Mapping) -> tuple:
    """A run config's ("arch", "exe") as text, "" for one that is missing or not text."""
    return tuple(cfg.get(key).strip() if isinstance(cfg.get(key), str) else "" for key in ("arch", "exe"))


def config_family(cfg: Any) -> str | None:
    """The allowed family a run config belongs to, by its arch, else by its engine program; None when it names neither, or another model's."""
    if not isinstance(cfg, Mapping):
        return None
    arch, exe = cfg.get("arch"), cfg.get("exe")
    return (_arch_family(arch.strip()) if isinstance(arch, str) and arch.strip() else None) or (_exe_family(exe) if isinstance(exe, str) and exe.strip() else None)


def _strata_program(exe: str) -> bool:
    """Is this one of Strata's own programs by its name: `component:...`, `strata`, `strata-...`."""
    base = _base(exe)
    return exe.strip().lower().startswith("component:") or base in ("strata", "strata.exe") or base.startswith("strata-")


def config_refusal(cfg: Any) -> str | None:
    """Why the train does not start this run config ("train-arch", "train-engine", "train-family", "train-images", "train-reader"), or None.

    Every field that names a model or a program of Strata's must name an allowed family's: the arch; the engine program when it is one of
    Strata's (`strata`, `strata-...`, `component:...`); the family when the config carries one; the engine a "split_fallback" section would
    start instead, and the picture reader of a "vision" section, when they are Strata's programs of another model.  An "images" section
    (image generation) is refused: no family of a train has one.  A config that names no engine at all (no "exe", no "arch": the front end
    of `--engine remote`) is not refused for that here; the server fills both in from the model file's name, and the hook on
    serve/server.py judges the config again as the server would rewrite it.  The config a server on the scripted engine was started with
    is not judged as a model in that server's own process (hook "server"); what the server sets up for every engine is judged there too
    (scripted_refusal).  None without a policy, and with "start_excluded": "allow"."""
    policy = load()
    if policy is None or policy["start_excluded"] != "refuse" or not isinstance(cfg, Mapping):
        return None
    arch, exe = _arch_exe(cfg)
    if (arch, exe) in _scripted:
        return scripted_refusal(cfg)                    # this process serves that config on the scripted engine (hook "server"): its program is never started
    if arch and not _arch_family(arch):
        return "train-arch"
    if exe and not _exe_family(exe) and (_strata_program(exe) or not arch):       # (an engine the person built under another name, with an allowed arch, is theirs to run)
        return "train-engine"
    named = cfg.get("family")
    if isinstance(named, str) and named.strip() and not allowed_family(named):
        return "train-family"
    fallback = cfg.get("split_fallback")
    other = fallback.get("exe") if isinstance(fallback, Mapping) else None
    if isinstance(other, str) and other.strip() and _strata_program(other) and not _exe_family(other):
        return "train-engine"                           # the engine the server starts when the first one does not come up (serve/server.py start_engine_or_fallback)
    if scripted_refusal(cfg):
        return "train-images"
    vision = cfg.get("vision")
    reader = vision.get("exe") if isinstance(vision, Mapping) else None
    if isinstance(reader, str) and reader.strip() and _strata_program(reader) and not _exe_family(reader):
        return "train-reader"                           # (the train's own models read pictures inside their own engine; only setups of other families write this section)
    return None


def scripted_refusal(cfg: Any) -> str | None:
    """Why the train does not serve this run config even on the scripted engine (--engine mock), or None.  The scripted engine starts no
    program and reads no weights, so the engine a config names is not judged there.  An "images" section is: serve/server.py sets image
    generation up for every engine, and a request would then run the picture model.  (The picture reader of a "vision" section is started
    for `--engine strata` only.)  None without a policy, and with "start_excluded": "allow"."""
    policy = load()
    if policy is None or policy["start_excluded"] != "refuse" or not isinstance(cfg, Mapping):
        return None
    return "train-images" if isinstance(cfg.get("images"), Mapping) and cfg["images"] else None


def config_file_refusal(path: Any) -> str | None:
    """Why this Strata does not start the run config in this file, or None (also for a file that cannot be read): upstream's own answer for a
    DeepSeek config (retired.config_file_reason, which under a policy carries the train's reasons too), else the train's."""
    from strata_control import retired
    try:
        why = retired.config_file_reason(path)
    except Exception:                                   # noqa: BLE001 - a file upstream cannot judge is read once more below
        why = None
    if why:
        return why
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return config_refusal(cfg)


# ------------------------------------------------------------------------------------------------------------- the words
def _plain(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")      # (the sentences below are str.format templates: upstream fills in {name}, {size}, {folder}, {why})


def sentences() -> dict:
    """The train's own wording of upstream's DeepSeek sentences (strata_control/retired.py: the same names, the same placeholders).  They never
    name a model to choose that the train does not offer, and they are true for a DeepSeek model as well."""
    t, offer = _plain(title() or ""), _plain(offer_words())
    return {
        "REFUSED": f"{{name}} is not a model of this Strata. This is the {t} release, which runs only {offer}, so it was not started.",
        "NEXT": "Run `strata launch` to choose one of those models. If you no longer need the other files, you can delete that folder to free the space.",
        "ROW": f"Not run by the {t} release of Strata.",
        "ROW_FILES": f"Not run by the {t} release of Strata. {{size}} in {{folder}}.",
        "NOT_OFFERED": f"The {t} release of Strata does not offer that model. It offers only {offer}. Run `strata launch` to choose one.",
        "OWN_FILES": f"These model files ({{size}} in {{folder}}) are not a model the {t} release of Strata runs; nothing in the folder was changed. It runs only {offer}.",
        "OWN_FILES_NOSIZE": f"These model files (in {{folder}}) are not a model the {t} release of Strata runs; nothing in the folder was changed. It runs only {offer}.",
        "SERVER": f"[strata] this config runs a model that the {t} release of Strata does not run ({{why}}), so the server stops here. The model files were not changed.",
        "LEFT_AS_IS": f"{{name}}: not a model of the {t} release of Strata, left as it is.",
    }


#: the reasons, as the server's line says them.  "name" is upstream's own reason for a saved model name it refuses; upstream words it "DeepSeek
#: model name", and under a policy the names the train leaves out are refused by the same check, so the train's words are true for both.
WHY = {"train-arch": "its arch is not one of this release's models", "train-engine": "its engine program is not one of this release's",
       "train-family": "its family is not one of this release's", "train-images": "it carries an image generation section, which this release does not run",
       "train-reader": "its picture reader is not one of this release's programs", "name": "its model name is not one of this release's"}


def server_line(reason: str) -> str:
    """The line a server prints when it stops for this reason: the train's sentence, with upstream's words for upstream's own reasons."""
    from strata_control import retired
    return sentences()["SERVER"].format(why=WHY.get(reason) or getattr(retired, "WHY", {}).get(reason, reason))


def not_offered(what: str | None = None) -> str:
    """One sentence for a refusal: "<what> is not part of the Wolf release of Strata. It offers only ..." (no policy: an empty string)."""
    if not active():
        return ""
    return f"{what or 'That model'} is not part of the {title()} release of Strata. It offers only {offer_words()}."


# ------------------------------------------------------------------------------------------------------- the network rule
def _loopback(host: str) -> bool:
    if host in ("localhost", "ip6-localhost") or host.endswith(".localhost"):
        return True
    try:
        import ipaddress
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _hub_repository(segments: list) -> str | None:
    """"org/repo" (lower case) when the path is a model hub's file or listing address, on any host (a mirror of the hub has the same paths):
    /<org>/<repo>/resolve|raw|blob/..., the same under /models/ or /datasets/ (the form of another hub), /api/models/<org>/<repo>... and
    /api/v1/models/<org>/<repo>...  None for any other path."""
    if len(segments) >= 4 and segments[0] == "api" and segments[1] == "models":
        return f"{segments[2]}/{segments[3]}".lower()
    if len(segments) >= 5 and segments[0] == "api" and segments[2] == "models":
        return f"{segments[3]}/{segments[4]}".lower()
    at = next((i for i, s in enumerate(segments) if s in _HUB_MARKS), None)
    return f"{segments[at - 2]}/{segments[at - 1]}".lower() if at is not None and at >= 2 else None


def url_reason(url: Any, redirected: bool = False) -> tuple | None:
    """Why the train's rule refuses this address, as (kind, what): ("host", the host), ("release", the file) or ("repo", "org/repo"); None when
    it passes.  The rule, whatever the network mode is:

    * anything that is not http(s), and this computer's own addresses, pass;
    * a host under "denied_hosts" (the host itself and its subdomains) is refused, also as the target of a redirect;
    * the target of a redirect passes (the address that led to it passed: the hubs and GitHub hand a download to a storage host);
    * a GitHub release download passes only from a repository under "release_repositories" and for a file name that matches one of
      "release_assets" (weights are published as release files too);
    * a model hub address passes only for a repository of an allowed family (see _hub_repository; letter case does not count);
    * an address whose path holds a "." or ".." part is refused: it could name one repository and fetch from another;
    * everything else passes: it is not how weights are fetched.

    The path is judged as the server will read it (%2F is a "/").  Limits, by design: a weights file on a host that is not a hub and not
    GitHub passes (nothing in Strata fetches from one, and the switches that could be pointed at one are refused where they are used); the
    FIRST of /resolve/, /raw/ or /blob/ in a path says where the repository is, so a mirror whose own address has such a part in front is
    not understood; a repository with no owner (/gpt2/resolve/...) passes."""
    policy = load()
    if policy is None:
        return None
    from urllib.parse import unquote, urlsplit
    try:
        parts = urlsplit(str(url))
        host = (parts.hostname or "").lower().strip(".")
    except ValueError:
        return ("host", str(url)[:120])                 # an address that cannot be read is not fetched under a policy
    if parts.scheme.lower() not in ("http", "https") or not host or _loopback(host):
        return None
    net = policy["network"]
    if any(host == h or host.endswith("." + h) for h in net["denied_hosts"]):
        return ("host", host)
    if redirected:
        return None
    segments = [s for s in unquote(parts.path).split("/") if s]
    if any(s in (".", "..") for s in segments):
        return ("address", "/".join(segments)[:120])
    if host in _GITHUB:
        asset = None
        if len(segments) >= 6 and segments[2] == "releases" and segments[3] == "download":
            asset = segments[5]
        elif len(segments) >= 6 and segments[2] == "releases" and segments[3] == "latest" and segments[4] == "download":
            asset = segments[5]
        if asset is None:
            return None
        repo_ok = not net["release_repositories"] or f"{segments[0]}/{segments[1]}".lower() in net["release_repositories"]
        return None if repo_ok and any(p.search(asset) for p in net["release_assets"]) else ("release", asset)
    repo = _hub_repository(segments)
    if repo is None or any(repo in f["repos"] for f in policy["families"].values()):
        return None
    return ("repo", repo)


def url_allowed(url: Any) -> bool:
    """Does the train's rule let this address be fetched (the rule itself, whatever "mode" is; True without a policy)."""
    return url_reason(url) is None


@functools.lru_cache(maxsize=1)
def _refusal_type():
    """The error a refused fetch raises.  It is a urllib URLError (an OSError), the type every caller of an opener already handles as a failed
    download: it is not retried (netpolicy.kind: "other") and its text is the plain sentence.  Made on first use, so that the Terminal's start
    (strata_cli/handover.py imports this module) does not import urllib."""
    import urllib.error

    class Refused(urllib.error.URLError):
        """A fetch the release train's policy does not allow."""

        def __init__(self, sentence: str, url: str = "", why: tuple | None = None):
            super().__init__(sentence)
            self.url, self.why, self.train = url, why, name()

        def __str__(self) -> str:
            return str(self.reason)
    return Refused


def refusal_sentence(url: Any, why: tuple) -> str:
    kind, what = why
    thing = {"host": f"the host {what}", "release": f"the release file {what}", "repo": f"the model repository {what}",
             "address": f"the address {what} (its path does not say plainly where it leads)"}.get(kind, str(what))
    return f"Not downloaded: {thing} is not part of the {title()} release of Strata, which fetches only {offer_words()}."


def check_url(url: Any, redirected: bool = False) -> None:
    """The guard on one fetch: nothing for an address the rule passes, and for network mode "off".  Mode "log" notes a refused address
    (net_log(), one line on stderr) and lets it through; "enforce" raises the error of _refusal_type().

    A caller may word a failed fetch its own way ("there is no internet connection", with advice to copy the file by hand), so "enforce"
    also says the true reason on stderr, once for each address."""
    policy = load()
    if policy is None or policy["network"]["mode"] == "off":
        return
    why = url_reason(url, redirected)
    if why is None:
        return
    sentence = refusal_sentence(url, why)
    if policy["network"]["mode"] == "log":
        _net_log.append((str(url), why))
        del _net_log[:-_NET_LOG_KEEP]
        try:
            sys.stderr.write(f"[strata] train policy ({policy['train']}, log only): {sentence} {url}\n")
        except (OSError, ValueError, AttributeError):   # (stderr closed, or None in a program with no console)
            pass
        return
    if str(url) not in _said:
        _said.append(str(url))
        del _said[:-_SAID_KEEP]
        try:
            sys.stderr.write(f"[strata] {sentence}\n")
        except (OSError, ValueError, AttributeError):   # (stderr closed, or None in a program with no console: the error below still carries the sentence)
            pass
    raise _refusal_type()(sentence, str(url), why)


def net_log() -> list:
    """Network mode "log": the (address, reason) pairs the rule would have refused in this process (the last 200)."""
    return list(_net_log)


# -------------------------------------------------------------------------------------------------------------- the hooks
def hook_line(hook_name: str) -> str:
    """The one line the bake step writes into the file of this hook (HOOK_SITES): it runs hook(name, globals()) in that module.  A site with
    "path" gets the same line behind a prefix that makes strata_control importable; the line of every site ENDS with the same text."""
    site = next((s for s in HOOK_SITES if s["hook"] == hook_name), None)
    if site is None:
        raise HookError(f"there is no train policy hook called {hook_name!r}")
    return (_HOOK_PATH.format(up=int(site["path"])) if site.get("path") else "") + _HOOK_CALL.format(name=hook_name)


def hook(hook_name: str, namespace: dict) -> None:
    """Apply one hook to the module whose globals() are `namespace`.  Without a policy file: nothing at all.  Raises HookError for an unknown
    name or a module that no longer has what the hook changes.

    A policy file that cannot be used ENDS THE PROGRAM here, with the sentence alone (`strata: The release policy ... cannot be used`): a
    hooked module is being loaded, and an error of the usual kind could be caught by the `except Exception` around an import somewhere in
    upstream's code, which would leave that place running without its check.  (load() itself raises PolicyError, for --show and the self-test.)"""
    apply = _HOOKS.get(hook_name)
    if apply is None:
        raise HookError(f"there is no train policy hook called {hook_name!r}")
    try:
        policy = load()
    except PolicyError as exc:
        raise SystemExit(f"strata: {exc}") from None
    if policy is None:
        return
    apply(namespace)
    _applied.setdefault(hook_name, []).append(str(namespace.get("__name__")))


def applied() -> dict:
    """{hook name: [module names]} of the hooks applied in this process."""
    return {k: list(v) for k, v in _applied.items()}


def pruned() -> dict:
    """{module name: {table: [family ids]}}: what the catalog hooks took out of the tables in this process."""
    return {k: {t: list(ids) for t, ids in v.items()} for k, v in _pruned.items()}


def _need(namespace: dict, hook_name: str) -> None:
    """HookError unless the module has everything HOOK_NEEDS lists for this hook (`Class.method`: a method of that class)."""
    missing = []
    for n in HOOK_NEEDS[hook_name]:
        owner, _dot, method = n.partition(".")
        if owner not in namespace or (method and method not in getattr(namespace[owner], "__dict__", {})):
            missing.append(n)
    if missing:
        raise HookError(f"train policy hook {hook_name!r}: {namespace.get('__name__')} no longer has {', '.join(missing)}. The hook was written for upstream's code as it was; "
                        "it has to be looked at again before a release of this train.")


def _wrap(namespace: dict, func_name: str, make: Callable) -> None:
    """namespace[func_name] = make(the function that is there), once: a function this module already wrapped is left as it is."""
    current = namespace[func_name]
    if getattr(current, _MARK, None):
        return
    wrapped = functools.wraps(current)(make(current))
    setattr(wrapped, _MARK, name())
    namespace[func_name] = wrapped


def _wrap_method(cls: type, method: str, make: Callable) -> None:
    raw = cls.__dict__[method]
    static = isinstance(raw, staticmethod)
    current = raw.__func__ if static else raw
    if getattr(current, _MARK, None):
        return
    wrapped = functools.wraps(current)(make(current))
    setattr(wrapped, _MARK, name())
    setattr(cls, method, staticmethod(wrapped) if static else wrapped)


def _prune_tables(namespace: dict) -> dict:
    """Take every family the train does not allow out of the module's family tables (dicts named ...FAMILIES, keyed by family id), in place:
    other names for the same dict (PREVIEW_FAMILIES) and readers that hold it see the change.  Returns {table: [ids taken out]}."""
    out: dict = {}
    seen: set = set()
    for key, table in list(namespace.items()):
        if not _FAMILY_TABLE.fullmatch(str(key)) or not isinstance(table, dict) or id(table) in seen:
            continue
        seen.add(id(table))
        gone = [fid for fid in list(table) if not allowed_family(fid)]
        for fid in gone:
            del table[fid]
        if gone:
            out[key] = gone
    if out:
        _pruned.setdefault(str(namespace.get("__name__")), {}).update(out)
    return out


# ---- retired.py
def _hook_retired(ns: dict) -> None:
    words = sentences()
    _need(ns, "retired")
    gone = [key for key in words if key not in HOOK_NEEDS["retired"]]
    if gone:
        raise HookError(f"train policy hook 'retired': HOOK_NEEDS does not list the sentence {gone[0]}")
    for key, text in words.items():
        ns[key] = text                                  # (refusal(), row_line(), own_files(), server_line(), left_as_is() read them at each call)
    ns["WHY"] = {**ns["WHY"], **WHY}
    upstream_config_reason = ns["config_reason"]
    if getattr(upstream_config_reason, _MARK, None):
        upstream_config_reason = upstream_config_reason.__wrapped__
    deepseek_stem = "strata-" + ns["TAG"]

    def is_name(upstream):
        def is_name(word: Any, family: Any = None) -> bool:
            return bool(upstream(word, family)) or name_refused(word, family)
        return is_name

    def config_reason(upstream):
        def config_reason(cfg: Any) -> str | None:
            return upstream(cfg) or config_refusal(cfg)       # (config_file_reason calls this one, so a config FILE of another train is refused too)
        return config_reason

    def title_of(upstream):
        def title(cfg: Mapping | None = None, path: Any = None) -> str:
            stem = Path(str(path)).stem if path else ""
            if stem.lower().startswith(deepseek_stem) or upstream_config_reason(cfg):
                return upstream(cfg, path)                    # a DeepSeek model keeps the name setup showed it under
            found = cfg if isinstance(cfg, Mapping) else (ns["read_config"](path) if path else None)
            named = (found or {}).get("model_name") or (found or {}).get("title")
            return str(named) if isinstance(named, str) and named.strip() else (stem or "This model")
        return title

    _wrap(ns, "is_name", is_name)
    _wrap(ns, "config_reason", config_reason)
    _wrap(ns, "title", title_of)


# ---- models.py
def _hook_models(ns: dict) -> None:
    _need(ns, "models")
    refused = ns["ProfileError"]

    def plan_import(upstream):
        def plan_import(raw_path: str) -> dict:
            plan = upstream(raw_path)
            picked = plan.get("candidate_selection") if isinstance(plan, dict) else None
            if isinstance(picked, dict) and family_refused(picked.get("family")):     # upstream's own reading of the files says which family they are
                from strata_control import retired
                raise refused(retired.own_files(raw_path), 5)                         # the same error, exit code and (train) words as its DeepSeek refusal a few lines in
            return plan
        return plan_import
    _wrap(ns, "plan_import", plan_import)


# ---- model_scan.py
def _hook_model_scan(ns: dict) -> None:
    _need(ns, "model_scan")

    def build_sets(upstream):
        def build_sets(setup=None) -> list:
            return [s for s in upstream(setup) if not family_refused(s.get("family"))]
        return build_sets

    def generic_sets(upstream):
        def _generic_sets(*args, **kwargs) -> list:
            # a split set the scan knows only by its file names (upstream pins those file by file): one of a family the train leaves out stays in the list as the
            # person's own files, but it is nothing to start, and no missing part of it is named with a size and a place to download it from
            found = upstream(*args, **kwargs)
            for build in found:
                if isinstance(build, dict) and family_refused(build.get("family")):
                    build["can_start"] = False
                    build["missing"] = [{**m, "bytes": None, "source": ""} for m in build.get("missing") or [] if isinstance(m, dict)]
                    build["download_gb"] = 0.0
                    build["note"] = sentences()["ROW"]
            return found
        return _generic_sets
    _wrap(ns, "build_sets", build_sets)
    _wrap(ns, "_generic_sets", generic_sets)


# ---- netpolicy.py
def _hook_netpolicy(ns: dict) -> None:
    _need(ns, "netpolicy")
    request = ns["urllib"].request

    class TrainGuard(request.BaseHandler):
        """Checks every http(s) request an opener is about to send, the ones a redirect leads to included, against the train's rule."""

        def http_request(self, req):
            check_url(req.full_url, redirected=bool(getattr(req, "redirect_dict", None)))      # (urllib's redirect handler gives the request it makes a redirect_dict)
            return req

        https_request = http_request

    def with_guard(upstream):
        def opener_with_guard(*handlers, stall: float | None = None):
            return upstream(*handlers, TrainGuard(), stall=stall)
        return opener_with_guard
    ns["TrainGuard"] = TrainGuard
    _wrap(ns, "build_opener", with_guard)
    ns["_OPENER"] = None                                      # (an opener made before the hook, if any, is made again with the guard)


# ---- handover.py
def _same_train(folder: Any) -> bool:
    """Does the Control in this folder carry this train's policy (its own strata_control/train_policy.json names the same train)."""
    try:
        data = json.loads((Path(folder) / "strata_control" / POLICY_NAME).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("train") == name()


def _hook_handover(ns: dict) -> None:
    _need(ns, "handover")

    def find_target(upstream):
        def find_target(running: str, environ=None, root: Path | None = None):
            folder, version, problem = upstream(running, environ, root)
            if folder is not None and not _same_train(folder):
                return None, None, None                       # a newer Control of another release (or of none): nothing to do, this Terminal keeps running
            return folder, version, problem
        return find_target
    _wrap(ns, "find_target", find_target)


# ---- strata_cli/drafting_cmd.py
def _hook_drafting(ns: dict) -> None:
    _need(ns, "drafting")

    def missing(upstream):
        def _inkling_missing_drafter(a):
            if not inkling_drafter_allowed():
                return None                                   # not one of the train's files: nothing is missing, so `plan` asks for no download and `fetch` fetches nothing
            return upstream(a)
        return _inkling_missing_drafter

    def answer(a, machine: bool, refused: str | None) -> int:
        """What the command says when upstream's code is not entered: the refusal (exit code 2), or "Nothing to download." in upstream's own shapes."""
        if refused:
            if machine:
                print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": "not_offered", "message": refused}}, ensure_ascii=False))
            else:
                print(f"strata: {refused}", file=sys.stderr)
            return 2
        line = "Nothing to download."
        if not machine:
            print(line)
        elif getattr(a, "drafting_command", None) == "plan":
            print(json.dumps({"schema_version": 1, "ok": True, "needed": False, "tuned_needed": False, "mtp_here": False, "mtp_needed": False, "mtp_gb": 0.0,
                              "serves": False, "ready": True, "gb": 0.0, "drafter": "off", "choice": "off" if getattr(a, "mode", None) == "off" else "auto",
                              "split": False, "note": "", "line": line, "text": line, "support": "none", "support_line": line}, ensure_ascii=False))
        else:
            print(json.dumps({"schema_version": 1, "ok": True, "event": "result", "pack": None, "skipped": True, "message": line}, ensure_ascii=False))
        return 0

    def run(upstream):
        def run(a) -> int:
            # Upstream's run() has three kinds of path: Inkling-2-Mini's drafter (a file beside the model), Hy4-Flash's line, and everything else, which is the
            # Qwen3.8 drafter (also for a command that names nothing) and Qwen4's refresh.  Under a policy only the first is entered, and only for a model
            # of the train; every other request is answered here, so no drafter of a model the train leaves out is named, sized or fetched.
            machine = getattr(a, "output", None) in ("json", "jsonl")
            fam, model, cfg = getattr(a, "family", None), getattr(a, "model", None), None
            if getattr(a, "config", None):
                try:
                    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    cfg = None
            if getattr(a, "drafting_command", None) == "refresh":
                return answer(a, machine, not_offered("Making that model's draft layer again"))
            if family_refused(fam) or (not (isinstance(fam, str) and fam.strip()) and name_refused(model)):
                return answer(a, machine, not_offered("The drafter of that model"))
            if cfg is not None and config_file_refusal(a.config):
                return answer(a, machine, not_offered("The drafter of that model"))
            asked = a
            if not (isinstance(fam, str) and fam.strip()) and config_family(cfg):
                import argparse
                asked = argparse.Namespace(**{**vars(a), "family": config_family(cfg)})      # the run config says which of the train's models it is
            if ns["_is_inkling_drafting"](asked):
                return upstream(asked)
            return answer(a, machine, None)
        return run
    _wrap(ns, "_inkling_missing_drafter", missing)
    _wrap(ns, "run", run)


# ---- strata_control/hy4_gguf.py, strata_cli/tier_update_cmd.py, strata_cli/route_move_cmd.py: modules that serve one family
def _hook_hy4_gguf(ns: dict) -> None:
    _need(ns, "hy4_gguf")

    def canonical(upstream):
        def canonical(name: object):
            # `strata launch --model Q4_K_M` asks this before it looks at the catalog, and answers a name it knows with advice to get that build
            # (strata_cli/launch/cmd.py).  While the family is not the train's no name is one of its builds, and the catalog's own answer follows.
            return upstream(name) if allowed_family(ns["FAMILY"]) else None
        return canonical
    _wrap(ns, "canonical", canonical)


def _one_family_command(ns: dict, hook_name: str, runner: str, result_key: str) -> None:
    """`strata models update` and `strata models move-to-main`: each is for installed models of one family (Qwen4-35B-A3B) and ends in a setup.py switch
    that the hook on setup.py refuses too.  While that family is not the train's: the command stops with the train's sentence, nothing is offered
    (check), and the function the launch calls (run_update / run_move) starts no process and answers "it did not happen", with the reason."""
    _need(ns, hook_name)

    def off() -> bool:
        from strata_control import qwen4_family
        return not allowed_family(qwen4_family.FAMILY)

    def run(upstream):
        def run(a) -> int:
            if not off():
                return upstream(a)
            said = not_offered("Updating or moving an installed model of another family")
            if getattr(a, "output", None) in ("json", "jsonl"):
                print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": "not_offered", "message": said}}, ensure_ascii=False), flush=True)
            else:
                print(f"strata: {said}", file=sys.stderr)
            return 2
        return run

    def check(upstream):
        def check(cfg_path, *args, **kwargs):
            return None if off() else upstream(cfg_path, *args, **kwargs)
        return check

    def work(upstream):
        def guarded(cfg_path, *args, **kwargs) -> dict:
            if not off():
                return upstream(cfg_path, *args, **kwargs)
            return {"needed": False, result_key: False, "failed": True, "reason": "train",
                    "note": not_offered("Updating or moving an installed model of another family") + " Nothing was changed."}
        return guarded
    _wrap(ns, "run", run)
    _wrap(ns, "check", check)
    _wrap(ns, runner, work)


def _hook_tier_update(ns: dict) -> None:
    _one_family_command(ns, "tier_update", "run_update", "updated")


def _hook_route_move(ns: dict) -> None:
    _one_family_command(ns, "route_move", "run_move", "moved")


# ---- strata_cli/launch/custom.py
def _hook_custom(ns: dict) -> None:
    _need(ns, "custom")

    def refused(entry: Any) -> bool:
        """A build of the person's own (a run config with "custom": true, written by another Terminal) whose base model is not the train's."""
        if not isinstance(entry, Mapping):
            return False
        return family_refused(entry.get("base_family")) or bool(config_refusal(entry.get("cfg"))) or bool(config_file_refusal(entry.get("path")))

    def find(upstream):
        def find(catalog: Any, name: str):
            # `strata launch --model <name>` looks here first and takes the family from the run config (use_installed).  A build whose base model the train
            # leaves out is not launched: the command stops with the train's sentence (cmd.py prints a ValueError as `strata: ...`, exit code 2).
            # entries() itself is left whole: run_tag() reads it so that two builds never share one run config, and the model list shows a build only
            # under a family it lists.
            found = upstream(catalog, name)
            if found is not None and refused(found):
                raise ValueError(sentences()["NOT_OFFERED"])
            return found
        return find

    def use_installed(upstream):
        def use_installed(s: Any, entry: dict) -> None:
            if refused(entry):
                raise ValueError(sentences()["NOT_OFFERED"])
            return upstream(s, entry)
        return use_installed
    _wrap(ns, "find", find)
    _wrap(ns, "use_installed", use_installed)


# ---- setup.py
def drafter_fetch_allowed(urls: Any) -> bool:
    """May a drafter that comes from these addresses be fetched: at least one of them passes the train's rule.  (Inkling-2-Mini's DFlash 2 file
    comes from two repositories of its own; while the policy lists them under the family's "repos", as Wolf's does, this is True and setup
    fetches it as upstream does.)"""
    return any(url_allowed(u) for u in (urls or ()))


def inkling_drafter_allowed(inkling_family: Any = None) -> bool:
    """May this Terminal fetch Inkling-2-Mini's DFlash 2 file (dflash2.safetensors): one of the addresses strata_control/inkling_family.py gives
    for it passes the train's rule.  True without a policy.  It reads the policy's data only: the drafter is on while its repositories are listed
    under the family's "repos" (Wolf lists them) and off when they are taken out, with no change to the code."""
    if not active():
        return True
    if inkling_family is None:
        from strata_control import inkling_family
    name = inkling_family.DFLASH2_FILE
    return drafter_fetch_allowed([u for source in inkling_family.sources_for(name) for u in inkling_family.urls_for(name, source)])


def _is_flag(token: Any, flag: str, known: Any = None) -> bool:
    """Is this command-line word the option `flag` (`--flag` or `--flag=VALUE`).  With `known`, the option names of the program's parser, also a
    shortened form as argparse takes one (`--fam`, `--famil=x` for --family): a beginning of the flag, of three characters or more, that is
    not itself another option (`--update` is not a short `--update-tier`).  argparse refuses a beginning that two options share; counting
    it here as well only refuses more."""
    head = str(token).split("=", 1)[0]
    return head == flag or (known is not None and head not in known and len(head) >= 3 and head.startswith("--") and flag.startswith(head))


def _argv_values(argv: list, flag: str, known: Any = None) -> list:
    """Every value `--flag VALUE` or `--flag=VALUE` gives in a command line, in order (argparse keeps the last one)."""
    out = []
    for i, v in enumerate(argv):
        if not _is_flag(v, flag, known):
            continue
        if "=" in str(v):
            out.append(str(v).split("=", 1)[1])
        elif i + 1 < len(argv):
            out.append(str(argv[i + 1]))
    return out


def _argv_names(argv: list, flag: str, known: Any = None) -> bool:
    """Does the command line carry this option at all."""
    return any(_is_flag(v, flag, known) for v in argv)


def _spelled_out(token: Any, flag: str, known: Any) -> Any:
    """`--fam` or `--famil=x` written out as the whole flag, so that every reader of the command line (this module, setup.py's own first look,
    argparse) sees the same option.  Four characters or more: `--fa` is the shortest beginning of --family that setup's argparse takes."""
    if not isinstance(token, str):
        return token
    head, eq, value = token.partition("=")
    return flag + eq + value if head != flag and len(head) >= 4 and _is_flag(token, flag, known) else token


def _code_names(fn: Any) -> set:
    """Every name a function's code uses, the code of the functions written inside it included."""
    out: set = set()
    todo = [getattr(getattr(fn, "__wrapped__", fn), "__code__", None)]
    while todo:
        code = todo.pop()
        if code is None:
            continue
        out.update(code.co_names)
        out.update(c for c in code.co_consts if isinstance(c, str))
        todo.extend(c for c in code.co_consts if hasattr(c, "co_names"))
    return out


#: where setup.py's main() has to go through for this hook's guards to hold: the place it chooses a family by itself on a PC (menu_families), the
#: Mac's setups, the two setups for an Intel card, the pack-only path, the place it judges a size of its main engine's models for this PC
#: (model_fit_label: the list `--check` prints, and the size menu) and the question it asks before a setup it expects to go badly
#: (confirm_risk: the RAM warning and the stop).  All are wrapped below.
_SETUP_PLACES = ("menu_families", "mac_setup", "mac_control_setup", "sycl_setup", "intel_control_setup", "prepare_pack_only", "model_fit_label", "confirm_risk")
#: the setup and install functions main() calls that were read for this hook, on upstream v0.2.35.  Each is wrapped here or ends in a wrapped
#: install_<family>(a, family, ...).  A name main() calls that is not in this list stops the hook: a new path has to be read first.
_SETUP_REVIEWED = ("feed_models_setup", "intel_control_setup", "ling32_intel_setup", "nemochonk_intel_setup", "mac_control_setup", "mac_hy4_setup", "mac_inkling_setup",
                   "mac_ling32_setup", "mac_nemochonk_setup", "mac_qwen4_setup", "mac_setup", "sycl_setup", "install_own_path", "install_hy4_flash", "install_inkling2",
                   "install_ling32_air", "install_nemochonk", "install_qwen4", "install_cascade3")
#: the title main() prints on a PC when no family is named: "Strata - " + this + " on a normal PC ..." (the hook puts the train's name there)
_PC_TITLE = ("Qwen3.8-Flash-Next", " on a normal PC")
#: main()'s RAM lines on a PC, in the pieces main() holds.  main() judges every PC by the smallest size of its main engine's models (MODELS), before
#: it looks at the family, so a setup of the train's own models gets these lines too.  Where the train offers none of those sizes the hook says
#: whose figure it is (_hook_setup: ram_words).  With 8 GB of RAM and a figure of 32 GB the lines are:
#:   the warning, confirm_risk's msg:   "RAM: 8" + _PC_RAM_NEEDS + "32" + _PC_RAM_WHY
#:   the stop, confirm_risk's stop:     "RAM: 8" + _PC_RAM_NEEDS + "32 GB", and under it the hint _PC_RAM_HINT
#:   the line of ok() or warn():        "RAM: 8" + _PC_RAM_LESS[0] + "32" + _PC_RAM_LESS[1], and after it what main() adds for its low-RAM mode
#: (`--check` says only the last one; a setup that goes on says the warning and then the last one.)
_PC_RAM_NAME = " (the Coder)"                             # the model these words name
_PC_RAM_NEEDS = " GB - the smallest model" + _PC_RAM_NAME + " needs about "
_PC_RAM_WHY = (" GB: Strata keeps all of the model's experts in RAM (23-50 GB, whatever the GPU), so the OS will page them from disk. "
               "Expect it to be very slow, and it may not start at all.")
_PC_RAM_HINT = ("Strata keeps all of the model's experts in RAM (23-50 GB, whatever the GPU) and the GPU holds a copy of the most-used ones: it needs 32 GB of RAM "
                "or more (48 GB for the full model); --model NAME --yes installs one anyway")
_PC_RAM_LESS = (" GB (less than the ", " GB the smallest model needs)")
#: all of them: main() has to hold each one exactly as it is here, or the hook stops (the hook puts other words in their place, so a sentence that
#: upstream changed would be lost without a word)
_PC_RAM = (_PC_RAM_NEEDS, _PC_RAM_WHY, _PC_RAM_HINT, *_PC_RAM_LESS)
#: setup.py's switches for an installed model of one family (Qwen4-35B-A3B: the v3 update, the draft layer made again, the move to the main engine)
_QWEN4_SWITCHES = ("--update-tier", "--refresh-draft-layer", "--move-to-main")


def setup_main_problem(ns: Mapping) -> str | None:
    """What is wrong with setup.py's main() as this hook needs it, or None.  The hook guards a setup that names no model at the places
    main() goes through (_SETUP_PLACES).  If upstream moves that choice into main() itself, or adds a setup path of its own, the guards
    would still be "in place" and no longer be on the way: so main()'s own names are read here, and anything new stops the hook."""
    names = _code_names(ns.get("main"))
    if not names:
        return "setup.py's main is not a function this hook can read"
    gone = [n for n in _SETUP_PLACES if n not in names]
    if gone:
        return f"setup.py's main() no longer goes through {', '.join(gone)}: the hook's guard there is no longer on the way (a setup that names no model, the list of sizes)"
    new = sorted(n for n in names if (n.endswith("_setup") or n.startswith("install_")) and callable(ns.get(n)) and n not in _SETUP_REVIEWED)
    if new:
        return f"setup.py's main() calls {', '.join(new)}, which nobody has read for this train (_SETUP_REVIEWED)"
    if _PC_TITLE[0] not in names or not any(n.startswith(_PC_TITLE[1]) for n in names):
        return "setup.py's main() no longer prints the title this hook rewords (_PC_TITLE)"
    changed = [w for w in _PC_RAM if w not in names]
    if changed:
        return f"setup.py's main() no longer says the RAM lines this hook rewords (_PC_RAM): it does not hold {changed[0]!r}"
    return None


def standin_main(ns: dict, reached: list) -> None:
    """For the self-test and the tests: put a main() into a copy of setup.py that only notes the command line it was reached with, so that the
    hook can be tried and nothing is installed.  It names what upstream's main() names (the setup and install functions, the title), so the
    hook's look at main() gives the same answer for it.  Call it BEFORE the hook wraps main."""
    real = _code_names(ns["main"])
    names = sorted(n for n in real if n.isidentifier() and n in ns and (n in _SETUP_PLACES or n.endswith("_setup") or n.startswith("install_")))
    words = sorted(n for n in real if n == _PC_TITLE[0] or n.startswith(_PC_TITLE[1]) or n in _PC_RAM or n.startswith("--"))       # (and the option names: the hook reads them from main())
    ns["_train_policy_reached"] = reached
    source = ("def main():\n    _train_policy_reached.append(list(sys.argv[1:]))\n    if _train_policy_reached is None:\n"
              "        return (" + "".join(n + ", " for n in names) + "".join(repr(w) + ", " for w in words) + ")\n    return 0\n")
    exec(compile(source, "<the train policy's stand-in for setup.main>", "exec"), ns)       # (in the copy's own namespace: the names are its globals)


def _hook_setup(ns: dict) -> None:
    _need(ns, "setup")
    problem = setup_main_problem(ns)
    if problem:
        raise HookError(f"train policy hook 'setup': {problem}. The hook was written for upstream's code as it was; it has to be looked at again before a release of this train.")
    as_program = ns.get("__name__") == "__main__"
    say = lambda text: ns["say"]("  " + text)       # noqa: E731 - setup's own print (it also feeds the app's event stream)
    options = frozenset(n for n in _code_names(ns["main"]) if n.startswith("--"))     # the option names of setup's parser: main() builds it, so they are its words
    for flag in ("--family", "--model", "--images", "--inspect", *_QWEN4_SWITCHES):
        if flag not in options:
            raise HookError(f"train policy hook 'setup': setup.py's main() no longer has the option {flag}, which the hook reads from the command line")

    def named_now() -> str:
        """The family the command line names, as argparse will read it (the last --family), "" when it names none."""
        return (_argv_values(sys.argv[1:], "--family", options) or [""])[-1].strip()

    def stop(text: str):
        say(text)
        raise SystemExit(2)

    def name_the_model():
        """A setup that names no model: stopped the way upstream stops a setup that cannot go on (its [X] line, "Setup stopped", the error event of
        --output jsonl, exit code 1), so the app, `strata launch` and a script read it as they read any other stop."""
        ns["fail"](f"name the model to set up: --family and --model. The {title()} release of Strata offers only {offer_words()}",
                   f"for example --family {recommend_order()[0]}; `strata launch` lists the sizes for this computer")
        raise SystemExit(1)                                   # (upstream's fail() does not come back; this line is for a fail() that would)

    def family_of_size(model: str) -> str | None:
        """The first allowed family, in the recommendation's order, that has a size of this name."""
        want = str(ns["model_alias"](model)).lower()
        tables = [t for k, t in ns.items() if _FAMILY_TABLE.fullmatch(str(k)) and isinstance(t, dict)]
        for fid in recommend_order():
            entry = next((t[fid] for t in tables if fid in t), None)
            if entry is not None and any(str(n).lower() == want for n in ns["sizes_of_family"](entry)):
                return fid
        return None

    def main(upstream):
        def main() -> int:
            if not as_program and ns.get("__name__") in _pruned:
                raise HookError("setup.main() was called in a copy of setup.py that was loaded for its tables: under a train policy those tables hold only the train's "
                                "families and main() cannot run on them. Run setup.py as a program.")
            # the command line is read as setup's argparse reads it: a shortened --family counts (it is written out, for every later reader), and of an
            # option given twice argparse keeps the last, so EVERY value has to be one the train allows
            sys.argv[1:] = [_spelled_out(v, "--family", options) for v in sys.argv[1:]]
            argv = sys.argv[1:]
            fams, models, pictures = _argv_values(argv, "--family", options), _argv_values(argv, "--model", options), _argv_values(argv, "--images", options)
            other = next((f for f in fams if family_refused(f)), None)
            if other is not None:
                say(not_offered(f"The model family {other}"))
                return 2
            images = next((p for p in pictures if p != "no"), None)
            if images is not None:
                say(not_offered("Image generation with " + images))
                return 2
            if any(_argv_names(argv, flag, options) for flag in _QWEN4_SWITCHES) and not any(allowed_family(f) for f in ns["QWEN4_FAMILIES"]):
                say(not_offered("Updating or moving an installed model of another family"))       # (these switches are for Qwen4-35B-A3B only, and read their own download sources)
                return 2
            if _argv_names(argv, "--inspect", options):
                say(not_offered("The file inspection tool (it judges files for the models of other families)"))
                return 2
            fam, model = (fams[-1].strip() if fams else ""), (models[-1] if models else None)
            if model and not fam:
                # a size name alone: upstream gives it to the first family that has it, which can be one the train does not offer (UD-Q4_K_XL, Ultra)
                picked = family_of_size(model)
                if picked is None:
                    say(not_offered(f"The model {model}"))
                    return 2
                sys.argv += ["--family", picked]
            return upstream()
        return main

    def menu_families(upstream):
        def menu_families(hip: bool) -> list:
            if as_program and not named_now():
                # the place setup chooses a family by itself on a PC (its menu, or the menu's default with --yes): every entry of that menu is a family the
                # train does not offer first, so the person names the model instead
                name_the_model()
            return [f for f in upstream(hip) if allowed_family(f)]
        return menu_families

    def named_family(upstream):
        def guarded(a, *args, **kwargs):
            fam = getattr(a, "family", None)
            if not fam or family_refused(fam):                # (upstream's default here is `a.family or "qwen"`)
                stop(not_offered(f"The model family {fam}" if fam else "A setup that names no model family"))
            return upstream(a, *args, **kwargs)
        return guarded

    def installer(upstream):
        def guarded(a, family, *args, **kwargs):
            if family_refused(family):
                stop(not_offered(f"The model family {family}"))
            return upstream(a, family, *args, **kwargs)
        return guarded

    def mac_setup(upstream):
        def mac_setup(argv) -> int:
            say(not_offered("The Mac setup of the Qwen models"))      # (upstream sends a Mac here only for the families of its main engine)
            return 2
        return mac_setup

    def mac_control_setup(upstream):
        def mac_control_setup(a):
            # The Terminal's setup on a Mac (STRATA_CONTROL_INSTALL=1).  Upstream's main() sends the train's families to their own Mac setups before this
            # one, so what arrives here is a setup that names no family (upstream then picks a Qwen3.8-Flash-Next size by itself, also with --yes) or
            # names one of the main engine's.  --check only looks at the Mac and stops before any choice: it is upstream's.
            if getattr(a, "check", False):
                return upstream(a)
            fam = getattr(a, "family", None)
            if not fam:
                name_the_model()
            stop(not_offered(f"The model family {fam}"))
        return mac_control_setup

    def sycl_setup(upstream):
        def sycl_setup(argv) -> int:
            say(not_offered("The Intel Arc setup from source"))        # (it compiles upstream's main engine, the one the Qwen models run on)
            return 2
        return sycl_setup

    def feed_models_setup(upstream):
        def feed_models_setup(feed: str | None = None, fetch: bool = True) -> None:
            return None                                       # the signed feed's model list adds families: a train's families are its policy's
        return feed_models_setup

    def say_title(upstream):
        def say(msg="", *args, **kwargs):
            # a PC setup that names no family prints "Strata - Qwen3.8-Flash-Next on a normal PC ..." before it comes to the place that stops it
            if isinstance(msg, str) and msg.startswith("Strata - " + _PC_TITLE[0] + _PC_TITLE[1]):
                msg = msg.replace(_PC_TITLE[0], f"the {title()} release", 1)
            return upstream(msg, *args, **kwargs)
        return say

    def model_fit_label(upstream):
        def model_fit_label(model, *args, **kwargs):
            # the place main() judges a size of its main engine's models for this PC.  `--check` lists every one of them there on a PC, whichever
            # --family is named (main() comes to that list before it sends a family to its own setup), and the size menu is made there.  Each of
            # those sizes is a model the train leaves out: the program stops here, before the first line of the list
            size = ns["MODELS"].get(model) if isinstance(model, str) and isinstance(ns["MODELS"], Mapping) else None
            if as_program and not any(allowed_family(f) for f in (size.get("families", ("qwen", "swift")) if isinstance(size, Mapping) else ())):
                stop(not_offered("The list of sizes that setup would show here (they are sizes of other models)")
                     + " Run `strata launch --plan` to see which sizes of this release's models fit this computer; nothing is changed by it.")
            return upstream(model, *args, **kwargs)
        return model_fit_label

    # main()'s RAM lines on a PC (_PC_RAM).  Their figure is the smallest size of the main engine's models, and they read as if it were the figure of the
    # model that is set up.  A train that offers none of those sizes says whose figure it is and where the answer for its own models is.  Only words
    # change: what main() does with the answer (it goes on, it asks, it stops with exit code 1) is upstream's.
    main_sizes = ns["MODELS"].values() if isinstance(ns["MODELS"], Mapping) else ()
    main_engine_offered = any(allowed_family(f) for d in main_sizes if isinstance(d, Mapping) for f in d.get("families", ("qwen", "swift")))
    ram_figure = r"RAM: (\S+)" + re.escape(_PC_RAM_NEEDS) + r"(\S+)"
    ram_warning, ram_stop = re.compile(ram_figure + re.escape(_PC_RAM_WHY)), re.compile(ram_figure + " GB")
    ram_less = re.compile(r"RAM: (\S+)" + re.escape(_PC_RAM_LESS[0]) + r"(\S+)" + re.escape(_PC_RAM_LESS[1]) + "(.*)", re.S)

    plan_judges = "`strata launch --plan` judges this computer for this release's models"

    def not_ours(the: str) -> str:
        return f"{the} {title()} release does not offer the main engine's sizes, so this figure is not about its models: {plan_judges} and changes nothing"

    def ram_words(text: Any) -> Any:
        """One of main()'s RAM lines in the train's words; any other text as it is."""
        if not isinstance(text, str) or main_engine_offered:
            return text
        if text == _PC_RAM_HINT:
            return not_ours("the") + "; --model NAME --yes goes on with this setup anyway"
        found = ram_warning.fullmatch(text)
        if found:
            return f"RAM: {found[1]} GB - the smallest size of Strata's main engine needs about {found[2]} GB, and setup judges this PC by that figure. {not_ours('The')}."
        found = ram_stop.fullmatch(text)
        if found:
            return f"RAM: {found[1]} GB - the smallest size of Strata's main engine needs about {found[2]} GB, and setup stops here by that figure"
        found = ram_less.fullmatch(text)
        if found:
            return (f"RAM: {found[1]} GB (less than the {found[2]} GB the smallest size of Strata's main engine needs){found[3]}. The {title()} release does not "
                    f"offer the main engine's sizes: {plan_judges}.")
        return text

    def confirm_risk(upstream):
        def confirm_risk(msg, explicit, yes, stop, hint=None, *args, **kwargs):
            # the RAM warning, and the stop with its hint: the words are changed here, where they are handed on, so the screen and the event stream
            # (--output jsonl) get the same ones from this one call
            msg, stop, hint = (ram_words(text) for text in (msg, stop, hint))
            # whatever is left of upstream's words (a train that offers the main engine's sizes keeps them; so does a line upstream has worded another
            # way since): the one model's name is taken out, so no model the train leaves out is named here
            msg, stop, hint = (text.replace(_PC_RAM_NAME, "") if isinstance(text, str) else text for text in (msg, stop, hint))
            return upstream(msg, explicit, yes, stop, hint, *args, **kwargs)
        return confirm_risk

    def ram_line(upstream):
        def said(msg, *args, **kwargs):
            # ok() and warn(): the RAM line of `--check` and of a setup that goes on is said through one of them.  Every other line is upstream's
            return upstream(ram_words(msg), *args, **kwargs)
        return said

    def setup_images(upstream):
        def setup_images(a, gpu: dict, hip: bool, models_dir: Path):
            if getattr(a, "images", None) and a.images != "no":
                say(not_offered("Image generation with " + str(a.images)) + " It was left out.")
            return None
        return setup_images

    def inkling_fetch_dflash2(upstream):
        def inkling_fetch_dflash2(a, folder: Path, own: bool):
            if inkling_drafter_allowed(ns["inkling_family"]):
                return upstream(a, folder, own)
            # a policy that does not list the drafter's repositories (Wolf's lists them): a file that is already there is used, nothing is fetched (own=True
            # is upstream's "never write here" path), and the model starts without a drafter, as it does wherever the file is missing
            return upstream(a, folder, True)
        return inkling_fetch_dflash2

    _wrap(ns, "main", main)
    _wrap(ns, "say", say_title)
    _wrap(ns, "menu_families", menu_families)
    _wrap(ns, "feed_models_setup", feed_models_setup)
    _wrap(ns, "setup_images", setup_images)
    _wrap(ns, "model_fit_label", model_fit_label)
    _wrap(ns, "confirm_risk", confirm_risk)
    _wrap(ns, "ok", ram_line)
    _wrap(ns, "warn", ram_line)
    _wrap(ns, "inkling_fetch_dflash2", inkling_fetch_dflash2)
    _wrap(ns, "mac_setup", mac_setup)
    _wrap(ns, "mac_control_setup", mac_control_setup)
    _wrap(ns, "sycl_setup", sycl_setup)
    for func in ("intel_control_setup", "prepare_pack_only"):
        _wrap(ns, func, named_family)
    import inspect
    installers = [k for k, v in ns.items() if str(k).startswith("install_") and inspect.isfunction(v) and list(inspect.signature(v).parameters)[:2] == ["a", "family"]]
    if not installers:
        raise HookError("train policy hook 'setup': setup.py no longer has its install_<family>(a, family, ...) functions")
    for func in installers:
        _wrap(ns, func, installer)
    unguarded = [n for n in _SETUP_REVIEWED if n.startswith("install_") and n in ns and not getattr(ns[n], _MARK, None)]
    if unguarded:
        raise HookError(f"train policy hook 'setup': setup.py's {', '.join(unguarded)} no longer takes (a, family, ...), so the hook cannot refuse a family there")
    if not as_program:
        # a copy loaded for its tables (the catalog, the scan, the updater): the tables hold only the train's families.  Run as a program the tables stay whole,
        # because main()'s own first lines index them by name (HY4_FAMILIES["hy4-flash"]); there the wrapped functions above refuse instead.
        _prune_tables(ns)


# ---- serve/server.py
def _hook_server(ns: dict) -> None:
    _need(ns, "server")
    # the option names of the server's parser: _main(), which main() calls, builds it, so they are words of its code
    options = frozenset(n for n in _code_names(ns["_main"]) if n.startswith("--"))
    for flag in ("--config", "--engine"):
        if flag not in options:
            raise HookError(f"train policy hook 'server': serve/server.py's _main() no longer has the option {flag}, which the hook reads from the command line. "
                            "The hook was written for upstream's code as it was; it has to be looked at again before a release of this train.")

    shape_rule = ns["_autocorrect_shape_config"]
    shape_rule = getattr(shape_rule, "__wrapped__", shape_rule) if getattr(shape_rule, _MARK, None) else shape_rule      # upstream's own, also when the hook runs twice

    def judged(cfg: Any) -> str | None:
        """Why this Strata does not start the config: upstream's reason or the train's, for the config as it is and as the server's own shape
        rule would rewrite it (a config with no "exe" and no "arch" gets both from the model file's name, AFTER upstream's check)."""
        from strata_control import retired
        if not isinstance(cfg, dict):
            return None
        why = retired.config_reason(cfg) or config_refusal(cfg)
        if not why:
            import copy
            later = copy.deepcopy(cfg)
            try:
                shape_rule(later)
            except Exception:                             # noqa: BLE001 - a config the rule cannot read is the server's to report
                return None
            why = retired.config_reason(later) or config_refusal(later)
        return why

    def main(upstream):
        def main(argv=None, *args, **kwargs):
            # --engine mock is the scripted engine (client tests; tools/packaging/smoke_terminal.py, the release's smoke test): the program a run config
            # names is never started and no weights are read, so that one config is not judged as a model while this server runs.  Only when every
            # --engine on the command line says mock (argparse takes no short form of it: --engine-url begins the same way); a server started without
            # --engine is judged like any other.  --config is read as the server's argparse reads it: a shortened --conf counts.  The config is read
            # here as the server reads it (JSON, a BOM allowed); a file that cannot be read is the server's to report.
            line = [str(v) for v in (sys.argv[1:] if argv is None else argv)]
            engines, served, configs = _argv_values(line, "--engine"), [], []
            for path in _argv_values(line, "--config", options):
                try:
                    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    continue
                if isinstance(cfg, dict):
                    configs.append(cfg)
            mock = bool(engines) and all(e == "mock" for e in engines)
            # judged HERE, before upstream's main() does anything.  Upstream moves a Qwen4 model to another engine and repairs an AMD config before it
            # comes to its own check, and fills in a missing engine after it.  On the scripted engine only what the server sets up for every engine is
            # judged (an image generation section).
            why = next((w for w in map(scripted_refusal if mock else judged, configs) if w), None)
            if why:
                print(server_line(why), flush=True)
                return 2
            if mock:
                served = [_arch_exe(cfg) for cfg in configs]
            _scripted.extend(served)
            if mock:
                _mock_servers.append(True)
            try:
                return upstream(argv, *args, **kwargs)
            finally:
                for pair in served:
                    _scripted.remove(pair)
                if mock:
                    _mock_servers.pop()
        return main

    def autocorrect(upstream):
        def _autocorrect_shape_config(cfg, *args, **kwargs):
            # the same judgement at the place itself, for a config the lines above could not read the way the server does
            out = upstream(cfg, *args, **kwargs)
            why = scripted_refusal(cfg) if _mock_servers else config_refusal(cfg)
            if why:
                print(server_line(why), flush=True)
                raise SystemExit(2)
            return out
        return _autocorrect_shape_config
    _wrap(ns, "main", main)
    _wrap(ns, "_autocorrect_shape_config", autocorrect)


# ---- tools/strata_mcp.py
def _fit_of(size: dict) -> dict | None:
    """The family's own fit for one size row of the model table (the "inkling" / "nemochonk" entry: it says "recommended")."""
    return next((v for v in size.values() if isinstance(v, dict) and "recommended" in v), None)


def pick(table: list, order: tuple | None = None) -> tuple | None:
    """(family row, size row, fit) of the build to recommend from a model table (Strata.model_table): the allowed families in the policy's order,
    and in each the size the family's own fit rules recommend for this computer (inkling_fit.recommend, nemochonk_fit.recommend, as the table
    carries them).  A build that fits whole comes before one that would read from the SSD; a build this computer has no engine for, or that
    does not fit at all, is never picked.  None: nothing fits."""
    order = recommend_order() if order is None else order
    slower = None
    for fid in order:
        fam = next((f for f in table if f.get("family") == fid), None)
        for size in (fam or {}).get("sizes", []):
            fit = _fit_of(size)
            if not fit or not fit.get("recommended") or size.get("offered") is False or fit.get("feasible") is False or not size.get("on_this_pc"):
                continue
            if size["on_this_pc"] == "fits":
                return fam, size, fit
            slower = slower or (fam, size, fit)
    return slower


def _hook_mcp(ns: dict) -> None:
    _need(ns, "mcp")
    strata, tools, tool_error = ns["Strata"], ns["Tools"], ns["ToolError"]
    _prune_tables(ns)                                         # FALLBACK_FAMILIES: the table used when setup.py cannot be loaded
    said = (f"This is the {title()} release of Strata. It runs these AI models locally on this computer's GPU and RAM, and no others: {offer_words()}. ")
    tail = ns["INSTRUCTIONS"].split("Call strata_status", 1)
    if len(tail) != 2:
        raise HookError("train policy hook 'mcp': tools/strata_mcp.py's INSTRUCTIONS no longer has the sentence that starts `Call strata_status`")
    # what an assistant is told first: the train's models, then upstream's own steps (without upstream's download size, which is another model's)
    ns["INSTRUCTIONS"] = said + re.sub(r"the \d[\d.,-]* GB download", "the download", "It has an OpenAI- and Anthropic-compatible server on http://127.0.0.1:8080. Call strata_status" + tail[1])

    import threading
    loading = threading.RLock()

    def setup_module(upstream):
        def setup_module(self):
            # one caller at a time: upstream marks setup.py as tried BEFORE it is loaded, so a second request that arrives during the load is answered from the
            # built-in table, which under a policy is empty (found with four tool calls sent at once to the MCP server)
            with loading:
                mod = upstream(self)
            if mod is not None:
                _prune_tables(vars(mod))                      # (setup.py's own hook did this already; here for a setup.py that reached this point another way)
            return mod
        return setup_module

    def tables(upstream):
        def tables(self):
            # the size table as well as the family table: upstream's sizes_of() gives a size without "families" to qwen and swift, and the list of an unknown
            # --model, the install tool's choices and "did you mean" are made from this table
            models, fams, contexts, source = upstream(self)
            sizes = {m: d for m, d in models.items() if any(allowed_family(f) for f in (d.get("families", ("qwen", "swift")) if isinstance(d, Mapping) else ()))}
            return sizes, {f: d for f, d in fams.items() if allowed_family(f)}, contexts, source
        return tables

    def own_families(upstream):
        def own_families(self) -> dict:
            return {f: d for f, d in upstream(self).items() if allowed_family(f)}
        return own_families

    def never(upstream):
        def visible(self, *args, **kwargs) -> bool:
            return False                                      # a family the train does not offer is not listed for files on the disk, a source set by hand or a SHOW switch either
        return visible

    def nothing(why: str) -> dict:
        return {"family": None, "model": None, "why": why}

    def recommend_for(self, hw: dict, upstream_words: Callable) -> dict:
        hw = hw or {}
        mac = bool(hw.get("mac"))
        usable = [g for g in hw.get("gpus", []) if g.get("usable")] if mac else self.engine_gpus(hw)
        ram = float(hw.get("ram_gb") or 0)
        if not usable:
            try:                                              # upstream's own sentence about the card it did not find (it answers before it reads a table)
                said = upstream_words()
            except Exception:                                 # noqa: BLE001
                said = None
            if isinstance(said, dict) and not said.get("family") and said.get("why"):
                return nothing(str(said["why"]))
            return nothing("no graphics card that Strata's engines run was found on this computer")
        found = pick(self.model_table(hw))
        if found is None:
            return nothing(f"{ram:.0f} GB of memory: none of the models of the {title()} release ({offer_words()}) fits this computer by its own fit rules")
        fam, size, fit = found
        best = max(usable, key=lambda g: (round(float(g.get("vram_gb") or 0)), -int(g.get("index") or 0)))
        backend = "metal" if mac else "hip" if best.get("vendor") == "amd" else "sycl" if best.get("vendor") == "intel" else "cuda"
        ctx = fit.get("context") if isinstance(fit.get("context"), int) else None
        memory = f"{ram:.0f} GB of unified memory" if mac else f"{ram:.0f} GB of RAM + {float(best.get('vram_gb') or 0):.0f} GB of VRAM"
        why = (f"{memory}: {fam['title']} {size['model']} is the build its own fit rules pick for this computer"
               + ("" if size["on_this_pc"] == "fits" else " (part of it would be read from the SSD while answering)")
               + f"; the {title()} release offers only {offer_words()}")
        cmd = (("START-HERE.bat --setup" if ns.get("WIN") else "./setup.sh --setup") + f" --yes --family {fam['family']} --model {size['model']}"
               + (f" --context {ctx}" if ctx else "") + (f" --backend {backend}" if backend in ("hip", "sycl") else ""))
        return {"family": fam["family"], "model": size["model"], "title": f"{fam['title']} {size['model']}", "context": ctx, "backend": backend,
                "gpu": {k: best.get(k) for k in ("index", "name", "vram_gb")}, "download_gb": size.get("download_gb"), "why": why, "notes": [], "setup_command": cmd}

    def recommend(upstream):
        def recommend(self, hw: dict) -> dict:
            return recommend_for(self, hw, lambda: upstream(self, hw))
        return recommend

    def mac_recommend(upstream):
        def _mac_recommend(self, hw: dict, models: dict, families: dict) -> dict:
            return recommend_for(self, hw, lambda: upstream(self, hw, models, families))
        return _mac_recommend

    def left_out(path: Any) -> str | None:
        return config_file_refusal(path)

    def installed(upstream):
        def installed(self) -> dict:
            # a model of another family that is still on the disk (another Terminal set it up): listed apart, with the reason, so that an assistant does not
            # take it for a model to start.  configs() itself stays whole: the removal plan, the disk figures and the port lookups read every config there.
            out = upstream(self)
            if not isinstance(out, dict) or not isinstance(out.get("models"), list):
                return out
            keep, other = [], []
            for row in out["models"]:
                name = row.get("config") if isinstance(row, dict) else None
                (other if name and left_out(Path(self.root) / str(name)) else keep).append(row)
            if not other:
                return out
            return {**out, "models": keep,
                    "not_run_by_this_release": [{"model": r.get("model"), "config": r.get("config"), "note": sentences()["ROW"]} for r in other]}
        return installed

    def strata_start(upstream):
        def strata_start(self, model=None, *args, **kwargs):
            from strata_control import retired
            try:
                path = self.s.find_config(model)
            except tool_error:
                return upstream(self, model, *args, **kwargs)        # nothing installed, or no such model: upstream's own words
            if left_out(path):
                ours = None if model else next((c for c in self.s.configs() if not left_out(c)), None)
                if ours is None:
                    cfg = self.s.read_config(path)
                    raise tool_error(retired.refusal(cfg, retired.title(cfg, path)))
                model = ns["config_tag"](ours)                       # nothing was named: the newest model that this release runs, not the newest file
            return upstream(self, model, *args, **kwargs)
        return strata_start

    def reworded(text: str) -> str:
        return f"Not used by the models of the {title()} release of Strata." if names_left_out(text) else text

    def tool_defs(upstream):
        def tool_defs(models: dict, families: dict, contexts: list) -> list:
            # the tools' own words: upstream's name its other families and their sizes.  The ones an assistant reads to choose a model are written again from
            # the policy; an option that is for one of the other families says so in one sentence and stays, so no call that worked before is refused.
            defs = upstream(models, families, contexts)
            offer = ", ".join(f"{fid} = {f['title']}" + (f" ({f['maker']})" if f["maker"] else "") for fid, f in load()["families"].items())
            for d in defs:
                props = d.get("inputSchema", {}).get("properties", {})
                if d.get("name") == "strata_models":
                    d["description"] = (f"The models and sizes this Strata offers (families: {offer}), with download size, RAM needed, whether each fits this PC, "
                                        "which are installed, the context lengths, and the recommendation. Read-only.")
                if d.get("name") == "strata_install":
                    d["description"] = re.sub(r"a \d[\d.,-]* GB model download", "the model download", str(d.get("description") or ""))
                    if "family" in props:
                        props["family"] = {**props["family"], "description": f"the model family: {offer}"}
                for key, prop in props.items():
                    if not isinstance(prop, dict) or not isinstance(prop.get("description"), str):
                        continue
                    if key == "model" and "pattern" in prop:      # an installed model's id: upstream's examples are ids of its other families
                        props[key] = {**prop, "description": "an installed model's id as strata_status lists it; default: the most recently used one"}
                    else:
                        props[key] = {**prop, "description": reworded(prop["description"])}
            return defs
        return tool_defs

    def install_plan(upstream):
        def install_plan(self, family, model, *args, **kwargs):
            if family_refused(family):
                raise tool_error(not_offered(f"The model family {family}"))
            if family is None and model is not None:
                # upstream's choice for a size name alone is `"qwen" if ... else fams[0]`: the first allowed family that has the size, or a plain refusal
                models, fams, _contexts, _source = self.s.tables()
                family = next((f for f in recommend_order() if f in fams and model in self.s.sizes_of(models, f)), None)
                if family is None:
                    raise tool_error(not_offered(f"The model {model}"))
            return upstream(self, family, model, *args, **kwargs)
        return install_plan

    _wrap_method(strata, "setup_module", setup_module)
    _wrap_method(strata, "tables", tables)
    _wrap_method(strata, "own_families", own_families)
    _wrap_method(strata, "recommend", recommend)
    _wrap_method(strata, "_mac_recommend", mac_recommend)
    _wrap_method(strata, "installed", installed)
    _wrap_method(tools, "install_plan", install_plan)
    _wrap_method(tools, "strata_start", strata_start)
    _wrap(ns, "tool_defs", tool_defs)
    allowed_words = [fid.replace("-", "").replace("_", "").replace(".", "") for fid in families()]
    for method, raw in list(strata.__dict__.items()):
        if not method.endswith("_visible") or not callable(getattr(raw, "__func__", raw)):
            continue
        word = method[:-len("_visible")].replace("_", "")
        if not any(w.startswith(word) for w in allowed_words):     # inkling_visible -> inkling-2-mini, nemochonk_visible -> nemochonk; hy4_gguf_visible, qwen4_visible ... -> never
            _wrap_method(strata, method, never)


# ---- tools/quantscope.py, tools/strata_inspect.py
def _hook_quantscope(ns: dict) -> None:
    """quantscope lists a repository and reads the headers of its files with urllib itself, so the guard in netpolicy's opener never sees those
    requests.  Every address it opens is checked here first, by the same rule."""
    _need(ns, "quantscope")

    def http(upstream):
        def http(url: str, *args, **kwargs):
            check_url(url)
            return upstream(url, *args, **kwargs)
        return http

    def resolve(upstream):
        def resolve(spec: str, *args, **kwargs):
            if isinstance(spec, str) and spec.lower().startswith(("http://", "https://")):
                check_url(spec)                               # (this one address it opens itself, without http())
            return upstream(spec, *args, **kwargs)
        return resolve

    def main(upstream):
        def main(*args, **kwargs):
            try:
                return upstream(*args, **kwargs)
            except _refusal_type() as exc:                    # the sentence alone, not a traceback (check_url has said it on stderr already)
                raise SystemExit(2 if getattr(exc, "url", None) in _said else f"strata: {exc}") from None
        return main
    _wrap(ns, "http", http)
    _wrap(ns, "resolve", resolve)
    _wrap(ns, "main", main)


def _hook_inspect(ns: dict) -> None:
    """tools/strata_inspect.py (and `setup.py --inspect`, which runs it) says whether a file is one of upstream's Qwen builds and recommends the
    family to install it with.  None of that is a model of a train, so under a policy the tool only says so."""
    _need(ns, "inspect")

    def main(upstream):
        def main(*args, **kwargs):
            print(not_offered("The file inspection tool (it judges files for the models of other families)"), file=sys.stderr)
            raise SystemExit(2)
        return main
    _wrap(ns, "main", main)


_HOOKS = {"retired": _hook_retired, "models": _hook_models, "model_scan": _hook_model_scan, "netpolicy": _hook_netpolicy, "hy4_gguf": _hook_hy4_gguf,
          "handover": _hook_handover, "drafting": _hook_drafting, "tier_update": _hook_tier_update, "route_move": _hook_route_move, "custom": _hook_custom,
          "setup": _hook_setup, "server": _hook_server, "mcp": _hook_mcp, "quantscope": _hook_quantscope, "inspect": _hook_inspect}


# ------------------------------------------------------------------------------------------------- the bake step's helpers
def site_path(site: Mapping, root: Any = None) -> Path:
    """The file of one HOOK_SITES entry under `root`, the folder that holds strata_control (default: this Terminal's own).  The entry names the
    file from the repository's top, where that folder is terminal/."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    rel = str(site["file"])
    return root / (rel.split("/", 1)[1] if rel.startswith("terminal/") else rel)


def with_hook_line(text: str, hook_name: str) -> str:
    """A hooked file's text with its hook line in place (HOOK_SITES says where); a text that already has it there comes back unchanged.  For the
    bake step and the tests, so that the line is written the way site_problem() below checks it.  The line ends as the file's lines end (a
    Windows checkout has CRLF).  HookError when a "before_main" file has no `if __name__ == "__main__":` line."""
    site = next((s for s in HOOK_SITES if s["hook"] == hook_name), None)
    line = hook_line(hook_name)
    if _line_problem_in(text, site) is None:
        return text
    end = "\r\n" if "\r\n" in text else "\n"
    if site["where"] == "eof":
        return text + ("" if text.endswith("\n") or not text else end) + line + end
    lines = text.splitlines(keepends=True)
    mains = [i for i, l in enumerate(lines) if l.rstrip("\r\n") == MAIN_LINE]
    if not mains:
        raise HookError(f"{site['file']} has no line `{MAIN_LINE}` to put the train policy hook before")
    return "".join(lines[:mains[-1]] + [line + end] + lines[mains[-1]:])


def _line_problem_in(text: str, site: Mapping) -> str | None:
    """What is wrong with the hook line of one HOOK_SITES entry in this text of its file; None when the line is there, once, where it belongs."""
    line = hook_line(site["hook"])
    lines = text.splitlines()
    if lines.count(line) > 1:
        return "the hook line is there more than once"
    if site["where"] == "eof":
        last = next((l for l in reversed(lines) if l.strip()), "")
        return None if last == line else "the file does not end with the hook line"
    mains = [i for i, l in enumerate(lines) if l == MAIN_LINE]
    if not mains:
        return f"the file has no line `{MAIN_LINE}`"
    return None if mains[-1] > 0 and lines[mains[-1] - 1] == line else f"the hook line is not immediately before the last `{MAIN_LINE}`"


def _top_names(tree: Any) -> set:
    """The names a module's own lines give a value to (def, class, =, import; also inside an `if` or `try` at the top), and `Class.method` for
    the functions of its classes.  Read from the text: nothing is run."""
    import ast
    out: set = set()
    todo = list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(node.name)
        elif isinstance(node, ast.ClassDef):
            out.add(node.name)
            out.update(f"{node.name}.{n.name}" for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            out.update(n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            out.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            todo.extend(node.body + getattr(node, "orelse", []) + getattr(node, "finalbody", []) + [n for h in getattr(node, "handlers", []) for n in h.body])
    return out


def needs_problem_in(text: str, site: Mapping) -> str | None:
    """What this text of a hooked file no longer has of the things its hook changes (HOOK_NEEDS); None when all are there.  It tells of a function
    upstream renamed or removed without loading the file (serve/server.py needs the server's own packages)."""
    import ast
    try:
        have = _top_names(ast.parse(text))
    except (SyntaxError, ValueError) as exc:
        return f"it is not Python that can be read ({exc})"
    gone = [n for n in HOOK_NEEDS.get(site["hook"], ()) if n not in have]
    return f"it no longer has {', '.join(gone)}, which the hook {site['hook']!r} changes" if gone else None


def site_problem_in(text: str, site: Mapping) -> str | None:
    """What is wrong with one HOOK_SITES entry in this text of its file: the hook line (there once, where it belongs), then what the hook
    changes (still in the file).  None when the hook can work."""
    return _line_problem_in(text, site) or needs_problem_in(text, site)


def site_problem(site: Mapping, root: Any = None) -> str | None:
    """site_problem_in for the file on the disk (a file that cannot be read is a problem)."""
    try:
        text = site_path(site, root).read_text(encoding="utf-8-sig")
    except (OSError, ValueError) as exc:
        return f"it cannot be read ({getattr(exc, 'strerror', None) or exc})"
    return site_problem_in(text, site)


#: The files of a Control package that open a connection themselves instead of through strata_control/netpolicy.py, whose opener carries the
#: train's guard: each was read, and this is why it is no way around the guard.  direct_fetches() finds them; the self-test and the tests fail
#: for a file that is not in this list, so a new one upstream adds is read before a release.  A file that only makes a socket (socket.socket)
#: is in the list too, with what the socket is for.  The scan reads names (fetch_calls_in says which, and what it cannot see: a client that
#: is not the standard library's, a program started to fetch, a name put together at run time), so this list is a reading aid, not a proof.
DIRECT_FETCH_REVIEWED = {
    "strata_control/netpolicy.py": "the guarded opener itself",
    "strata_control/loopback.py": "the opener for this computer's own servers; another address is passed to urllib unchanged, and its callers (tuning, the launch check) give it 127.0.0.1",
    "strata_control/calibration.py": "a socket to the local engine being measured",
    "strata_control/readiness.py": "the health check of a server on this computer",
    "strata_control/runtime.py": "a socket to see whether the local server's port answers, and one to the owner's own Unix socket to see whether an owner still listens",
    "strata_control/owner_transport.py": "the private channel between this computer's Strata owner process and its clients: a Unix socket in the owner's own folder (on Windows "
                                         "a listener on 127.0.0.1, at the address the owner wrote to its state file)",
    "strata_control/tune_session.py": "a socket bound to 127.0.0.1 to find a free port for the engine it measures; nothing is connected (its requests go through loopback)",
    "strata_control/updater.py": "a socket bound to 127.0.0.1 to find a free port; nothing is connected (its downloads go through netpolicy)",
    "strata_cli/bench.py": "a speed test of the server the person names (their own Strata); it names socket.socket only to close its own streams when the test is cancelled",
    "strata_cli/bench_standard.py": "the same speed test, its standard form",
    "strata_cli/client.py": "the chat client: the server the person names",
    "strata_cli/launch/runner.py": "the health and metrics pages of the server it just started on 127.0.0.1",
    "strata_cli/launch/access.py": "a UDP socket that sends nothing, to read which of this computer's addresses the default route uses",
    "strata_cli/launch/settings.py": "a socket to see whether a local port is in use, and one bound to it to see whether a server could take it",
    "serve/server.py": "a picture address a client sends in a chat request, fetched at request time; and a UDP socket that sends nothing, to read this computer's own address",
    "serve/mcp.py": "the MCP servers the person configured, at request time",
    "serve/remote.py": "the resident Strata engine the operator configured (--engine-url)",
    "tools/strata_mcp.py": "its opener for this computer's own server (no proxy), and sockets to see whether a local port answers or is free",
    "tools/quantscope.py": "the hook 'quantscope' checks every address by the train's rule before this file opens it",
    "tools/strata_bench.py": "the chat API of the Strata server it measures (the one it started, or --url)",
    "tools/serve_load.py": "the chat API of the Strata server it loads",
    "tools/ab_engine.py": "the chat API of a server on 127.0.0.1",
    "tools/agent_turns_bench.py": "the chat API of a server on 127.0.0.1",
}
_FETCH_CALLS = ("urlopen", "build_opener", "urlretrieve", "OpenerDirector", "HTTPConnection", "HTTPSConnection", "create_connection", "open_connection")
_SOCKET = "socket"              # socket.socket: counted as the class of its module (`socket.socket(...)`) and where it is imported by name; the module's own name is not a use
_GUARDED_MODULES = ("netpolicy", "loopback", "_netpolicy", "_loopback")


def fetch_calls_in(text: str) -> list:
    """The names in this Python text that open a connection themselves (urlopen, build_opener, an opener made by hand, an http.client
    connection, a socket, asyncio's open_connection), wherever the text uses one: a call, or the name alone
    (`cls = http.client.HTTPSConnection`).  A listed name that is imported under another name counts where it is imported
    (`from urllib.request import urlopen as go`: its uses no longer carry the name).  `socket.socket` counts as the class of its module and
    where it is imported by name, also in a file that only binds a local port with it.  A use through netpolicy or loopback
    (`netpolicy.urlopen(...)`, `from strata_control.netpolicy import urlopen as fetch`) is not one: those are the two openers.

    What this does NOT see: a client that is not the standard library's (requests, httpx, huggingface_hub), a program that is started to
    fetch (curl, git, pip), a name that is put together while the program runs (getattr, importlib), and the standard library's other
    clients (ftplib, smtplib, xmlrpc.client)."""
    import ast
    out = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom):
            if (node.module or "").rsplit(".", 1)[-1] not in _GUARDED_MODULES:
                out += [a.name for a in node.names if (a.name in _FETCH_CALLS and a.asname not in (None, a.name)) or (a.name == _SOCKET and node.module == "socket")]
            continue
        name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else None
        if name not in _FETCH_CALLS and not (name == _SOCKET and isinstance(node, ast.Attribute)):
            continue
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in _GUARDED_MODULES:
            continue
        out.append(name)
    return out


def direct_fetches(root: Any = None, tools: Any = None) -> dict:
    """{file: [calls]} for the Python files of a Control package that open a connection themselves: strata.py, setup.py, strata_control/,
    strata_cli/ and serve/ (a package ships them whole), and of tools/ the files named in `tools` (default: the ones that carry a hook).
    Test files are left out.  `root` is the folder that holds strata_control."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    files = [root / "strata.py", root / "setup.py"]
    for folder in ("strata_control", "strata_cli", "serve"):
        files += sorted(p for p in (root / folder).rglob("*.py") if not p.name.startswith("test_") and "tests" not in p.parts[len(root.parts):])
    if tools is None:
        tools = [Path(s["file"]).stem for s in HOOK_SITES if "/tools/" in s["file"]]
    files += [root / "tools" / f"{name}.py" for name in tools]
    out: dict = {}
    for path in files:
        try:
            calls = fetch_calls_in(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, SyntaxError):
            continue
        if calls:
            out[path.relative_to(root).as_posix()] = calls
    return out


# ------------------------------------------------------------------------------------------------------- show and self-test
def show(out: Callable = print) -> int:
    """--show: the active policy in plain words."""
    policy = load()
    if policy is None:
        out("This Terminal has no train policy: it offers every model family of this Strata.")
        return 0
    out(f"Release train: {policy['title']} ({policy['train']})")
    out("It offers, sets up, downloads and starts only:")
    for fid in policy["families"]:
        f = policy["families"][fid]
        out(f"  {f['title']}" + (f", by {f['maker']}" if f["maker"] else "") + f"  (--family {fid})")
        if f["repos_as_written"]:
            out("      downloads from: " + ", ".join(f["repos_as_written"]))
    out("Recommended in this order: " + ", ".join(recommend_order()))
    out("A model of any other family that is already on this computer: "
        + ("is not started (its files are left as they are)" if policy["start_excluded"] == "refuse" else "can still be started; it is not offered or downloaded"))
    net = policy["network"]
    out({"enforce": "Downloads: a model repository, release file or host that is not the train's is refused.",
         "log": "Downloads: a model repository, release file or host that is not the train's is noted on the screen, not refused (mode log).",
         "off": "Downloads: not checked against the policy (mode off)."}[net["mode"]])
    if net["denied_hosts"]:
        out("  never used: " + ", ".join(net["denied_hosts"]))
    if policy["excluded"]:
        out("Refused by name: " + ", ".join(policy["excluded"]))
    out(f"Policy file: {POLICY_FILE}")
    return 0


#: the computers the self-test asks a recommendation for: a 16 GB, a 24 GB and a 32 GB NVIDIA card, an Apple Silicon Mac, a PC with no card
SELFTEST_COMPUTERS = (
    ("a 16 GB NVIDIA card, 32 GB of RAM", {"ram_gb": 32.0, "engine_vendor": "nvidia", "gpus": [{"index": 0, "name": "NVIDIA 16 GB", "vendor": "nvidia", "vram_gb": 16.0, "usable": True, "arch": "120"}]}),
    ("a 24 GB NVIDIA card, 64 GB of RAM", {"ram_gb": 64.0, "engine_vendor": "nvidia", "gpus": [{"index": 0, "name": "NVIDIA 24 GB", "vendor": "nvidia", "vram_gb": 24.0, "usable": True, "arch": "89"}]}),
    ("a 32 GB NVIDIA card, 128 GB of RAM", {"ram_gb": 128.0, "engine_vendor": "nvidia", "gpus": [{"index": 0, "name": "NVIDIA 32 GB", "vendor": "nvidia", "vram_gb": 32.0, "usable": True, "arch": "120"}]}),
    ("an Apple Silicon Mac, 32 GB", {"mac": True, "ram_gb": 32.0, "engine_vendor": "apple",
                                     "gpus": [{"index": 0, "name": "Apple M2 Max", "vendor": "apple", "vram_gb": 32.0, "unified_gb": 32.0, "usable": True, "arch": "apple-gpu"}]}),
    ("a PC with no graphics card", {"ram_gb": 16.0, "gpus": []}),
)


def _marked(owner: Any, *names: str) -> str | None:
    get = (lambda n: owner.get(n)) if isinstance(owner, Mapping) else (lambda n: getattr(owner, n, None))
    missing = [n for n in names if not getattr(get(n), _MARK, None)]
    return ("not wrapped: " + ", ".join(missing)) if missing else None


def _hub_address() -> str:
    """The model hub's address as upstream's own code names it (strata_control/pictures.py, HF_DEFAULT).  This module names no model host itself:
    upstream keeps those names out of the modules a running Terminal loads (terminal/tools/test_setup_model_pins.py), and the hosts this module
    refuses come from the policy file.  The self-test builds its sample addresses from this one."""
    from strata_control import pictures
    hub = str(pictures.HF_DEFAULT).rstrip("/")
    if not hub.startswith("https://") or hub.count("/") != 2:
        raise ValueError(f"strata_control/pictures.py no longer names the model hub's address as https://host ({hub!r})")
    return hub


def _quietly(fn: Callable, *args, **kwargs) -> tuple:
    """(what fn returned, or ("exit", code) when it ended the program; everything it printed).  The self-test's own lines stay the only output."""
    import contextlib
    import io
    said = io.StringIO()
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        try:
            got = fn(*args, **kwargs)
        except SystemExit as stop:
            got = ("exit", stop.code)
    return got, said.getvalue()


def _selftest_checks(allow_log: bool) -> list:
    """The self-test's checks as (label, function): each function returns None, or the words of what is wrong.  They run in this order in one
    process; none opens a connection or starts a process.  A check tries what the hook DOES wherever that needs no network and no engine;
    that a function carries the hook's mark is only the first thing it looks at."""
    import argparse
    import tempfile
    policy = load()
    root = Path(__file__).resolve().parents[1]
    allowed = tuple(policy["families"])
    refuse_start = policy["start_excluded"] == "refuse"
    enforce = policy["network"]["mode"] == "enforce"
    other = (policy["excluded"] or ("train-selftest-family",))[0]         # a family the train leaves out, by a name the policy lists when it lists one
    another_repo = "train-policy-selftest/another-model"
    state: dict = {}
    checks: list = []

    def check(label: str):
        def add(fn):
            checks.append((label, fn))
            return fn
        return add

    def load_tool(name: str):
        """One of tools/'s programs loaded as a module, the way setup.py and the Terminal load them (its hook line runs)."""
        import importlib.util
        key = f"{name}_for_train_selftest"
        if key not in sys.modules:
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            spec = importlib.util.spec_from_file_location(key, root / "tools" / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[key] = mod
            try:
                got, _said_while_loading = _quietly(spec.loader.exec_module, mod)
            except BaseException:
                del sys.modules[key]
                raise
            if isinstance(got, tuple) and got[:1] == ("exit",):
                del sys.modules[key]
                raise RuntimeError(f"tools/{name}.py ended the program while it was loaded ({got[1]})")
        return sys.modules[key]

    for site in HOOK_SITES:
        checks.append((f"the hook line is in {site['file']}", functools.partial(site_problem, site, root)))

    @check("fail closed: a policy file that cannot be used ends a hooked module's load, and the bake's check finds a file that lost what its hook changes")
    def _fail_closed():
        for site in HOOK_SITES:
            # the hook line alone, where it belongs, in a file that has nothing of what the hook changes
            bare = hook_line(site["hook"]) + "\n" + (MAIN_LINE + "\n    pass\n" if site["where"] == "before_main" else "")
            if _line_problem_in(bare, site) is not None or site_problem_in(bare, site) is None:
                return f"a {site['file']} without {', '.join(HOOK_NEEDS[site['hook']][:2])} would pass the bake's check"
        line = hook_line(HOOK_SITES[0]["hook"])
        if not with_hook_line("x = 1\r\n", HOOK_SITES[0]["hook"]).endswith("x = 1\r\n" + line + "\r\n"):
            return "the hook line is not written with the line ends of a Windows checkout"
        kept = dict(_state)
        try:
            _state.update(read=True, policy=None, error="the self-test's stand-in for a damaged file")
            try:
                hook(HOOK_SITES[0]["hook"], {})
                return "a hooked module loads with a policy that cannot be used"
            except SystemExit as stop:                    # the program ends, with the sentence: not an error that an `except Exception` around an import could swallow
                if "cannot be used" not in str(stop.code):
                    return "a policy that cannot be used ends a hooked module's load without the sentence"
            except Exception as exc:                      # noqa: BLE001
                return f"a policy that cannot be used leaves a hooked module's load as {type(exc).__name__}, which upstream's code may catch and go on"
            for call in (active, lambda: config_refusal({}), lambda: url_reason("https://example.com/"), lambda: family_refused(other)):
                try:
                    call()
                    return "a policy that cannot be used is taken for no policy"
                except PolicyError:
                    pass
        finally:
            _state.clear()
            _state.update(kept)
        return None

    @check("names: the families left out are refused, the train's own are not")
    def _names():
        from strata_control import retired
        problem = _marked(retired, "is_name", "config_reason", "title")
        if problem:
            return problem
        if retired.NOT_OFFERED != sentences()["NOT_OFFERED"]:
            return "retired.NOT_OFFERED is not the train's sentence"
        for fid in allowed:
            if retired.is_name(fid) or retired.is_name("ANY-SIZE", fid):
                return f"{fid} is refused"
        for fid in (*policy["excluded"], "train-selftest-family"):
            if fid in policy["excluded"] and not retired.is_name(fid):
                return f"--family {fid} is not refused"
            if not retired.is_name("ANY-SIZE", fid):
                return f"a saved choice of the family {fid} is not refused"
        if retired.is_name("train-selftest-size") or retired.is_name(""):
            return "a size name that names no family is refused by itself"
        if not retired.is_name(retired.TAG + "-any-size") or retired.config_reason({"arch": "deepseek_v41"}) != "arch":      # (words the policy does not list)
            return "upstream's DeepSeek refusal no longer works"
        return None

    @check("run configs: the train's start, another model's does not" if refuse_start else "run configs: the train's start (the policy lets other models start)")
    def _configs():
        from strata_control import retired
        for fid, f in policy["families"].items():
            mine = [{"arch": a} for a in f["arch"]] + [{"exe": "component:" + p} for p in f["programs"]] + [{"exe": "/opt/strata/engine/" + p} for p in f["programs"]]
            if f["arch"] and f["programs"]:
                mine.append({"arch": f["arch"][0], "exe": "component:" + f["programs"][0], "family": fid})
                mine.append({"arch": f["arch"][0], "exe": "component:" + f["programs"][0], "split_fallback": {"exe": "component:" + f["programs"][0]},
                             "vision": {"exe": "/opt/strata/engine/" + f["programs"][0]}})
            for cfg in mine:
                if retired.config_reason(cfg) or config_family(cfg) != fid:
                    return f"a run config of {fid} is refused or not recognised: {cfg}"
        if retired.config_reason({}) or retired.config_reason({"remote_url": "http://127.0.0.1:1"}):
            return "a config that names no engine is refused"
        mine = next(({"arch": f["arch"][0], "exe": "component:" + f["programs"][0]} for f in policy["families"].values() if f["arch"] and f["programs"]), None)
        others = [({"exe": "/opt/strata/engine/strata"}, "train-engine"), ({"exe": "C:\\Strata\\engine\\strata.exe", "model_name": "another-model"}, "train-engine"),
                  ({"arch": "train-selftest-arch", "exe": "component:strata-train-selftest"}, "train-arch"), ({"arch": "train-selftest-arch"}, "train-arch"),
                  ({"family": "train-selftest-family"}, "train-family"),
                  *(({"arch": f["arch"][0], "exe": "/opt/strata/engine/strata"}, "train-engine") for f in policy["families"].values() if f["arch"]),
                  # a program whose name only HOLDS an allowed program's name is not that program
                  *(({"exe": "/opt/strata/engine/strata-x-" + p.replace("strata-", "", 1)}, "train-engine") for f in policy["families"].values() for p in f["programs"]),
                  *(({"exe": "/opt/x/my-" + p}, "train-engine") for f in policy["families"].values() for p in f["programs"])]
        if mine:
            others += [({**mine, "family": "train-selftest-family"}, "train-family"), ({**mine, "images": {"model": "train-selftest"}}, "train-images"),
                       ({**mine, "split_fallback": {"exe": "component:strata-train-selftest"}}, "train-engine"), ({**mine, "vision": {"exe": "/opt/strata/engine/strata-vision"}}, "train-reader")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strata-another-model.json"
            for cfg, why in others:
                path.write_text(json.dumps(cfg), encoding="utf-8")
                got = (retired.config_reason(cfg), retired.config_file_reason(path), config_file_refusal(path))
                if refuse_start and got != (why, why, why):
                    return f"a run config of another model is judged {got}, not {why}: {cfg}"
                if not refuse_start and any(got):
                    return f"the policy lets other models start, but this config is refused: {cfg}"
                if refuse_start and ("DeepSeek" in retired.refusal(cfg, retired.title(cfg, path)) or "Qwen" in retired.refusal(cfg) or "{" in retired.server_line(got[0])
                                     or title() not in server_line(got[0])):
                    return "the refusal's words are not the train's"
        if "DeepSeek" in retired.server_line("name") or "DeepSeek" in server_line("name"):
            return "a refused model name is explained with upstream's word for it (DeepSeek)"
        return None

    @check("own files and the scan: only the train's families")
    def _own_files():
        from strata_control import model_scan, models
        problem = _marked(models, "plan_import") or _marked(model_scan, "build_sets", "_generic_sets")
        if problem:
            return problem
        listed = sorted({str(s.get("family")) for s in model_scan.build_sets() if not allowed_family(s.get("family"))})
        if listed:
            return "the scan lists " + ", ".join(listed)

        class Stop(Exception):                            # the hooks themselves, on stand-ins for upstream's functions (the real ones need model files)
            def __init__(self, message, exit_code=1):
                super().__init__(message)
                self.exit_code = exit_code
        plans = {"other": {"candidate_selection": {"family": other}}, "mine": {"candidate_selection": {"family": allowed[0]}}, "unknown": {"candidate_selection": None}}
        ns = {"__name__": "strata_control.models (the self-test's stand-in)", "plan_import": lambda raw_path: plans[raw_path], "ProfileError": Stop}
        _hook_models(ns)
        try:
            ns["plan_import"]("other")
            return f"the person's own files of the family {other} would be imported"
        except Stop as stop:
            if stop.exit_code != 5 or title() not in str(stop):
                return f"own files of another family are refused, but not as upstream refuses a DeepSeek folder ({stop.exit_code}: {stop})"
        if ns["plan_import"]("mine") is not plans["mine"] or ns["plan_import"]("unknown") is not plans["unknown"]:
            return "own files of the train's family are not passed on as they are"
        sets = [{"family": other, "id": 1}, {"family": allowed[0], "id": 2}, {"family": "", "id": 3}]
        found = [{"family": other, "can_start": True, "missing": [{"name": "x.gguf", "bytes": 5, "source": "a hub"}], "download_gb": 1.0},
                 {"family": allowed[0], "can_start": True, "missing": [], "download_gb": 0.0}]
        ns = {"__name__": "strata_control.model_scan (the self-test's stand-in)", "build_sets": lambda setup=None: list(sets), "_generic_sets": lambda *a: found}
        _hook_model_scan(ns)
        if [x["id"] for x in ns["build_sets"]()] != [2, 3]:
            return "the scan's table still holds a set of another family"
        got = ns["_generic_sets"]()
        if got[0]["can_start"] or got[0]["missing"][0]["source"] or got[0]["download_gb"] or not got[1]["can_start"]:
            return "a split set of another family that the scan finds can still be started, or names where to download its missing part"
        return None

    @check("downloads: a repository, release file or host that is not the train's is refused")
    def _network():
        from strata_control import netpolicy, transfer
        import urllib.request
        hub = _hub_address()
        hub_in_capitals = "https://" + hub.split("://", 1)[-1].upper()
        problem = _marked(netpolicy, "build_opener")
        if problem:
            return problem
        guards = [[h for h in opener.handlers if type(h).__name__ == "TrainGuard"] for opener in (netpolicy.build_opener(), transfer._opener)]
        if not all(guards):
            return "an opener was built without the train's guard"
        guard = guards[0][0]
        net = policy["network"]
        repos = [repo for f in policy["families"].values() for repo in f["repos"]]
        release = (net["release_repositories"] or ("owner/repository",))[0]
        good = ["http://127.0.0.1:8080/v1/models", "http://localhost:8080/health", "http://[::1]:8080/health", "https://example.com/picture.png", "file:///tmp/x", "",
                f"https://github.com/{release}", f"https://github.com/{release}/archive/refs/heads/main.zip",
                *(f"{hub}/{repo}/resolve/main/file.bin" for repo in repos),
                *(f"{hub_in_capitals}/{repo.upper()}/resolve/main/file.bin" for repo in repos[:1]),           # (letter case does not count)
                *(f"https://hub-mirror.example/api/models/{repo}/tree/main" for repo in repos[:1]),
                *(f"https://hub-mirror.example/models/{repo}/resolve/master/file.bin" for repo in repos[:1])]
        bad = [(f"{hub}/{another_repo}/resolve/main/model.gguf", "repo"),
               (f"{hub}/{another_repo}/raw/main/config.json", "repo"), (f"{hub}/{another_repo}/blob/main/model.gguf", "repo"),
               (f"https://hub-mirror.example/api/models/{another_repo}/tree/main", "repo"), (f"https://hub-mirror.example/api/v1/models/{another_repo}/repo/files", "repo"),
               (f"https://hub-mirror.example/models/{another_repo}/resolve/master/file.bin", "repo"),
               (f"{hub}/{another_repo.replace('/', '%2F')}/resolve/main/model.gguf", "repo"),          # %2F is a "/"
               (f"https://github.com/{release}/releases/download/v0/train-policy-selftest-weights.pack", "release"),
               (f"https://github.com/{release}/releases/latest/download/train-policy-selftest-weights.pack", "release"),
               *((f"https://evillocalhost/{another_repo}/resolve/main/x.bin", "repo"), (f"http://notlocalhost/{another_repo}/resolve/main/x", "repo")),      # not this computer
               # the repository decides, not its owner and not how its name begins
               *((f"{hub}/{repo.split('/')[0]}/train-policy-selftest-another-model/resolve/main/model.gguf", "repo") for repo in repos if "/" in repo),
               *((f"{hub}/{repo}-train-policy-selftest/resolve/main/model.gguf", "repo") for repo in repos),
               *((f"{hub}/{repo}/resolve/main/../../../{another_repo}/resolve/main/x.bin", "address") for repo in repos[:1]),
               *((f"{hub}/{repo}/resolve/main/%2e%2e/%2e%2e/x.bin", "address") for repo in repos[:1]),
               *((f"https://{host}/models/any/model/resolve/master/file.bin", "host") for host in net["denied_hosts"]),
               *((f"https://cdn.{host}/file.bin", "host") for host in net["denied_hosts"][:1])]
        if net["release_repositories"] and net["release_assets"]:
            bad.append(("https://github.com/train-policy-selftest/another-repository/releases/download/v0/strata-feed.json", "release"))
        for url in good:
            if url_reason(url) is not None:
                return f"{url} is refused"
            if url.startswith("http"):
                guard.https_request(urllib.request.Request(url))
        for url, kind in bad:
            why = url_reason(url)
            if why is None or why[0] != kind:
                return f"{url} is judged {why}, not refused as a {kind}"
        for repo in repos[:1]:                            # where a hub or GitHub sends a download to: followed, except to a host that is never used
            if url_reason(f"https://cdn.example/{another_repo}/resolve/main/x", redirected=True) is not None:
                return "the storage address a download is handed on to is refused"
        if net["denied_hosts"] and url_reason(f"https://{net['denied_hosts'][0]}/x", redirected=True) is None:
            return "a download may be handed on to a host that is never used"
        if not enforce:
            return None if (allow_log and net["mode"] == "log") else f'the network mode is "{net["mode"]}": nothing is refused (--allow-log accepts mode "log")'
        for url, _kind in bad:
            try:
                _quietly(guard.https_request, urllib.request.Request(url))
            except urllib.error.URLError as exc:
                if not isinstance(exc, _refusal_type()) or title() not in str(exc):
                    return f"{url}: {exc}"
                continue
            return f"the guard let {url} through"
        try:                                              # the request a redirect makes carries a redirect_dict (urllib's own handler): judged as the target it is
            handed_on = urllib.request.Request(f"https://{(net['denied_hosts'] or ('train-policy-selftest.example',))[0]}/x")
            handed_on.redirect_dict = {"x": 1}
            _quietly(guard.https_request, handed_on)
            if net["denied_hosts"]:
                return "the guard follows a redirect to a host that is never used"
        except urllib.error.URLError:
            if not net["denied_hosts"]:
                return "the guard refuses the storage address a download is handed on to"
        del _said[:]
        first = _quietly(lambda: _refused_quietly(bad[0][0]))[1]
        second = _quietly(lambda: _refused_quietly(bad[0][0]))[1]
        if title() not in first or second:
            return "a refused download is not said once, in the train's words, where the person reads it (stderr)"
        return None

    @check("the scripted engine (--engine mock): its config is not judged as a model in its own server, an image generation section is; every other start is "
           "judged before the server does anything")
    def _scripted_engine():
        # serve/server.py itself is not loaded here (it needs the packages of the Terminal's own Python, which a build box may not have): the hook is
        # applied to a stand-in for its main() and for its shape rule; that the file has both, and the hook line, is checked above
        from strata_control import retired
        cfg = {"exe": "/opt/train-selftest/engine.exe", "model_name": "mock"}
        bare = {"args": ["--model", "/models/train-selftest.strata"]}                      # no "exe", no "arch": the server's shape rule fills them in
        pictures = {**cfg, "images": {"model": "train-selftest"}}                          # image generation: the server sets it up for every engine
        seen: list = []

        def shape_rule(c):
            if isinstance(c, dict) and not c.get("exe") and "--model" in (c.get("args") or []):
                c.update(arch="train-selftest-arch", exe="component:strata-train-selftest")

        def server_main(argv=None, **kw):
            if seen is None:                              # (never run: the option names of the server's parser, which the hook reads from _main()'s code)
                return kw.get("--engine"), kw.get("--engine-url"), kw.get("--config"), kw.get("--port")
            seen.append(retired.config_reason(cfg))
            if argv and argv[-1] == "then the shape rule":
                ns["_autocorrect_shape_config"](dict(bare))
            return 0
        ns = {"__name__": "serve.server (the self-test's stand-in)", "main": server_main, "_main": server_main, "_autocorrect_shape_config": shape_rule}
        _hook_server(ns)
        try:                                              # a server whose _main() no longer builds the parser: the hook could not read a shortened --conf
            _hook_server({**ns, "main": server_main, "_main": lambda argv=None: 0, "_autocorrect_shape_config": shape_rule})
            return "a serve/server.py whose _main() has no option --config would pass"
        except HookError:
            pass
        with tempfile.TemporaryDirectory() as tmp:
            path, bare_path, pictures_path = Path(tmp) / "strata-mock.json", Path(tmp) / "strata-bare.json", Path(tmp) / "strata-pictures.json"
            path.write_text("\ufeff" + json.dumps(cfg), encoding="utf-8")
            bare_path.write_text(json.dumps(bare), encoding="utf-8")
            pictures_path.write_text(json.dumps(pictures), encoding="utf-8")
            lines = [(["--engine", "mock", "--config", str(path)], 0, [None]), (["--engine=mock", f"--config={path}"], 0, [None]),
                     (["--engine", "mock", "--conf", str(path)], 0, [None]), (["--engine", "mock", f"--confi={path}"], 0, [None]),      # a shortened option, as argparse takes it
                     (["--engine", "mock", "--config", str(bare_path), "then the shape rule"], 0, [None if not refuse_start else "train-engine"]),
                     (["--engine", "mock", "--config", str(pictures_path)], 2, []), (["--engine=mock", "--conf", str(pictures_path)], 2, []),
                     (["--engine", "strata", "--config", str(path)], 2, []), (["--config", str(path)], 2, []),
                     (["--engine", "strata", "--conf", str(path)], 2, []), ([f"--confi={path}"], 2, []), (["--engine", "strata", "--conf", str(bare_path)], 2, []),
                     (["--engine", "mock", "--config", str(path), "--engine", "strata"], 2, []), (["--engine", "remote", "--config", str(path)], 2, []),
                     (["--engine", "strata", "--config", str(bare_path)], 2, []),
                     (["--engine", "strata", "--config", str(Path(tmp) / "missing.json")], 0, ["train-engine"])]
            for line, code, judged in lines:
                del seen[:]
                got, said = _quietly(ns["main"], line)
                want = (code, judged) if refuse_start else (0, [None])
                if (got, seen) != want:
                    return f"a server started with {' '.join(line[:3])} ... ended with {got} and its config was judged {seen}; expected {want[0]} and {want[1]}"
                if refuse_start and code == 2 and title() not in said:
                    return "a start that is refused does not say so in the train's words"
            if refuse_start:
                got, said = _quietly(ns["_autocorrect_shape_config"], dict(bare))          # the same judgement at the shape rule itself
                if got != ("exit", 2) or title() not in said:
                    return "a config the server's shape rule turns into another model's is not stopped there"
                _mock_servers.append(True)                # and in a server on the scripted engine: the engine is let through there, image generation is not
                try:
                    got, said = _quietly(ns["_autocorrect_shape_config"], dict(pictures))
                    quiet = _quietly(ns["_autocorrect_shape_config"], dict(cfg))[0]
                finally:
                    _mock_servers.pop()
                if got != ("exit", 2) or title() not in said or quiet == ("exit", 2):
                    return "the shape rule of a server on the scripted engine lets an image generation section through, or stops the scripted engine's own config"
        if _scripted or _mock_servers or (refuse_start and retired.config_reason(cfg) != "train-engine"):
            return "the config is still let through after its server ended"
        return None

    @check("hand-over: never to a Control of another train")
    def _handover():
        from strata_cli import handover
        problem = _marked(handover, "find_target")
        if problem:
            return problem
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "control"
            folder = base / "999.0.0"
            (folder / "strata_control").mkdir(parents=True)
            python = handover.bundled_python(folder)
            python.parent.mkdir(parents=True)
            python.write_text("", encoding="utf-8")
            (folder / "strata.py").write_text("", encoding="utf-8")
            (folder / "VERSION").write_text("999.0.0\n", encoding="utf-8")
            (base / "active.json").write_text(json.dumps({"folder": "999.0.0", "version": "999.0.0"}), encoding="utf-8")
            if handover.find_target("0.1.0", {}, Path(tmp))[0] is not None:
                return "a newer Control with no policy would take over"
            for text, what in ((json.dumps({"train": policy["train"] + "-other"}), "of another train"), ("{", "whose policy cannot be read"),
                               (json.dumps([policy["train"]]), "whose policy is not a policy"), (json.dumps({"train": policy["train"].upper() + " "}), "of a train with a similar name")):
                (folder / "strata_control" / POLICY_NAME).write_text(text, encoding="utf-8")
                if handover.find_target("0.1.0", {}, Path(tmp))[0] is not None:
                    return f"a newer Control {what} would take over"
            (folder / "strata_control" / POLICY_NAME).write_text(json.dumps({"train": policy["train"]}), encoding="utf-8")
            if handover.find_target("0.1.0", {}, Path(tmp))[0] is None:
                return "a newer Control of this train is not handed over to"
        return None

    try:
        drafter = inkling_drafter_allowed()               # the policy's data, read here so that the line below says which way this policy has it
    except Exception:                                     # noqa: BLE001 - the check itself runs it again and reports what broke
        drafter = None

    @check("Inkling's drafter: " + {True: "the policy lists where it comes from, so it is fetched and asked for when it is missing",
                                    False: "the policy does not list where it comes from, so it is not fetched and not asked for",
                                    None: "asked for only when the policy lists where it comes from"}[drafter])
    def _drafter():
        from strata_cli import drafting_cmd
        problem = _marked(drafting_cmd, "_inkling_missing_drafter", "run")
        if problem:
            return problem
        state["drafter"] = inkling_drafter_allowed()
        if not state["drafter"] and drafting_cmd._inkling_missing_drafter(None) is not None:
            return "`strata drafting` still reports the drafter as missing"
        return None

    @check("`strata drafting`: no drafter of another model is planned, sized or fetched")
    def _drafting():
        from strata_cli import drafting_cmd
        if not getattr(drafting_cmd.run, _MARK, None):
            return "not wrapped: run"

        def asked(command: str, **more):
            return argparse.Namespace(**{"drafting_command": command, "output": "json", "family": None, "model": None, "config": None, "mode": None, "data_dir": None, **more})
        with tempfile.TemporaryDirectory() as tmp:
            left = Path(tmp) / "strata-another-model.json"
            left.write_text(json.dumps({"exe": "/opt/strata/engine/strata", "model_name": "another-model"}), encoding="utf-8")
            refused = [asked("plan", family=other), asked("fetch", family="train-selftest-family"), asked("refresh", config=str(left), check=True)]
            if policy["excluded"]:
                refused.append(asked("plan", model=policy["excluded"][0]))
            if refuse_start:
                refused += [asked("plan", config=str(left)), asked("fetch", config=str(left))]
            for a in refused:
                got, said = _quietly(drafting_cmd.run, a)
                if got != 2 or '"not_offered"' not in said or title() not in said:
                    return f"`strata drafting {a.drafting_command}` for another model ended with {got}: {said.strip()[:200]}"
            nothing = [asked("plan"), asked("fetch"), asked("plan", output="human")]
            nothing += [asked("plan", family=fid) for fid in allowed if not drafting_cmd._is_inkling_drafting(asked("plan", family=fid))]
            for a in nothing:
                got, said = _quietly(drafting_cmd.run, a)
                if got != 0 or "Nothing to download." not in said or names_left_out(said):
                    return f"`strata drafting {a.drafting_command}` that names no drafter of the train's ended with {got}: {said.strip()[:200]}"
        return None

    @check("one family's own commands and names (`strata models update`, `move-to-main`, a size name of a family that is left out, a build of the person's own)")
    def _one_family():
        from strata_cli import route_move_cmd, tier_update_cmd
        from strata_cli.launch import custom
        from strata_control import hy4_gguf, qwen4_family
        problem = (_marked(tier_update_cmd, "run", "check", "run_update") or _marked(route_move_cmd, "run", "check", "run_move") or _marked(custom, "find", "use_installed")
                   or _marked(hy4_gguf, "canonical"))
        if problem:
            return problem
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strata-another-model.json"
            cfg = {"custom": True, "display_name": "Train Selftest", "base_family": other, "base_model": "ANY-SIZE", "exe": "/opt/strata/engine/strata", "args": []}
            path.write_text(json.dumps(cfg), encoding="utf-8")
            if not allowed_family(qwen4_family.FAMILY):
                for mod, work, key in ((tier_update_cmd, "run_update", "updated"), (route_move_cmd, "run_move", "moved")):
                    got, said = _quietly(mod.run, argparse.Namespace(config=str(path), name=None, check=False, output="human"))
                    if got != 2 or title() not in said:
                        return f"{mod.__name__}.run is not refused ({got})"
                    result = getattr(mod, work)(path)         # (the function the launch calls: it must start no process)
                    if mod.check(path) is not None or not isinstance(result, dict) or result.get(key) or not result.get("failed") or title() not in str(result.get("note")):
                        return f"{mod.__name__}.{work} would still run for a model of another family"
            if not allowed_family(hy4_gguf.FAMILY) and any(hy4_gguf.canonical(b) for b in hy4_gguf.BUILDS):
                return "a Hy4-Flash size name is still answered as one of its builds"

            class Catalog:                                # (what custom.entries reads: the installed run configs)
                def installed_configs(self):
                    return [{"path": str(path)}]
            for name in ("another-model", "train selftest"):
                try:
                    custom.find(Catalog(), name)
                    return "a build of the person's own on another family's model would be launched"
                except ValueError as exc:
                    if str(exc) != sentences()["NOT_OFFERED"]:
                        return f"a build on another family's model is refused in other words: {exc}"
            if custom.find(Catalog(), "no-such-build") is not None:
                return "a name that is no build is found"
            try:
                custom.use_installed(argparse.Namespace(drafting=None), custom.entries(Catalog())[0])
                return "the launch settings can be pointed at a build on another family's model"
            except ValueError:
                pass
        return None

    @check("the tools that fetch by themselves: tools/quantscope.py asks the train's rule first, tools/strata_inspect.py is off")
    def _direct_tools():
        import types
        import urllib.request
        hub = _hub_address()
        scope, inspect_tool = load_tool("quantscope"), load_tool("strata_inspect")
        problem = _marked(vars(scope), "http", "resolve", "main") or _marked(vars(inspect_tool), "main")
        if problem:
            return problem
        got, said = _quietly(inspect_tool.main)
        if got != ("exit", 2) or title() not in said:
            return f"tools/strata_inspect.py still runs ({got})"
        unknown = sorted(set(direct_fetches(root)) - set(DIRECT_FETCH_REVIEWED))
        if unknown:
            return ("these files open a connection themselves, not through netpolicy, and nobody has read them for this train (DIRECT_FETCH_REVIEWED): "
                    + ", ".join(unknown))
        if not enforce:
            return None
        opened: list = []

        def opens(request, *args, **kwargs):
            opened.append(getattr(request, "full_url", request))
            raise OSError("the self-test opens no connection")
        real = scope.urllib
        scope.urllib = types.SimpleNamespace(request=types.SimpleNamespace(urlopen=opens, Request=urllib.request.Request))
        try:
            for call, arg in ((scope.http, f"{hub}/{another_repo}/resolve/main/model.gguf"), (scope.resolve, f"hf:{another_repo}"),
                              (scope.resolve, f"{hub}/{another_repo}/resolve/main/model.gguf"),
                              *((scope.resolve, f"https://{host}/models/any/model/resolve/master/x.gguf") for host in policy["network"]["denied_hosts"][:1])):
                try:
                    _quietly(call, arg)
                    return f"quantscope read {arg}"
                except _refusal_type():
                    pass
                except Exception as exc:                  # noqa: BLE001
                    return f"quantscope did not refuse {arg} ({type(exc).__name__}: {exc})"
            if opened:
                return f"quantscope opened {opened[0]} before the rule was asked"
        finally:
            scope.urllib = real
        return None

    @check("the catalog loads (tools/strata_mcp.py, setup.py)")
    def _catalog():
        mod = load_tool("strata_mcp")
        state["tmp"] = tempfile.TemporaryDirectory()
        state["mcp"], state["strata"] = mod, mod.Strata(state["tmp"].name, root)
        setup = state["strata"].setup_module()
        if setup is None:
            return "setup.py could not be loaded (the catalog would fall back to its built-in table)"
        state["setup"] = setup
        return (_marked(mod.Strata.__dict__, "setup_module", "tables", "own_families", "recommend", "_mac_recommend", "installed") or _marked(mod.Tools.__dict__, "install_plan", "strata_start")
                or _marked(vars(mod), "tool_defs")
                or _marked(vars(setup), "main", "say", "menu_families", "feed_models_setup", "setup_images", "inkling_fetch_dflash2", "mac_setup", "mac_control_setup", "sycl_setup",
                           "intel_control_setup", "prepare_pack_only", "model_fit_label", "confirm_risk", "ok", "warn"))

    @check("the catalog offers exactly the train's families and their sizes")
    def _families():
        if "setup" not in state:
            return "the catalog did not load"
        strata = state["strata"]
        models, families = strata.tables()[:2]
        if set(families) != set(allowed):
            return f"it offers {sorted(families)}, the policy allows {sorted(allowed)}"
        if not isinstance(getattr(state["setup"], "FAMILIES", None), dict) or any(not allowed_family(f) for f in state["setup"].FAMILIES):
            return "setup.py's FAMILIES still holds other families"
        for owner, where in ((vars(state["setup"]), "setup.py"), (vars(state["mcp"]), "tools/strata_mcp.py")):
            for key, table in owner.items():
                if _FAMILY_TABLE.fullmatch(str(key)) and isinstance(table, dict):
                    left = [f for f in table if not allowed_family(f)]
                    if left:
                        return f"{where}: {key} still holds {', '.join(map(str, left))}"
        sizes = {str(m) for f in allowed for m in strata.sizes_of(models, f)}
        stray = sorted(str(m) for m in models if str(m) not in sizes)
        if stray:
            return "the size table still holds sizes of other families: " + ", ".join(stray[:8])
        if not all(strata.sizes_of(models, f) for f in allowed):
            return "a family of the train has no size left in the catalog"
        hidden = [m for m in state["mcp"].Strata.__dict__ if m.endswith("_visible") and not getattr(state["mcp"].Strata.__dict__[m], _MARK, None)]
        shown = [m for m in hidden if getattr(strata, m)()]
        if len(shown) != len(allowed):
            return f"the visibility switches that still answer are {hidden}; {len(shown)} of them say yes for {len(allowed)} families"
        return None

    @check("what an assistant is told (the MCP server's instructions and tools): the train's models, and no other by name")
    def _words():
        if "setup" not in state:
            return "the catalog did not load"
        mcp, tools = state["mcp"], state["mcp"].Tools(state["strata"])
        if title() not in mcp.INSTRUCTIONS or any(f["title"] not in mcp.INSTRUCTIONS for f in policy["families"].values()):
            return "the instructions do not name the train and its models"
        defs = tools.defs()
        texts = [("the instructions", mcp.INSTRUCTIONS)]
        todo = [(f"the tool {d.get('name')}", d) for d in defs]
        while todo:
            where, item = todo.pop()
            if isinstance(item, str):
                texts.append((where, item))
            elif isinstance(item, dict):
                todo.extend((where, v) for k, v in item.items() if k not in ("enum", "pattern"))
            elif isinstance(item, (list, tuple)):
                todo.extend((where, v) for v in item)
        for where, text in texts:
            if names_left_out(text):
                return f"{where} names {names_left_out(text)[0]}: {text[:120]}"
        install = next((d for d in defs if d.get("name") == "strata_install"), None)
        props = (install or {}).get("inputSchema", {}).get("properties", {})
        sizes = {str(m) for f in allowed for m in state["strata"].sizes_of(state["strata"].tables()[0], f)}
        if set(props.get("family", {}).get("enum", ())) != set(allowed) or not set(props.get("model", {}).get("enum", ())) <= sizes or not props.get("model", {}).get("enum"):
            return "the install tool offers a family or a size that is not the train's"
        if any(fid not in props["family"].get("description", "") for fid in allowed):
            return "the install tool does not say what its families are"
        return None

    @check("installs: another family is refused before anything is planned")
    def _installs():
        if "setup" not in state:
            return "the catalog did not load"
        tools = state["mcp"].Tools(state["strata"])
        for fid, model in ((other, None), ("train-selftest-family", None), (None, "train-selftest-size")):
            try:
                tools.install_plan(fid, model, None, None, None, None, None, None, None, None, None)
            except state["mcp"].ToolError as exc:
                if title() not in str(exc):
                    return f"--family {fid} --model {model}: refused, but not in the train's words ({exc})"
                continue
            return f"an install of the family {fid} (size {model}) was planned"
        for func in [k for k in vars(state["setup"]) if k.startswith("install_")]:
            if not getattr(vars(state["setup"])[func], _MARK, None) and callable(vars(state["setup"])[func]):
                import inspect
                if list(inspect.signature(vars(state["setup"])[func]).parameters)[:2] == ["a", "family"]:
                    return f"setup.py's {func} is not guarded"
        return None

    @check("a model of another family that is still on the disk: listed apart, and not started")
    def _left_on_disk():
        if "setup" not in state:
            return "the catalog did not load"
        strata, tools = state["strata"], state["mcp"].Tools(state["strata"])
        left = Path(state["tmp"].name) / "strata-train-selftest.json"
        left.write_text(json.dumps({"exe": "/opt/strata/engine/strata", "args": [], "model_name": "train-selftest"}), encoding="utf-8")
        try:
            listed = strata.installed()
            names = [m.get("model") for m in listed.get("models", [])]
            apart = [m.get("model") for m in listed.get("not_run_by_this_release", [])]
            if refuse_start and ("train-selftest" in names or "train-selftest" not in apart):
                return f"it is listed with the installed models ({names}; apart: {apart})"
            for model in ("train-selftest", None):
                try:
                    tools.strata_start(model, None, None, 0)
                    return "it was started"
                except state["mcp"].ToolError as exc:
                    if refuse_start and (title() not in str(exc) or "strata_install" in str(exc)):
                        return f"its start is refused, but not in the train's words: {exc}"
        finally:
            left.unlink()
        return None

    @check("setup.py as a program: another family, a setup that names no model and the switches of other families stop before upstream's main(); "
           "`--check` lists no size of another model, and the RAM lines say whose figure they give")
    def _setup_program():
        site = next(s for s in HOOK_SITES if s["hook"] == "setup")
        path, line = site_path(site, root), hook_line("setup")
        text = path.read_text(encoding="utf-8-sig")
        if line not in text:
            return "the hook line is not in setup.py"
        ns: dict = {"__name__": "__main__", "__file__": str(path)}
        reached, fed, kept = [], [], sys.argv
        sys.argv = [str(path)]
        try:
            _quietly(exec, compile(text.split(line, 1)[0], str(path), "exec"), ns)       # the file's own lines up to the hook line: main() is defined and not run
            problem = setup_main_problem(ns)
            if problem:
                return problem
            # the look at main() itself has to notice what upstream could change: a setup path nobody has read, and a main() that no longer goes through the guarded places
            import types
            code = ns["main"].__code__
            more = {**ns, "train_selftest_setup": lambda *a, **k: 0}
            more["main"] = types.FunctionType(code.replace(co_names=code.co_names + ("train_selftest_setup",)), more)
            if "train_selftest_setup" not in str(setup_main_problem(more)):
                return "a setup function that upstream adds to main() would not be noticed"
            for place in _SETUP_PLACES:
                moved = types.FunctionType(code.replace(co_names=tuple("train_selftest_moved" if n == place else n for n in code.co_names)), ns)       # (read, never run)
                if place not in str(setup_main_problem({**ns, "main": moved})):
                    return f"a main() that no longer goes through {place} would not be noticed"
            for words in _PC_RAM:                         # upstream's own words of the RAM lines, as main() holds them: each one with a word more
                said_anew = types.FunctionType(code.replace(co_consts=tuple(c + " now" if isinstance(c, str) and c == words else c for c in code.co_consts)), ns)
                if "_PC_RAM" not in str(setup_main_problem({**ns, "main": said_anew})):
                    return f"a RAM line that upstream words another way would not be noticed ({words.strip()[:40]}...)"
            standin_main(ns, reached)                     # upstream's main() is never entered here: nothing is installed
            ns["feed_models_setup"] = lambda *a, **k: fed.append(1)
            hook("setup", ns)

            def run(argv):
                del reached[:]
                sys.argv = [str(path), *argv]
                got, said = _quietly(ns["main"])
                return got, [list(r) for r in reached], said
            mine = allowed[0]
            stops = [["--family", other, "--yes"], ["--family", "train-selftest-family"], ["--fam", other], [f"--famil={other}"], ["--family", mine, "--family", other, "--yes"],
                     [f"--family={mine}", "--fam", other], ["--images", "train-selftest", "--family", mine], ["--family", mine, "--images=no", "--images", "train-selftest"],
                     ["--model", "train-selftest-size", "--yes"], ["--inspect", f"hf:{another_repo}"], ["--insp", f"hf:{another_repo}"]]
            if not any(allowed_family(f) for f in ns["QWEN4_FAMILIES"]):
                stops += [[flag, "strata-x.json"] for flag in _QWEN4_SWITCHES] + [[_QWEN4_SWITCHES[0] + "=strata-x.json"]]
            for argv in stops:
                got, went, said = run(argv)
                if got != 2 or went or title() not in said:
                    return f"`setup.py {' '.join(argv)}` ended with {got} and reached upstream's main() {len(went)} time(s)"
            for argv, want in ((["--family", mine, "--yes"], ["--family", mine, "--yes"]), (["--fam", mine], ["--family", mine]), ([f"--fami={mine}"], [f"--family={mine}"]),
                               (["--update"], ["--update"]), (["--images", "no", "--family", mine], ["--images", "no", "--family", mine])):
                got, went, said = run(argv)
                if got != 0 or went != [want]:
                    return f"`setup.py {' '.join(argv)}` did not reach upstream's main() as {want}: {got}, {went}"
            for argv in (["--setup", "--yes"], ["--yes", "--family", ""], ["--yes", "--family="]):          # setup would choose a family by itself here
                sys.argv = [str(path), *argv]
                got, said = _quietly(ns["menu_families"], False)
                if got != ("exit", 1) or "--family " + recommend_order()[0] not in said:
                    return f"a PC setup that names no model (`{' '.join(argv)}`) is not stopped at the menu: {got}"
                got, said = _quietly(ns["mac_control_setup"], argparse.Namespace(family=None, check=False, yes=True))
                if got != ("exit", 1):
                    return f"a Mac setup that names no model is not stopped: {got}"
            calls = [(name, lambda fn=ns[name]: fn(argparse.Namespace(family=other), other)) for name in sorted(ns) if name.startswith("install_") and getattr(ns[name], _MARK, None)]
            calls += [(name, lambda fn=ns[name]: fn(argparse.Namespace(family=fam))) for name in ("intel_control_setup", "prepare_pack_only") for fam in (other, None)]
            calls.append(("mac_control_setup", lambda: ns["mac_control_setup"](argparse.Namespace(family=other, check=False, yes=True))))
            for name, call in calls:
                got, said = _quietly(call)
                if got != ("exit", 2) or title() not in said:
                    return f"setup.py's {name} does not refuse the family {other}: {got}"
            for name in ("mac_setup", "sycl_setup"):
                got, said = _quietly(ns[name], ["--yes"])
                if got != 2 or title() not in said:
                    return f"setup.py's {name} is not refused: {got}"
            got, said = _quietly(ns["feed_models_setup"])
            if got is not None or fed:
                return "the signed feed's model list is still read"
            got, said = _quietly(ns["setup_images"], argparse.Namespace(images="train-selftest"), {}, False, Path(path).parent)
            if got is not None or title() not in said:
                return "image generation is not left out"
            got, said = _quietly(ns["say"], "Strata - " + _PC_TITLE[0] + _PC_TITLE[1] + " (a GPU + system RAM + CPU)")
            if _PC_TITLE[0] in said or title() not in said:
                return f"the title of a PC setup that names no family still says {_PC_TITLE[0]}"
            # `--check` on a PC: upstream's main() lists the sizes of its main engine's models, for every --family.  The place it judges the first one stops
            sizes = [m for m, d in ns["MODELS"].items() if not any(allowed_family(f) for f in (d.get("families", ("qwen", "swift")) if isinstance(d, Mapping) else ()))]
            for argv in (["--check"], ["--check", "--family", mine]):
                for size in sizes[:1] + sizes[-1:] + ["train-selftest-size"]:
                    sys.argv = [str(path), *argv]
                    got, said = _quietly(ns["model_fit_label"], size, 64.0, {"index": 0, "name": "train-selftest", "vram_gb": 24.0})
                    if got != ("exit", 2) or title() not in said or "strata launch --plan" not in said or names_left_out(said):
                        return f"`setup.py {' '.join(argv)}` would still say whether the size {size} of another model fits this PC: {got}"
            # the RAM lines of a PC, with upstream's own words (_PC_RAM).  Upstream's stop is kept and no model the train leaves out is named.  Where the
            # train offers none of the main engine's sizes, each line says whose figure it gives and where the answer for the train's models is
            figure, less = "RAM: 8" + _PC_RAM_NEEDS + "32", "RAM: 8" + _PC_RAM_LESS[0] + "32" + _PC_RAM_LESS[1]
            got, said = _quietly(ns["confirm_risk"], figure + _PC_RAM_WHY, False, True, figure + " GB", _PC_RAM_HINT)
            if got != ("exit", 1) or said.count("RAM: 8 GB") != 2 or names_left_out(said):
                return f"the RAM line of a PC setup names {(names_left_out(said) or ['nothing, and is not said twice as upstream says it'])[0]}"
            lines = [said, _quietly(ns["warn"], less)[1], _quietly(ns["ok"], less + "; train-selftest")[1]]
            if any("RAM: 8 GB" not in text or names_left_out(text) for text in lines) or "; train-selftest" not in lines[2]:
                return "the RAM line that `setup.py --check` says on a PC is not said, or names a model the train leaves out"
            if len(sizes) == len(ns["MODELS"]):
                upstreams = [w.strip() for w in (_PC_RAM_NEEDS, _PC_RAM_WHY, _PC_RAM_HINT, _PC_RAM_LESS[1])]
                shown = [l for l in said.splitlines() if l.startswith("  ") and l.strip()] + lines[1:]        # the warning, the stop, its hint; then the two lines
                if (len(shown) != 5 or any("main engine" not in l or any(w in l for w in upstreams) for l in shown)
                        or any("strata launch --plan" not in l for l in (shown[0], *shown[2:]))):
                    return "a RAM line of a PC setup still reads as if its figure were the figure of this release's models"
            # a RAM line that upstream words another way is not reworded, and still it names no model the train leaves out
            said_anew = "Memory: 8" + _PC_RAM_NEEDS + "32"
            got, said = _quietly(ns["confirm_risk"], said_anew + _PC_RAM_WHY, False, True, said_anew + " GB", _PC_RAM_HINT)
            if got != ("exit", 1) or said.count("Memory: 8 GB") != 2 or _PC_RAM_NAME.strip() in said or names_left_out(said):
                return "a RAM line of a PC setup that upstream words another way would name a model the train leaves out"
            if _quietly(ns["warn"], "train-selftest")[1].strip() != "[!]  train-selftest" or _quietly(ns["ok"], "train-selftest")[1].strip() != "[ok] train-selftest":
                return "a line of setup that is not the RAM line is no longer said as upstream says it"
        finally:
            sys.argv = kept
        return None

    for label, hw in SELFTEST_COMPUTERS:
        def _recommend(hw=hw, label=label):
            if "setup" not in state:
                return "the catalog did not load"
            strata = state["strata"]
            listed = [f.get("family") for f in strata.model_table(hw)]
            if any(not allowed_family(f) for f in listed):
                return f"the model list holds {listed}"
            rec = strata.recommend(hw)
            if rec.get("family") is None:
                return None if rec.get("why") else "nothing is recommended, and no reason is given"
            if not allowed_family(rec["family"]) or rec.get("model") not in strata.sizes_of(strata.tables()[0], rec["family"]):
                return f"it recommends {rec.get('family')} {rec.get('model')}"
            if names_left_out(rec.get("why")) or names_left_out(rec.get("setup_command")):
                return f"the recommendation's words name another model: {rec.get('why')}"
            state.setdefault("picks", []).append(f"{label}: {rec['family']} {rec['model']}")
            return None
        checks.append((f"the recommendation for {label} is one of the train's models, or none", _recommend))
    return checks


def _refused_quietly(url: str) -> None:
    """check_url for an address that is refused, without the error (the self-test reads what was said on stderr)."""
    try:
        check_url(url)
    except _refusal_type():
        pass


def selftest(expect: str | None = None, allow_log: bool = False, out: Callable = print) -> int:
    """--selftest: 0 when every check passes, 1 when one fails, 2 when the policy file cannot be used.  `expect` is the train that must be
    active ("none": no policy at all)."""
    try:
        policy = load()
    except PolicyError as exc:
        out(f"FAIL  {exc}")
        return 2
    if expect == "none" or (policy is None and not expect):
        out("ok    this Terminal has no train policy" if policy is None else f"FAIL  a train policy is active ({policy['train']}); none was expected")
        return 0 if policy is None else 1
    if policy is None or (expect and policy["train"] != expect):
        out(f"FAIL  the train policy {expect!r} was expected, and " + ("no policy file is here" if policy is None else f"the active one is {policy['train']!r}") + f" ({POLICY_FILE})")
        return 1
    out(f"ok    the train policy is {policy['train']}: {offer_words()}")
    failed = 0
    for label, fn in _selftest_checks(allow_log):
        try:
            problem = fn()
        except Exception as exc:                          # noqa: BLE001 - a check that breaks is a failed check, and the rest still run
            problem = f"{type(exc).__name__}: {exc}"
        failed += bool(problem)
        out(("FAIL  " if problem else "ok    ") + label + (f": {problem}" if problem else ""))
    out(f"train policy self-test: {'FAILED, ' + str(failed) + ' check(s)' if failed else 'passed'} ({policy['train']})")
    return 1 if failed else 0


def main(argv: list | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m strata_control.train_policy",
                                 description="The release train's policy: which model families this Terminal may offer, set up, fetch and start.")
    ap.add_argument("--show", action="store_true", help="print the active policy in plain words (the train, its model families and their makers)")
    ap.add_argument("--selftest", action="store_true",
                    help="check that the policy is active and enforced: every hook line is in its file and works, the catalog offers only the train's families, the "
                         "recommendation is one of them, other names and run configs are refused, and the download guard refuses another repository. Nothing is "
                         "downloaded and no program is started. Exit 0: all passed; 1: a check failed; 2: the policy file cannot be used")
    ap.add_argument("--expect", metavar="NAME", help="with --selftest: the train that must be active (wolf); `none` passes only when there is no policy at all")
    ap.add_argument("--allow-log", action="store_true", help='with --selftest: pass with the network mode "log" too (fetches are noted, not refused)')
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest(a.expect, a.allow_log)
    if a.expect or a.allow_log:
        ap.error("--expect and --allow-log go with --selftest")
    try:
        return show()
    except PolicyError as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    from strata_control import train_policy as _this_module     # the hooked modules import this module by its name: run the copy they use, not a second one
    sys.exit(_this_module.main())
