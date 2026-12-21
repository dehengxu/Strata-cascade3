"""kingdonb fork: the release train's policy (strata_control/train_policy.py, tools/fork/trains/wolf.policy.json).

A Terminal of the Wolf train offers, sets up, downloads and starts Inkling-2-Mini (Thinking Machines) and NemoChonk-Nano-95B-A7B
(Mistral AI), and nothing else. The tree itself carries no policy: `tools/fork/fork_release.py bake . --train wolf` copies the policy
file beside the module and writes one hook line into each file of train_policy.HOOK_SITES, in the build's checkout only. So there are
three things to show here:

1. With no policy file every hook does nothing (NoPolicy, and BakedCopy.test_1_*: a copy with the hook lines and no policy file has
   the same functions and tables as the tree).
2. The rules themselves: the file's checks (a broken file stops the Terminal, it does not free it), the names, the run configs, the
   addresses, the hook lines (PolicyFile, Names, RunConfigs, Addresses, HookLines, Hooks), and the list of the shipped files that open
   a connection by themselves (Fetches).
3. A baked copy of terminal/ in a temp folder behaves as the train says (BakedCopy). Those checks run in child processes, because a
   hook changes the module it sits in for the whole process. The copy's programs are started too: setup.py, serve/server.py, strata.py,
   the MCP server and the two tools of tools/ that carry a hook.

No test opens a connection: the addresses are judged as text, and the openers get a stand-in for the web (FakeWeb)."""
from __future__ import annotations

import contextlib
import email
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
import urllib.response
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]              # terminal/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO / "tools" / "fork"))

import fork_release  # noqa: E402
from serve import inkling_kind, nemochonk_kind, qwen4_kind  # noqa: E402
from strata_control import inkling_family, nemochonk_family, netpolicy  # noqa: E402

MODULE = ROOT / "strata_control" / "train_policy.py"
WOLF_POLICY = REPO / "tools" / "fork" / "trains" / "wolf.policy.json"
INKLING, NEMOCHONK = "inkling-2-mini", "nemochonk"
#: Inkling-2-Mini's DFlash 2 drafter comes from two repositories of its own, and the Wolf policy lists both (the owner's ruling, 2026-12-19): upstream's
#: re-quantised copy, and the original of Inco AI, Inc. (a US company), whose model card names thinkingmachines/Inkling-2-Mini as the base model
DRAFTER_REPOS = ["strata-engine/Inkling-2-Mini-DFlash2", "incoai/Inkling-2-Mini-DFlash2"]
#: every family id of upstream v0.2.35 that Wolf leaves out, and the hidden image model
LEFT_OUT = ("qwen", "swift", "coder", "unsloth", "gyro", "nvfp4", "qwen36", "ornith", "qwen4-35b-a3b", "hy4-flash", "ling-3.2-air", "deepseek41", "qwen-image")


def load_module(name: str = "train_policy_under_test"):
    """A private copy of the module: its state (the policy it read, the hooks it applied) is not the session's strata_control.train_policy."""
    spec = importlib.util.spec_from_file_location(name, MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wolf() -> dict:
    return json.loads(WOLF_POLICY.read_text(encoding="utf-8"))


def wolf_without_drafter(keep: tuple = ()) -> dict:
    """The Wolf policy with the drafter's two repositories taken out of Inkling-2-Mini's "repos" (all but those in `keep`): the one change that
    turns the drafter off. It stops when the Wolf file does not list both, so that the tests of the other direction cannot pass on a policy that
    never had them."""
    data = wolf()
    family = next(f for f in data["families"] if f["id"] == INKLING)
    missing = [repo for repo in DRAFTER_REPOS if repo not in family["repos"]]
    assert not missing, f"wolf.policy.json does not list {missing} under {INKLING}"
    family["repos"] = [repo for repo in family["repos"] if repo not in DRAFTER_REPOS or repo in keep]
    return data


def hf(repo: str, name: str = "model.gguf", revision: str = "main") -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{name}"


class PolicyCase(unittest.TestCase):
    """Each test gets a private copy of the module, reading a policy file in a temp folder: the Wolf file, unless `policy` says otherwise
    (None: no file at all)."""
    policy: object = "wolf"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.tp = load_module()
        self.tp.POLICY_FILE = self.tmp / self.tp.POLICY_NAME
        if self.policy == "wolf":
            shutil.copyfile(WOLF_POLICY, self.tp.POLICY_FILE)
        elif self.policy is not None:
            self.use(self.policy)

    def use(self, data) -> None:
        """Put this policy in place (a dict, or the file's text as it is) and have the module read it again."""
        self.tp.POLICY_FILE.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        self.tp.reset()


# ============================================================================================================ 1. no policy
class NoPolicy(PolicyCase):
    policy = None

    def test_every_question_is_answered_as_if_the_module_were_not_there(self):
        tp = self.tp
        self.assertIsNone(tp.load())
        self.assertFalse(tp.active())
        self.assertIsNone(tp.name())
        self.assertIsNone(tp.title())
        self.assertEqual(tp.families(), ())
        self.assertEqual(tp.recommend_order(), ())
        self.assertIsNone(tp.family(INKLING))
        for fam in (*LEFT_OUT, INKLING, NEMOCHONK, "a-family-of-next-year", None):
            self.assertTrue(tp.allowed_family(fam), fam)
            self.assertFalse(tp.family_refused(fam), fam)
            self.assertFalse(tp.name_refused(fam), fam)
            self.assertFalse(tp.name_refused("Q2_0", fam), fam)
        for cfg in ({"exe": "/opt/strata/engine/strata"}, {"arch": "hy4"}, {"arch": "inkling2_loop", "family": "qwen"}, {"arch": "inkling2_loop", "images": {"model": "qwen-image"}}, None):
            self.assertIsNone(tp.config_refusal(cfg), cfg)
            self.assertIsNone(tp.scripted_refusal(cfg), cfg)
        for url in (hf("Qwen/Qwen3.8-Flash-Next"), "https://www.modelscope.cn/models/a/b/resolve/master/f",
                    "https://github.com/Niko1221/Strata/releases/download/v0.2.16/qwen3.8-flash-next-dflash2.strata1.q4_0-sel.pack"):
            self.assertIsNone(tp.url_reason(url), url)
            self.assertTrue(tp.url_allowed(url), url)
            self.assertIsNone(tp.check_url(url), url)       # (it would raise)
        self.assertEqual(tp.not_offered("Qwen"), "")
        self.assertTrue(tp.inkling_drafter_allowed())
        self.assertEqual(tp.net_log(), [])

    def test_every_hook_leaves_its_module_alone(self):
        def upstream():
            return "upstream"
        for site in self.tp.HOOK_SITES:
            table = {"qwen": {}, INKLING: {}}
            ns = {"__name__": "a_module", "main": upstream, "is_name": upstream, "build_opener": upstream, "find_target": upstream, "FAMILIES": table, "REFUSED": "upstream's words"}
            before = dict(ns)
            self.assertIsNone(self.tp.hook(site["hook"], ns))
            self.assertEqual(ns, before, site["hook"])
            self.assertTrue(all(ns[k] is before[k] for k in ns), site["hook"])
            self.assertEqual(sorted(table), [INKLING, "qwen"])
            self.assertIsNone(self.tp.hook(site["hook"], {}))       # with a policy an empty module is a HookError; without one nothing is even looked at
        self.assertEqual(self.tp.applied(), {})
        self.assertEqual(self.tp.pruned(), {})

    def test_a_hook_line_with_an_unknown_name_is_an_error_all_the_same(self):
        with self.assertRaises(self.tp.HookError):      # a typing mistake in a baked line must not pass as "no policy"
            self.tp.hook("retierd", {})
        with self.assertRaises(self.tp.HookError):
            self.tp.hook_line("retierd")

    def test_show_and_selftest_say_so(self):
        said: list = []
        self.assertEqual(self.tp.show(said.append), 0)
        self.assertIn("no train policy", said[0])
        self.assertEqual(self.tp.selftest("none", out=said.append), 0)
        self.assertEqual(self.tp.selftest(None, out=said.append), 0)
        self.assertEqual(self.tp.selftest("wolf", out=said.append), 1)          # the release gate: a Wolf build without its policy file does not pass
        self.assertIn("no policy file is here", said[-1])

    def test_the_tree_is_not_baked(self):
        """The tree stays upstream's: no policy file beside the module, no hook line in any file. (Both are written by the bake step into
        the build's checkout; committing them would turn every train's build into this one.)"""
        self.assertFalse((ROOT / "strata_control" / self.tp.POLICY_NAME).exists(), "terminal/strata_control/train_policy.json must not be committed")
        for site in self.tp.HOOK_SITES:
            text = self.tp.site_path(site, ROOT).read_text(encoding="utf-8")
            self.assertNotIn("_strata_train_policy", text, site["file"])


# ====================================================================================================== 2. the policy file
class PolicyFile(PolicyCase):
    def test_the_wolf_file(self):
        tp = self.tp
        self.assertTrue(tp.active())
        self.assertEqual((tp.name(), tp.title()), ("wolf", "Wolf"))
        self.assertEqual(tp.families(), (INKLING, NEMOCHONK))
        self.assertEqual(tp.recommend_order(), (INKLING, NEMOCHONK))
        self.assertEqual(tp.offer_words(), "Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA)")
        policy = tp.load()
        self.assertEqual(policy["start_excluded"], "refuse")
        self.assertEqual(policy["network"]["mode"], "enforce")
        self.assertEqual(sorted(policy["excluded"]), sorted(LEFT_OUT))
        # the family entries are the family modules' own constants: a run config and a download are told by them
        self.assertEqual(tp.family(INKLING)["arch"], (inkling_family.ARCH,))
        self.assertEqual(tp.family(INKLING)["programs"], (inkling_family.COMPONENT,))
        self.assertEqual(tp.family(INKLING)["shape"], inkling_family.SHAPE)
        self.assertEqual(tp.family(NEMOCHONK)["arch"], (nemochonk_family.ARCH,))
        self.assertEqual(tp.family(NEMOCHONK)["programs"], (nemochonk_family.COMPONENT, nemochonk_family.METAL_EXE))
        self.assertEqual(tp.family(NEMOCHONK)["shape"], nemochonk_family.SHAPE)
        self.assertEqual((INKLING, NEMOCHONK), (inkling_family.FAMILY, nemochonk_family.FAMILY))
        for repo in (inkling_family.STRATA_REPO, inkling_family.GSQ_REPO, inkling_family.UNSLOTH_REPO):
            self.assertIn(repo.lower(), tp.family(INKLING)["repos"])
        for repo in (nemochonk_family.HF_REPO, nemochonk_family.ORIGINAL_REPO):
            self.assertIn(repo.lower(), tp.family(NEMOCHONK)["repos"])
        for repo in DRAFTER_REPOS:                      # the model's DFlash 2 drafter: included (the owner's ruling, 2026-12-19)
            self.assertIn(repo.lower(), tp.family(INKLING)["repos"])
        self.assertEqual(set(DRAFTER_REPOS), {inkling_family.DFLASH2_REPO, "/".join(inkling_family.DFLASH2_URL.split("/")[3:5])})
        # and no other repository of those two owners: the list is exactly this (a Qwen, Hy4 or Ling repository of strata-engine or incoai is not the train's)
        listed = sorted(repo for fam in (INKLING, NEMOCHONK) for repo in tp.family(fam)["repos_as_written"])
        self.assertEqual(listed, sorted([inkling_family.STRATA_REPO, inkling_family.GSQ_REPO, inkling_family.UNSLOTH_REPO, "thinkingmachines/Inkling-2-Mini",
                                         *DRAFTER_REPOS, nemochonk_family.HF_REPO, nemochonk_family.ORIGINAL_REPO]))
        self.assertEqual([repo for repo in listed if repo.lower().startswith("incoai/")], ["incoai/Inkling-2-Mini-DFlash2"])
        self.assertEqual(wolf_without_drafter()["families"][0]["repos"], [repo for repo in wolf()["families"][0]["repos"] if repo not in DRAFTER_REPOS])

    def test_the_files_note_names_its_readers(self):
        self.assertIn("train_policy", wolf()["note"])

    def test_the_words_an_assistant_is_not_given(self):
        """ "not_named" is the list of the left-out models' names as people write them. It is about wording only: the texts an assistant is given are
        checked against it (the hook on tools/strata_mcp.py, the self-test). Nothing is allowed or refused by it."""
        tp = self.tp
        for text in ("Qwen3.8-Flash-Next (ISTA-DASLab)", "Hy4-Flash", "HY-4", "Ling-3.2-Air", "DeepSeek-V4.1-Flash", "Ornith 1.5", "Swift 1.5", "the Coder build", "qwen"):
            self.assertTrue(tp.names_left_out(text), text)
        for text in ("Inkling-2-Mini (Thinking Machines)", "NemoChonk-Nano-95B-A7B (Mistral AI)", tp.not_offered(), tp.sentences()["NOT_OFFERED"], "", None):
            self.assertEqual(tp.names_left_out(text), [], text)
        self.assertEqual(tp.names_left_out("a QWEN and a deepseek"), ["Qwen", "DeepSeek"])
        without = {k: v for k, v in wolf().items() if k != "not_named"}
        self.use(without)                               # the rules are the same without the list
        self.assertTrue(tp.family_refused("qwen"))
        self.assertEqual(tp.config_refusal({"arch": "qwen4"}), "train-arch")
        self.assertIsNotNone(tp.url_reason(hf("Qwen/Qwen3.8-Flash-Next")))
        self.use({**wolf(), "not_named": ["Inkling"], "excluded": []})                 # and no word of the list refuses anything
        self.assertFalse(tp.family_refused(INKLING))
        self.assertFalse(tp.name_refused("Inkling"))
        self.assertIsNone(tp.url_reason(hf(inkling_family.STRATA_REPO)))

    def test_every_family_of_this_tree_is_allowed_or_named_as_left_out(self):
        """A family that upstream adds in a later version is in neither list: this test then fails, and someone decides which list it belongs
        in. (The catalog hooks leave an unknown family out whatever this list says; the list is what `--family NAME` typed alone is refused by.)"""
        import setup
        if any(getattr(v, "__train_policy__", None) for v in vars(setup).values()):
            self.skipTest("this checkout is baked: setup.py's tables are already the train's")
        known = set(self.tp.families()) | set(self.tp.load()["excluded"])
        for key, table in vars(setup).items():
            if self.tp._FAMILY_TABLE.fullmatch(key) and isinstance(table, dict):
                self.assertEqual(sorted(set(table) - known), [], f"setup.py {key}: add each new family to wolf.policy.json, under \"families\" or under \"excluded\"")

    def test_a_missing_file_is_no_policy_and_reset_reads_again(self):
        self.tp.POLICY_FILE.unlink()
        self.tp.reset()
        self.assertFalse(self.tp.active())
        self.use(wolf())
        self.assertEqual(self.tp.name(), "wolf")
        self.tp.POLICY_FILE.unlink()
        self.assertEqual(self.tp.name(), "wolf")                               # read once per process
        self.tp.reset()
        self.assertIsNone(self.tp.name())

    def broken(self) -> dict:
        def changed(**keys):
            return {**wolf(), **keys}
        one = wolf()["families"][0]
        return {
            "an empty file": "",
            "half a file": WOLF_POLICY.read_text(encoding="utf-8")[:200],
            "not an object": "[]",
            "no train": changed(train=None),
            "a train in capitals": changed(train="Wolf"),
            "no families": changed(families=[]),
            "families that are not a list": changed(families={"inkling-2-mini": {}}),
            "a family with no id": changed(families=[{**one, "id": ""}]),
            "a family twice": changed(families=[one, one]),
            "a family no run config could be told by": changed(families=[{**one, "arch": [], "programs": []}]),
            "repos that are not names": changed(families=[{**one, "repos": "strata-engine/Inkling-2-Mini-Strata"}]),
            "a recommendation of another family": changed(recommend=["qwen"]),
            "an unknown start rule": changed(start_excluded="ask"),
            "an unknown network mode": changed(network={**wolf()["network"], "mode": "strict"}),
            "a network that is not an object": changed(network=[]),
            "a pattern that is not a regular expression": changed(network={**wolf()["network"], "release_assets": ["^strata-(control"]}),
            "a family that is allowed and left out": changed(excluded=["qwen", INKLING]),
            "an empty title": changed(title=" "),
            "words that are not a list": changed(not_named="Qwen"),
            "a word that is empty": changed(not_named=["Qwen", " "]),
        }

    def test_a_file_that_is_not_utf8_text_is_named_like_any_other_broken_file(self):
        """Bytes that are not UTF-8 raise a ValueError where the file is read: it has to come out as the policy's own error, with the file's name,
        at the first call and at every later one (not as a bare UnicodeDecodeError once and something else after)."""
        tp = self.tp
        for raw in (b"\xff\xfe{}", b'{"train": "wolf", "title": "W\xe9lf"}', WOLF_POLICY.read_bytes()[:400] + b"\x80\x81"):
            with self.subTest(raw[:12]):
                tp.POLICY_FILE.write_bytes(raw)
                tp.reset()
                for _twice in (1, 2):
                    with self.assertRaises(tp.PolicyError) as stop:
                        tp.load()
                    self.assertIn(str(tp.POLICY_FILE), str(stop.exception))
                    self.assertIn("it is not UTF-8 text", str(stop.exception))
                with self.assertRaises(SystemExit) as end:
                    tp.hook("retired", {})
                self.assertIn("it is not UTF-8 text", str(end.exception.code))
                said: list = []
                self.assertEqual(tp.selftest("wolf", out=said.append), 2)
                self.assertEqual(tp.main(["--show"]), 2)

    def test_a_file_that_cannot_be_used_stops_every_call(self):
        """Fail closed: a damaged policy must not turn a Wolf Terminal into one that offers everything. Only a missing file is "no policy"."""
        tp = self.tp
        for what, data in self.broken().items():
            with self.subTest(what):
                self.use(data)
                for _twice in (1, 2):
                    with self.assertRaises(tp.PolicyError) as stop:
                        tp.load()
                    self.assertIn(str(tp.POLICY_FILE), str(stop.exception))
                for call in (tp.active, tp.name, tp.families, lambda: tp.allowed_family(INKLING), lambda: tp.family_refused("qwen"), lambda: tp.name_refused("qwen"),
                             lambda: tp.config_refusal({"arch": "inkling2_loop"}), lambda: tp.url_reason(hf(inkling_family.STRATA_REPO)), lambda: tp.check_url("https://example.com/"),
                             lambda: tp.names_left_out("Qwen"), tp.inkling_drafter_allowed, tp.show):
                    with self.assertRaises(tp.PolicyError):
                        call()
                # a hooked module that is being loaded ENDS THE PROGRAM, with the sentence alone: an `except Exception` around an import cannot swallow that
                for hook_name in ("retired", "netpolicy", "setup"):
                    with self.assertRaises(SystemExit) as end:
                        tp.hook(hook_name, {})
                    self.assertNotIsInstance(end.exception, Exception)
                    self.assertTrue(str(end.exception.code).startswith("strata: The release policy of this Strata ("), end.exception.code)
                    self.assertIn(str(tp.POLICY_FILE), str(end.exception.code))
                    self.assertIn("cannot be used", str(end.exception.code))
                said: list = []
                self.assertEqual(tp.selftest("wolf", out=said.append), 2)
                self.assertEqual(tp.selftest("none", out=said.append), 2)       # not "no policy" either
                self.assertTrue(said[0].startswith("FAIL"))

    def test_a_file_that_cannot_be_read_stops_every_call(self):
        self.tp.POLICY_FILE.unlink()
        self.tp.POLICY_FILE.mkdir()                     # something is there under the policy's name, and it is not a readable file
        self.tp.reset()
        with self.assertRaises(self.tp.PolicyError):
            self.tp.active()
        with self.assertRaises(SystemExit) as end:
            self.tp.hook("setup", {})
        self.assertIn("cannot be used", str(end.exception.code))

    def test_defaults_of_a_short_file(self):
        self.use({"train": "small", "families": [{"id": "one", "arch": ["one_arch"]}]})
        policy = self.tp.load()
        self.assertEqual((policy["title"], policy["recommend"], policy["start_excluded"], policy["network"]["mode"]), ("Small", ("one",), "refuse", "enforce"))
        self.assertEqual(self.tp.offer_words(), "one")
        self.assertEqual((policy["not_named"], self.tp.names_left_out("Qwen and Hy4")), ((), []))        # no list: no wording is checked
        self.assertEqual(self.tp.url_reason(hf("anyone/anything")), ("repo", "anyone/anything"))        # a family with no repositories downloads nothing

    def test_no_environment_variable_moves_or_lifts_the_policy(self):
        """A train's Terminal has one policy: the module reads no environment variable at all (it does not even import os)."""
        code = MODULE.read_text(encoding="utf-8").split('"""', 2)[2]
        for word in ("import os", "os.environ", "getenv"):
            self.assertNotIn(word, code)


class Names(PolicyCase):
    def test_a_family_id(self):
        for fam in LEFT_OUT + ("a-family-of-next-year", "QWEN"):
            self.assertTrue(self.tp.family_refused(fam), fam)
            self.assertFalse(self.tp.allowed_family(fam), fam)
        for fam in (INKLING, NEMOCHONK, " nemochonk "):
            self.assertFalse(self.tp.family_refused(fam), fam)
        for nothing in (None, "", "  ", 7):
            self.assertFalse(self.tp.family_refused(nothing), nothing)      # nothing named: nothing to refuse (the caller's default is its own matter)
            self.assertFalse(self.tp.allowed_family(nothing), nothing)

    def test_a_typed_or_saved_name(self):
        tp = self.tp
        for word in LEFT_OUT + ("Qwen", " HY4-FLASH "):
            self.assertTrue(tp.name_refused(word), word)
        # a size name alone is not refused here: many are shared, and the catalog (only the train's families) answers it
        for word in (INKLING, NEMOCHONK, "SQ-15", "UD-Q4_K_XL", "Ultra", "Compact", "Q2_0", "Balanced", "", None):
            self.assertFalse(tp.name_refused(word), word)
        # with the family the request names, the family decides, whatever the size is called
        self.assertTrue(tp.name_refused("UD-Q4_K_XL", "unsloth"))
        self.assertFalse(tp.name_refused("UD-Q4_K_XL", INKLING))
        self.assertTrue(tp.name_refused("Ultra", "qwen4-35b-a3b"))
        self.assertFalse(tp.name_refused("Ultra", NEMOCHONK))
        self.assertTrue(tp.name_refused("SQ-15", "a-family-of-next-year"))
        self.assertFalse(tp.name_refused("qwen", INKLING))

    def test_the_words_name_the_train_and_no_other_model(self):
        tp = self.tp
        words = tp.sentences()
        self.assertEqual(sorted(words), sorted(["REFUSED", "NEXT", "ROW", "ROW_FILES", "NOT_OFFERED", "OWN_FILES", "OWN_FILES_NOSIZE", "SERVER", "LEFT_AS_IS"]))
        filled = [words["REFUSED"].format(name="X"), words["NEXT"], words["ROW"], words["ROW_FILES"].format(size="1 GB", folder="/m"), words["NOT_OFFERED"],
                  words["OWN_FILES"].format(size="1 GB", folder="/m"), words["OWN_FILES_NOSIZE"].format(folder="/m"), words["SERVER"].format(why="w"), words["LEFT_AS_IS"].format(name="X")]
        for text in filled + [tp.not_offered("The model family qwen"), tp.refusal_sentence("u", ("repo", "a/b"))]:
            self.assertNotIn("{", text)
            for other in ("Qwen", "DeepSeek", "Hy4", "Ling"):
                self.assertNotIn(other, text.replace("The model family qwen", ""))
        for key in ("REFUSED", "ROW", "ROW_FILES", "NOT_OFFERED", "OWN_FILES", "OWN_FILES_NOSIZE", "SERVER", "LEFT_AS_IS"):
            self.assertIn("Wolf", words[key], key)
        self.assertIn("Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA)", tp.not_offered())

    def test_the_words_take_the_same_blanks_as_upstreams(self):
        from strata_control import retired
        if getattr(retired.is_name, "__train_policy__", None):
            self.skipTest("this checkout is baked: retired.py already holds the train's words")
        import string
        for key, text in self.tp.sentences().items():
            mine = sorted(f for _t, f, _s, _c in string.Formatter().parse(text) if f)
            theirs = sorted(f for _t, f, _s, _c in string.Formatter().parse(getattr(retired, key)) if f)
            self.assertEqual(mine, theirs, key)


class RunConfigs(PolicyCase):
    ALLOWED = (
        (INKLING, {"arch": "inkling2_loop"}),
        (INKLING, {"exe": "component:strata-inkling"}),
        (INKLING, {"exe": "/home/u/strata/engine/strata-inkling"}),
        (INKLING, {"exe": "C:\\Users\\u\\Strata\\engine\\strata-inkling.exe", "model_name": "inkling-2-mini-sq-15"}),
        (INKLING, {"arch": "inkling2_loop", "exe": "component:strata-inkling", "family": INKLING, "args": ["--native", "/m/Inkling-2-Mini-SQ-15.strata"]}),
        (NEMOCHONK, {"arch": "nemochonk"}),
        (NEMOCHONK, {"exe": "component:strata-nemochonk"}),
        (NEMOCHONK, {"exe": "/Applications/Strata/engine/strata-nemochonk-metal"}),
        (NEMOCHONK, {"arch": "nemochonk", "exe": "/opt/strata/engine/strata-nemochonk", "family": NEMOCHONK}),
    )
    REFUSED = (
        ("train-engine", {"exe": "/opt/strata/engine/strata", "model_name": "qwen3.8-flash-next-q2_0"}),       # Qwen in every packaging runs on the main engine: no arch
        ("train-engine", {"exe": "C:\\Strata\\engine\\strata.exe", "args": ["--pack", "D:\\models\\q2_0.pack"]}),
        ("train-engine", {"exe": "component:strata-hy4"}),
        ("train-engine", {"exe": "/opt/strata/engine/strata-ling32"}),
        ("train-engine", {"exe": "/opt/strata/engine/strata-q4-lite"}),
        ("train-engine", {"exe": "/usr/local/bin/llama-server"}),                                              # no arch, and not one of the train's programs
        ("train-arch", {"arch": "hy4_flash", "exe": "component:strata-hy4"}),
        ("train-arch", {"arch": "qwen4"}),
        ("train-arch", {"arch": "ling32", "exe": "/home/u/build/my-engine"}),
        ("train-engine", {"arch": "inkling2_loop", "exe": "/opt/strata/engine/strata"}),                        # an allowed arch does not carry another model's engine
        ("train-engine", {"arch": "nemochonk", "exe": "component:strata-hy4"}),
        ("train-family", {"arch": "inkling2_loop", "exe": "component:strata-inkling", "family": "qwen"}),
        ("train-engine", {"exe": "/x/my-strata-inkling"}),                                                      # a program is told by how its name STARTS, as the server tells it
        ("train-engine", {"exe": "xstrata-nemochonk"}),
        ("train-engine", {"exe": "/opt/not-component:strata-inkling"}),
        ("train-family", {"family": "hy4-flash", "args": ["--native", "/m/Hy4-Flash.strata"]}),                 # no engine named: the family the config carries decides
        ("train-family", {"arch": "nemochonk", "family": "qwen4-35b-a3b"}),
    )
    INKLING_CFG = {"arch": "inkling2_loop", "exe": "component:strata-inkling", "family": INKLING, "args": ["--native", "/m/Inkling-2-Mini-SQ-15.strata"]}
    #: sections of a run config that start another program or another model beside the engine: (the reason, the section)
    SECTIONS = (
        ("train-images", {"images": {"exe": "/opt/strata/engine/strata-image", "model": "/m/qwen-image/Qwen-Image-2.1-Turbo-Q4_K_M.gguf"}}),
        ("train-images", {"images": {"anything": 1}}),
        ("train-engine", {"split_fallback": {"exe": "/opt/strata/engine/strata", "args": ["--pack", "/m/q2_0.pack"]}}),
        ("train-engine", {"split_fallback": {"exe": "component:strata-hy4"}}),
        ("train-engine", {"split_fallback": {"exe": "C:\\Strata\\engine\\strata-q4-lite.exe"}}),
        ("train-reader", {"vision": {"exe": "/opt/strata/engine/strata-vision", "mmproj": "/m/mmproj.gguf"}}),
        ("train-reader", {"vision": {"exe": "component:strata-mmproj"}}),
    )
    SECTIONS_ALLOWED = (
        {"images": {}}, {"images": None}, {"images": "off"},
        {"split_fallback": {"exe": "component:strata-inkling", "args": ["--split"]}}, {"split_fallback": {"exe": "/opt/strata/engine/strata-inkling"}},
        {"split_fallback": {"exe": "/home/u/build/my-engine"}}, {"split_fallback": {}}, {"split_fallback": None}, {"split_fallback": {"exe": ""}},
        {"vision": {"exe": "component:strata-inkling"}}, {"vision": {"mmproj": "/m/mmproj.gguf"}}, {"vision": {"exe": "/home/u/build/my-reader"}}, {"vision": None},
    )

    def test_the_trains_configs_start(self):
        for fam, cfg in self.ALLOWED:
            self.assertIsNone(self.tp.config_refusal(cfg), cfg)
            self.assertEqual(self.tp.config_family(cfg), fam, cfg)

    def test_another_models_config_does_not(self):
        for why, cfg in self.REFUSED:
            self.assertEqual(self.tp.config_refusal(cfg), why, cfg)
            self.assertIn(why, self.tp.WHY)

    def test_every_section_that_starts_a_program_or_a_model_is_judged(self):
        """An Inkling config is not allowed whole because its arch is: the engine the server falls back to, the picture reader and an image
        generation section each start something, and each has to be the train's too."""
        tp = self.tp
        for why, section in self.SECTIONS:
            self.assertEqual(tp.config_refusal({**self.INKLING_CFG, **section}), why, section)
            self.assertIn(why, tp.WHY)
            self.assertNotIn("{", tp.server_line(why))
            self.assertEqual(tp.names_left_out(tp.server_line(why)), [], why)
        for section in self.SECTIONS_ALLOWED:
            self.assertIsNone(tp.config_refusal({**self.INKLING_CFG, **section}), section)
        self.assertEqual(tp.config_refusal({"arch": "qwen4", "images": {"x": 1}}), "train-arch")       # the first reason found is the engine's

    def test_on_the_scripted_engine_the_engine_is_not_judged_and_image_generation_is(self):
        """serve/server.py sets image generation up for every engine, the scripted one too (--engine mock): with the picture model's files on the disk
        a request would run it. So the one config a server on the scripted engine is let through with is still judged for that section."""
        tp = self.tp
        qwen = self.REFUSED[0][1]
        for cfg in (qwen, self.INKLING_CFG, *({**self.INKLING_CFG, **section} for _why, section in self.SECTIONS[2:]),
                    *({**self.INKLING_CFG, **section} for section in self.SECTIONS_ALLOWED), {}, None, "strata-q2_0.json"):
            self.assertIsNone(tp.scripted_refusal(cfg), cfg)                    # the engine, the fallback engine and the picture reader are started for --engine strata only
        for why, section in self.SECTIONS[:2]:
            for base in (self.INKLING_CFG, qwen, {}):
                self.assertEqual((why, tp.scripted_refusal({**base, **section})), ("train-images", "train-images"), (base, section))
        # while a server on the scripted engine serves a config, the hook "server" notes its arch and exe: the engine is let through, the section is not
        served = {**qwen, **self.SECTIONS[0][1]}
        tp._scripted.append(tp._arch_exe(qwen))
        try:
            self.assertIsNone(tp.config_refusal(qwen))
            self.assertEqual(tp.config_refusal(served), "train-images")
            self.assertEqual(tp.config_refusal({**self.INKLING_CFG, **self.SECTIONS[0][1]}), "train-images")
        finally:
            tp._scripted.clear()
        self.assertEqual(tp.config_refusal(served), "train-engine")
        self.use({**wolf(), "start_excluded": "allow"})
        self.assertIsNone(tp.scripted_refusal(served))

    def test_a_config_file_is_judged_by_upstreams_reason_first_then_the_trains(self):
        tp = self.tp
        files = {}
        for name, cfg in (("inkling", self.INKLING_CFG), ("images", {**self.INKLING_CFG, **self.SECTIONS[0][1]}), ("qwen", self.REFUSED[0][1]),
                          ("deepseek", {"arch": "deepseek_v41", "exe": "component:strata-dsv41"})):
            files[name] = self.tmp / f"strata-{name}.json"
            files[name].write_text("\ufeff" + json.dumps(cfg), encoding="utf-8")
        self.assertIsNone(tp.config_file_refusal(files["inkling"]))
        self.assertEqual(tp.config_file_refusal(files["images"]), "train-images")
        self.assertEqual(tp.config_file_refusal(files["qwen"]), "train-engine")
        self.assertEqual(tp.config_file_refusal(files["deepseek"]), "arch")            # upstream's own reason for the model it retired
        self.assertIsNone(tp.config_file_refusal(self.tmp / "missing.json"))
        (self.tmp / "half.json").write_text("{", encoding="utf-8")
        self.assertIsNone(tp.config_file_refusal(self.tmp / "half.json"))

    def test_the_servers_line_has_words_for_every_reason(self):
        """Upstream's reason "name" is worded "DeepSeek model name"; under a policy the same check refuses the train's left-out names, so the line
        must not blame DeepSeek for a Qwen config."""
        tp = self.tp
        for why in (*tp.WHY, "arch", "exe", "name"):
            line = tp.server_line(why)
            self.assertTrue(line.startswith("[strata] this config runs a model that the Wolf release of Strata does not run ("), line)
            self.assertIn("so the server stops here", line)
        self.assertEqual(tp.names_left_out(tp.server_line("name")), [])
        self.assertIn("its model name is not one of this release's", tp.server_line("name"))

    def test_it_tells_the_engines_as_the_server_does(self):
        """serve/inkling_kind.py and serve/nemochonk_kind.py decide which engine a config starts: the policy has to read a config the same way."""
        for _fam, cfg in self.ALLOWED + tuple((None, c) for _w, c in self.REFUSED):
            self.assertEqual(self.tp.config_family(cfg) == INKLING, inkling_kind.is_inkling(cfg), cfg)
            self.assertEqual(self.tp.config_family(cfg) == NEMOCHONK, nemochonk_kind.is_nemochonk(cfg), cfg)

    def test_a_config_that_names_no_engine_is_not_a_model(self):
        for cfg in ({}, {"remote_url": "http://127.0.0.1:8081"}, {"model_name": "anything", "port": 8080}):
            self.assertIsNone(self.tp.config_refusal(cfg), cfg)
            self.assertIsNone(self.tp.config_family(cfg), cfg)
        for not_a_config in (None, "strata-q2_0.json", 7, []):
            self.assertIsNone(self.tp.config_refusal(not_a_config))

    def test_an_engine_of_the_persons_own_with_an_allowed_arch(self):
        self.assertIsNone(self.tp.config_refusal({"arch": "nemochonk", "exe": "/home/u/build/ncx-dev"}))

    def test_start_excluded_allow_lets_what_is_installed_start(self):
        self.use({**wolf(), "start_excluded": "allow"})
        for _why, cfg in self.REFUSED + tuple((w, {**self.INKLING_CFG, **s}) for w, s in self.SECTIONS):
            self.assertIsNone(self.tp.config_refusal(cfg), cfg)
        self.assertTrue(self.tp.family_refused("qwen"))                        # still not offered, set up or downloaded
        self.assertIsNotNone(self.tp.url_reason(hf("Qwen/Qwen3.8-Flash-Next")))


class FakeWeb(urllib.request.BaseHandler):
    """Stands in for the network at the end of an opener: it answers every http(s) request itself, so nothing is sent. An address with
    `redirect-to=` in it is answered with a 302 to what follows that word."""
    handler_order = 100                                 # before urllib's own HTTP(S) handlers (500)

    def __init__(self):
        self.asked: list = []

    def _answer(self, req):
        url = req.full_url
        self.asked.append(url)
        if "redirect-to=" in url:
            answer = urllib.response.addinfourl(io.BytesIO(b""), email.message_from_string(f"Location: {url.split('redirect-to=', 1)[1]}\n\n"), url, 302)
            answer.msg = "Found"
            return answer
        answer = urllib.response.addinfourl(io.BytesIO(b"body"), email.message_from_string("Content-Length: 4\n\n"), url, 200)
        answer.msg = "OK"
        return answer

    http_open = https_open = _answer


class Addresses(PolicyCase):
    #: addresses upstream v0.2.35 fetches other models from (setup.py, strata_control/*.py, data/*-sources.json), and why Wolf refuses each
    OTHERS = (
        ("repo", hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "Qwen3.8-Flash-Next-Q2_0-00001-of-00003.gguf", "ed59f92082b1e93c0e96d60a8b11aab089b52f09")),
        ("repo", hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF")),
        ("repo", hf("ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF")),
        ("repo", hf("unsloth/Qwen3.8-Flash-Next-GGUF")),                       # the same maker as one of Inkling's sources: the repository decides, not the maker
        ("repo", hf("agentionai/Qwen3.8-Flash-Next-Gyro-GGUF")),
        ("repo", hf("nvidia/Qwen3.8-Flash-Next-NVFP4")),
        ("repo", hf("Qwen/Qwen3.8-Flash-Next", "tokenizer.json")),
        ("repo", hf("Qwen/Qwen3.6-35B-A3B", "tokenizer.json")),
        ("repo", hf("unsloth/Qwen3.6-35B-A3B-MTP-GGUF")),
        ("repo", hf("strata-engine/Qwen4-35B-A3B-Strata", "Qwen4-35B-A3B-Ultra.strata")),
        ("repo", hf("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF")),
        ("repo", hf("unsloth/Qwen4-35B-A3B-GGUF")),
        ("repo", hf("Qwen/Qwen4-35B-A3B", "tokenizer.json")),
        ("repo", hf("Qwen/Qwen-Image-2.1-Turbo")),
        ("repo", hf("unsloth/Qwen-Image-2.1-Turbo-GGUF")),
        ("repo", hf("strata-engine/Hy4-Flash-Strata", "Hy4-Flash.strata")),
        ("repo", hf("AngelSlim/Hy4-flash-GGUF")),
        ("repo", hf("tencent/Hy4-flash", "tokenizer.json")),
        ("repo", hf("strata-engine/Ling-3.2-Air-Strata")),
        ("repo", hf("ornith-ai/Ornith-1.5-35B-A3B-GGUF")),                      # excluded: Ornith is derived from Qwen
        ("repo", hf("incoai/Qwen3.8-Flash-Next-DFlash2", "model.safetensors")),  # the same maker as Inkling's drafter, which is fetched: the repository decides, not the maker
        ("repo", hf("nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF")),
        ("repo", hf("RadixArk/Qwen4-35B-A3B-Dflash2", "model.safetensors")),
        ("repo", hf("incoai/Inkling-2-Mini-DFlash2-GGUF")),                     # a name that only starts like one of the train's
        ("repo", hf("strata-engine/Inkling-2-Mini-DFlash2-Qwen")),
        ("repo", "https://huggingface.co/api/models/Qwen/Qwen3.8-Flash-Next"),
        ("repo", "https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main"),
        ("repo", "https://hf-mirror.com/Qwen/Qwen3.8-Flash-Next/resolve/main/tokenizer.json"),                  # an HF_ENDPOINT mirror has the same paths
        ("repo", "https://HuggingFace.co/QWEN/qwen3.8-flash-next/resolve/main/tokenizer.json"),
        ("repo", "http://mirror.example:8080/hf/Qwen/Qwen4-35B-A3B/blob/main/model.safetensors"),
        ("host", "https://www.modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master/Qwen4-35B-A3B-Ultra.strata"),
        ("host", "https://www.modelscope.ai/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master/Qwen4-35B-A3B-Ultra.strata"),
        ("host", "https://modelscope.cn/api/v1/models/Qwen/Qwen4-35B-A3B/repo?FilePath=model.safetensors"),
        ("host", "https://cdn-lfs.modelscope.cn/anything"),                    # a host under a denied one
        ("host", "https://www.modelscope.cn/"),
        ("release", "https://github.com/Niko1221/Strata/releases/download/v0.2.16/qwen3.8-flash-next-dflash2.strata1.q4_0-bf16sel.pack"),     # weights are release files too
        ("release", "https://github.com/Niko1221/Strata/releases/download/v0.2.35/strata-engine-0.1.85-linux-x86_64-cuda-cuda12.tar.gz"),   # the main engine runs Qwen
        ("release", "https://github.com/Niko1221/Strata/releases/download/v0.2.35/strata-hy4-0.1.85-linux-x86_64-cuda-cuda12.tar.gz"),
        ("release", "https://github.com/Niko1221/Strata/releases/download/v0.2.35/strata-ling32-0.1.85-windows-x86_64-sycl.tar.gz"),
        ("release", "https://github.com/Niko1221/Strata/releases/download/v0.2.35/strata-q4-lite-0.1.85-linux-x86_64-cuda-cuda12.tar.gz"),
        ("release", "https://github.com/Niko1221/Strata/releases/download/v0.2.34/strata-dsv41-0.1.84-macos-arm64-metal.tar.gz"),
        ("release", "https://github.com/kingdonb/Strata/releases/latest/download/strata-engine-0.1.85-linux-x86_64-cuda-cuda12.tar.gz"),
        ("release", "https://github.com/someone-else/Strata/releases/download/v1/strata-inkling-0.1.83-linux-x86_64-cuda-cuda12.tar.gz"),   # the right name from another repository
        ("repo", "https://evillocalhost/Qwen/Qwen3/resolve/main/x.bin"),        # a host whose name only ENDS like this computer's
        ("repo", "http://notlocalhost/Qwen/Qwen3/resolve/main/x"),
        ("repo", "https://localhost.example.com/Qwen/Qwen3/resolve/main/x"),
        ("repo", "https://huggingface.co/Qwen%2FQwen3.6-35B-A3B/resolve/main/tokenizer.json"),                 # %2F is a "/" to the server
        ("repo", "https://huggingface.co/Qwen/Qwen3.6-35B-A3B%2Fresolve%2Fmain%2Ftokenizer.json"),
        ("repo", "https://huggingface.co/api/models/Qwen%2fQwen4-35B-A3B"),
        # a path with "." or ".." in it could name one repository and fetch from another: refused as it is
        ("address", "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/../../Qwen/Qwen3.6-35B-A3B/resolve/main/model.safetensors"),
        ("address", "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/resolve/main/../../../../Qwen/Qwen4-35B-A3B/resolve/main/x"),
        ("address", "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/%2e%2e/%2E%2E/Qwen/Qwen3.6-35B-A3B/resolve/main/model.safetensors"),
        ("address", "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/resolve/main/./x.strata"),
        ("address", "https://github.com/kingdonb/Strata/releases/download/x/../../../../Niko1221/Strata/releases/download/v0.2.35/strata-feed.json"),
    )
    #: the two addresses Inkling-2-Mini's DFlash 2 drafter is fetched from (upstream v0.2.35's pins): upstream's re-quantised copy first, then the original.
    #: A Wolf Terminal fetches them; with the two repositories taken out of the policy both are refused
    DRAFTER = (
        hf("strata-engine/Inkling-2-Mini-DFlash2", "Inkling-2-Mini-DFlash2-mix.safetensors", "04ecd36faef74e696f0a7b6b3c119264442a6234"),
        hf("incoai/Inkling-2-Mini-DFlash2", "model.safetensors", "4f9088ea66c21f2b99ed657d1941c306b03e84d2"),
    )
    #: what a Wolf Terminal does fetch besides weights, and what is not a fetch of weights at all
    PASS = (
        "https://github.com/kingdonb/Strata/releases/download/wolf/strata-feed.json",
        "https://github.com/kingdonb/Strata/releases/download/wolf/strata-feed.json.sig",
        "https://github.com/kingdonb/Strata/releases/download/wolf/strata-feed-wolf.json",
        "https://github.com/kingdonb/Strata/releases/download/wolf/install-manifest.txt",
        "https://github.com/kingdonb/Strata/releases/latest/download/install.sh",
        "https://github.com/kingdonb/Strata/releases/latest/download/install.ps1",
        "https://github.com/kingdonb/Strata/releases/download/v0.2.35-wolf.1/strata-control-0.1.585-linux-x86_64.tar.gz",
        "https://github.com/kingdonb/Strata/releases/download/v0.2.35-wolf.1/strata-terminal-0.2.35-macos-arm64.tar.gz",
        "https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-inkling-0.1.83-linux-x86_64-cuda-cuda12.tar.gz",
        "https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-inkling-0.1.83-macos-arm64-metal.tar.gz",
        "https://github.com/Niko1221/Strata/releases/download/v0.2.35/strata-nemochonk-0.1.85-windows-x86_64-cuda-cuda12.tar.gz",
        "https://github.com/Niko1221/Strata/releases/download/v0.2.35/strata-nemochonk-0.1.85-macos-arm64-metal.tar.gz",
        "https://github.com/kingdonb/Strata",                                   # a page, not a release file
        "https://github.com/kingdonb/Strata/blob/main/docs/FORK.md",
        "https://api.github.com/repos/kingdonb/Strata/releases/latest",
        "https://huggingface.co/",
        "https://example.com/picture.png",                                      # a picture a chat names
        "http://127.0.0.1:8080/v1/models", "http://localhost:11434/api/tags", "http://[::1]:8080/health",
        "http://127.0.0.1:9000/Qwen/Qwen3.8-Flash-Next/resolve/main/model.gguf",      # this computer's own addresses: a mirror the person runs
        "http://mirror.localhost:9000/Qwen/Qwen3.8-Flash-Next/resolve/main/model.gguf",
        "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/resolve/main/a..b.strata",          # two dots inside a name are a name
        "https://huggingface.co/strata-engine%2FInkling-2-Mini-Strata/resolve/main/x.strata",
        "file:///home/u/models/Qwen/x/resolve/main/model.gguf",
        "",
    )

    def inkling_urls(self, name: str) -> list:
        return [u for source in inkling_family.sources_for(name, env={}) for u in inkling_family.urls_for(name, source)]

    def test_every_address_inkling_2_mini_is_fetched_from_passes(self):
        names = set(inkling_family.ALL_FILES) | set(inkling_family.TOKENIZER_FILES) | set(inkling_family.UNSLOTH_GGUF_FILES) | set(inkling_family.DRAFTER_FILES)
        names |= {inkling_family.GSQ_IQ3S_FILE, inkling_family.GSQ_MMPROJ_FILE, inkling_family.MTP_FILE, *inkling_family.VISION_FILES}
        for build in (*inkling_family.BUILD_ABOUT, *inkling_family.LEGACY_BUILD_ABOUT):
            names |= set(inkling_family.files_of(build, True))
        names.discard(inkling_family.DFLASH2_FILE)                              # the drafter has two repositories of its own: the next test
        urls = [u for name in sorted(names) for u in self.inkling_urls(name)]
        self.assertGreaterEqual(len(urls), 20)
        self.assertEqual({"/".join(u.split("/")[3:5]) for u in urls},
                         {inkling_family.STRATA_REPO, inkling_family.GSQ_REPO, inkling_family.UNSLOTH_REPO, "thinkingmachines/Inkling-2-Mini"})
        for url in urls:
            self.assertIsNone(self.tp.url_reason(url), url)
            self.assertIsNone(self.tp.check_url(url), url)
        for build in inkling_family.BUILD_ABOUT:                                # and each offered build's own files, one by one
            for name in inkling_family.files_of(build, True):
                self.assertTrue(all(self.tp.url_allowed(u) for u in self.inkling_urls(name)), (build, name))

    def test_inklings_drafter_is_fetched_while_the_policy_lists_where_it_comes_from_and_only_then(self):
        urls = self.inkling_urls(inkling_family.DFLASH2_FILE)
        self.assertEqual(urls, list(self.DRAFTER))                              # upstream's own copy first, then the original
        self.assertEqual(sorted("/".join(u.split("/")[3:5]) for u in urls), sorted(DRAFTER_REPOS))
        # the Wolf policy as it is: both addresses pass, and the drafter is the train's
        for url in urls:
            self.assertIsNone(self.tp.url_reason(url), url)
            self.assertIsNone(self.tp.check_url(url), url)
        self.assertTrue(self.tp.drafter_fetch_allowed(urls))
        # ... and nothing else of those two owners does: a repository is the train's by its whole name
        for repo in ("incoai/Qwen3.8-Flash-Next-DFlash2", "incoai/Another-Model-DFlash2", "incoai/Inkling-2-Mini", "strata-engine/Qwen4-35B-A3B-Strata",
                     "strata-engine/Hy4-Flash-Strata", "strata-engine/Ling-3.2-Air-Strata", "strata-engine/Qwen3.8-Flash-Next-DFlash2"):
            self.assertEqual(self.tp.url_reason(hf(repo, "model.safetensors")), ("repo", repo.lower()), repo)
            self.assertFalse(self.tp.drafter_fetch_allowed([hf(repo, "model.safetensors")]), repo)
        with mock.patch.dict(os.environ):
            os.environ.pop(inkling_family.DFLASH2_SOURCE_ENV, None)
            self.assertTrue(self.tp.inkling_drafter_allowed())
            self.assertTrue(self.tp.inkling_drafter_allowed(inkling_family))
            # the switch is the policy's data: with the two repositories taken out, the same code leaves the drafter out
            self.use(wolf_without_drafter())
            for url in urls:
                self.assertEqual(self.tp.url_reason(url)[0], "repo", url)
                with self.assertRaises(self.tp._refusal_type()):
                    self.tp.check_url(url)
            self.assertFalse(self.tp.drafter_fetch_allowed(urls))
            self.assertFalse(self.tp.inkling_drafter_allowed())
            self.assertFalse(self.tp.inkling_drafter_allowed(inkling_family))
            self.use(wolf_without_drafter(keep=(DRAFTER_REPOS[0],)))            # one of the two is enough: setup tries its sources in order
            self.assertTrue(self.tp.inkling_drafter_allowed())
            self.assertEqual([self.tp.url_allowed(u) for u in urls], [True, False])
            self.use(wolf())                                                    # and back: the Wolf file again
            self.assertTrue(self.tp.inkling_drafter_allowed())
            self.assertTrue(all(self.tp.url_allowed(u) for u in urls))
        self.assertFalse(self.tp.drafter_fetch_allowed([]))
        self.assertFalse(self.tp.drafter_fetch_allowed(None))

    def test_nemochonk_comes_from_hugging_face_and_never_from_modelscope(self):
        seen: dict = {}
        for name in (*nemochonk_family.FILES, *nemochonk_family.TOKENIZER_FILES):
            for source in nemochonk_family.sources(env={}):
                for url in nemochonk_family.urls_for(name, source):
                    seen.setdefault(url.split("/")[2], []).append(self.tp.url_reason(url))
        self.assertEqual(set(seen["huggingface.co"]), {None})
        self.assertEqual(len(seen["huggingface.co"]), len(nemochonk_family.FILES) + len(nemochonk_family.TOKENIZER_FILES))
        for host in sorted(set(seen) - {"huggingface.co"}):                    # upstream's two fallback mirrors (the Wolf package also takes them out of the sources file)
            self.assertIn("modelscope", host)
            self.assertEqual(set(seen[host]), {("host", host)})
        self.assertIsNone(self.tp.url_reason(hf(nemochonk_family.ORIGINAL_REPO, "params.json")))
        self.assertIsNone(self.tp.url_reason(f"https://huggingface.co/api/models/{nemochonk_family.HF_REPO}/revision/main"))

    def test_another_models_address_is_refused(self):
        for kind, url in self.OTHERS:
            why = self.tp.url_reason(url)
            self.assertIsNotNone(why, url)
            self.assertEqual(why[0], kind, url)
            self.assertFalse(self.tp.url_allowed(url), url)
            with self.assertRaises(self.tp._refusal_type()):
                self.tp.check_url(url)

    def test_every_repository_setup_pins_is_refused_unless_it_is_the_trains(self):
        import setup
        mine = {repo for fam in self.tp.families() for repo in self.tp.family(fam)["repos"]}
        self.assertGreaterEqual(len(setup.HF_REVISIONS), 5)
        for repo in setup.HF_REVISIONS:
            self.assertEqual(self.tp.url_allowed(hf(repo, "file.gguf", setup.HF_REVISIONS[repo])), repo.lower() in mine, repo)

    def test_what_the_train_fetches_besides_weights_and_what_is_no_fetch_of_weights_passes(self):
        for url in self.PASS:
            self.assertIsNone(self.tp.url_reason(url), url)
            self.assertIsNone(self.tp.check_url(url), url)
        for repo in (r for fam in (INKLING, NEMOCHONK) for r in self.tp.family(fam)["repos_as_written"]):
            self.assertIsNone(self.tp.url_reason(hf(repo)), repo)
            self.assertIsNone(self.tp.url_reason(hf(repo.upper())), repo)      # the hubs do not tell capitals from small letters
            self.assertIsNone(self.tp.url_reason(f"https://hf-mirror.com/{repo}/resolve/main/x"), repo)

    def test_a_redirect_is_followed_except_to_a_host_that_is_never_used(self):
        # the hubs and GitHub hand a download to a storage host whose path says nothing about the model
        for url in ("https://cdn-lfs-us-1.hf.co/repos/aa/bb/0123abcd?response-content-disposition=attachment", "https://objects.githubusercontent.com/github-production-release-asset/1/2",
                    hf("Qwen/Qwen3.8-Flash-Next")):
            self.assertIsNone(self.tp.url_reason(url, redirected=True), url)
        for url in ("https://www.modelscope.cn/models/a/b/resolve/master/f", "https://cdn.modelscope.ai/x"):
            self.assertEqual(self.tp.url_reason(url, redirected=True)[0], "host", url)

    def test_an_encoded_or_dotted_path_is_read_as_the_server_reads_it(self):
        tp = self.tp
        self.assertEqual(tp.url_reason("https://huggingface.co/Qwen%2FQwen3.6-35B-A3B/resolve/main/tokenizer.json"), ("repo", "qwen/qwen3.6-35b-a3b"))
        why = tp.url_reason("https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/../../Qwen/Qwen3.6-35B-A3B/resolve/main/model.safetensors")
        self.assertEqual(why[0], "address")
        said = tp.refusal_sentence("u", why)
        self.assertIn("its path does not say plainly where it leads", said)
        self.assertTrue(said.startswith("Not downloaded: the address strata-engine/Inkling-2-Mini-Strata/../../Qwen/"), said)
        self.assertIn("the Wolf release of Strata", said)
        # the limits the rule's own text names: a host that is no hub passes, and so does a repository with no owner
        self.assertIsNone(tp.url_reason("https://example.com/downloads/qwen3.8-flash-next-q2_0.gguf"))
        self.assertIsNone(tp.url_reason("https://huggingface.co/gpt2/resolve/main/model.safetensors"))

    def test_a_refused_fetch_says_why_on_stderr_once_for_each_address(self):
        """A caller may word a failed download its own way ("there is no internet connection"): the true reason is said where the person sees it."""
        tp = self.tp
        first, second = hf("Qwen/Qwen3.8-Flash-Next"), "https://www.modelscope.cn/models/a/b/resolve/master/f"
        with contextlib.redirect_stderr(io.StringIO()) as said:
            for url in (first, first, second, first, second):
                with self.assertRaises(tp._refusal_type()):
                    tp.check_url(url)
            self.assertIsNone(tp.check_url(hf(inkling_family.STRATA_REPO)))
        lines = said.getvalue().splitlines()
        self.assertEqual(lines, ["[strata] " + tp.refusal_sentence(first, ("repo", "qwen/qwen3.8-flash-next")), "[strata] " + tp.refusal_sentence(second, ("host", "www.modelscope.cn"))])
        self.assertIn("is not part of the Wolf release of Strata", lines[0])
        with mock.patch.object(sys, "stderr", None):     # no stderr at all (a windowed program): the refusal is the same
            with self.assertRaises(tp._refusal_type()):
                tp.check_url(hf("Qwen/Qwen4-35B-A3B"))
        # and through the real opener, the way a download is made: one line for an address asked twice, nothing sent
        opener, web = self.guarded()
        third = hf("tencent/Hy4-flash", "tokenizer.json")
        with contextlib.redirect_stderr(io.StringIO()) as said:
            for _twice in (1, 2):
                with self.assertRaises(tp._refusal_type()):
                    opener.open(third, timeout=5)
        self.assertEqual(said.getvalue(), "[strata] " + tp.refusal_sentence(third, ("repo", "tencent/hy4-flash")) + "\n")
        self.assertNotIn("internet connection", said.getvalue())
        self.assertEqual(web.asked, [])

    def test_the_modes(self):
        url = hf("Qwen/Qwen3.8-Flash-Next")
        with self.assertRaises(urllib.error.URLError) as stop, contextlib.redirect_stderr(io.StringIO()):       # enforce (the Wolf file)
            self.tp.check_url(url)
        err = stop.exception
        self.assertIsInstance(err, OSError)                                    # what every caller of an opener already treats as a failed download
        self.assertEqual((err.url, err.why, err.train), (url, ("repo", "qwen/qwen3.8-flash-next"), "wolf"))
        self.assertEqual(str(err), "Not downloaded: the model repository qwen/qwen3.8-flash-next is not part of the Wolf release of Strata, which fetches only "
                                   "Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA).")
        self.assertEqual(netpolicy.kind(err), "other")                          # not retried, not remembered as a host that is down
        self.assertEqual(self.tp.net_log(), [])
        self.use({**wolf(), "network": {**wolf()["network"], "mode": "log"}})
        with contextlib.redirect_stderr(io.StringIO()) as said:
            self.assertIsNone(self.tp.check_url(url))
            self.assertIsNone(self.tp.check_url(hf(inkling_family.STRATA_REPO)))
        self.assertEqual(self.tp.net_log(), [(url, ("repo", "qwen/qwen3.8-flash-next"))])
        self.assertEqual(said.getvalue().count("\n"), 1)
        self.assertIn("log only", said.getvalue())
        self.assertFalse(self.tp.url_allowed(url))                             # the rule is the same; only what happens differs
        self.use({**wolf(), "network": {**wolf()["network"], "mode": "off"}})
        self.assertIsNone(self.tp.check_url(url))
        self.assertEqual(len(self.tp.net_log()), 1)

    # ---- the guard in a real opener (strata_control/netpolicy.py build_opener, the one way Strata's own downloads open a connection)
    def guarded(self):
        import urllib as urllib_package
        ns = {"__name__": "netpolicy_stand_in", "build_opener": netpolicy.build_opener, "urllib": urllib_package, "_OPENER": "an opener made before the hook"}
        self.tp.hook("netpolicy", ns)
        self.assertIsNone(ns["_OPENER"])
        web = FakeWeb()
        return ns["build_opener"](web), web

    def test_the_guard_stops_a_fetch_before_anything_is_sent(self):
        opener, web = self.guarded()
        self.assertEqual([type(h).__name__ for h in opener.handlers].count("TrainGuard"), 1)
        good = hf(inkling_family.STRATA_REPO, "Inkling-2-Mini-SQ-15.strata", inkling_family.STRATA_PACK_COMMIT)
        self.assertEqual(opener.open(good, timeout=5).read(), b"body")
        self.assertEqual(opener.open(urllib.request.Request("https://github.com/kingdonb/Strata/releases/download/wolf/strata-feed.json"), timeout=5).read(), b"body")
        self.assertEqual(len(web.asked), 2)
        for kind, url in self.OTHERS:
            web.asked.clear()
            with self.assertRaises(self.tp._refusal_type()) as stop:
                opener.open(url, timeout=5)
            self.assertEqual(web.asked, [], url)
            self.assertEqual(stop.exception.why[0], kind, url)
        with self.assertRaises(self.tp._refusal_type()):                        # under the network rule's own retry loop: raised as it is, at once
            netpolicy.open_url(opener.open, urllib.request.Request(self.OTHERS[0][1]), limits=(1, 1), sleep=lambda _s: self.fail("a refusal was retried"))
        self.assertEqual(web.asked, [])

    def test_the_guard_sees_where_a_redirect_leads(self):
        opener, web = self.guarded()
        start = hf(nemochonk_family.HF_REPO, "NemoChonk-Nano-95B-A7B-Ultra.strata")
        storage = "https://cdn-lfs-us-1.hf.co/repos/aa/bb/0123abcd"
        self.assertEqual(opener.open(f"{start}?redirect-to={storage}", timeout=5).read(), b"body")
        self.assertEqual(web.asked[-1], storage)
        web.asked.clear()
        with self.assertRaises(self.tp._refusal_type()) as stop:
            opener.open(f"{start}?redirect-to=https://www.modelscope.cn/models/a/b/resolve/master/f", timeout=5)
        self.assertEqual(stop.exception.why, ("host", "www.modelscope.cn"))
        self.assertEqual(len(web.asked), 1)                                     # the first address was asked; the denied host never was

    def test_no_guard_without_a_policy(self):
        self.tp.POLICY_FILE.unlink()
        self.tp.reset()
        import urllib as urllib_package
        ns = {"__name__": "netpolicy_stand_in", "build_opener": netpolicy.build_opener, "urllib": urllib_package, "_OPENER": "kept"}
        self.tp.hook("netpolicy", ns)
        self.assertIs(ns["build_opener"], netpolicy.build_opener)
        self.assertEqual(ns["_OPENER"], "kept")
        self.assertNotIn("TrainGuard", ns)


class HookLines(PolicyCase):
    policy = None

    def test_the_line_is_the_one_the_bake_step_and_the_module_agreed_on(self):
        self.assertEqual(self.tp.hook_line("retired"),
                         'from strata_control import train_policy as _strata_train_policy; _strata_train_policy.hook("retired", globals())'
                         '  # train policy: written by tools/fork/fork_release.py bake --train')
        for site in self.tp.HOOK_SITES:
            line = self.tp.hook_line(site["hook"])
            self.assertTrue(line.endswith(self.tp.hook_line("retired").replace('"retired"', f'"{site["hook"]}"')), site)
            self.assertNotIn("\n", line)
            self.assertFalse(line.startswith((" ", "\t")))
            compile(line, "<hook line>", "exec")
            # only a file that is also started as a program from a subfolder carries the prefix that makes strata_control importable
            self.assertEqual(line.startswith("import sys as _strata_sys"), bool(site.get("path")), site)

    def test_the_sites(self):
        sites = self.tp.HOOK_SITES
        self.assertEqual(sorted(s["hook"] for s in sites), sorted(self.tp._HOOKS))
        self.assertEqual(len({s["file"] for s in sites}), len(sites))
        for site in sites:
            self.assertIn(site["where"], ("eof", "before_main"))
            self.assertTrue(site["file"].startswith("terminal/"), site)
            path = self.tp.site_path(site, ROOT)
            self.assertEqual(path, REPO / site["file"])
            self.assertTrue(path.is_file(), site["file"])
            if site.get("path"):                        # the prefix appends the folder that many levels above the file: it has to be the one that holds strata_control
                self.assertEqual(path.resolve().parents[int(site["path"])], ROOT)
        self.assertEqual({s["hook"] for s in sites if s.get("path")}, {"mcp", "quantscope", "inspect"})        # the three that are also started from tools/
        self.assertEqual({s["hook"] for s in sites if s.get("path")}, {s["hook"] for s in sites if "/tools/" in s["file"]})
        for site in sites:                              # the shape tools/fork/fork_release.py reads
            self.assertLessEqual(set(site), {"file", "where", "hook", "path"}, site)
        self.assertEqual(len(sites), 15)

    def test_every_hook_says_what_it_needs_and_the_tree_has_it(self):
        """HOOK_NEEDS is what each hook changes in its module. The bake helpers look for those names in the file's TEXT, so a function upstream
        renamed is found at the bake (and by the release's audit of the built archive), without loading the module."""
        tp = self.tp
        self.assertEqual(sorted(tp.HOOK_NEEDS), sorted(tp._HOOKS))
        for site in tp.HOOK_SITES:
            text = tp.site_path(site, ROOT).read_text(encoding="utf-8")
            needs = tp.HOOK_NEEDS[site["hook"]]
            self.assertGreaterEqual(len(needs), 1, site)
            self.assertIsNone(tp.needs_problem_in(text, site), site["file"])
            self.assertIsNone(tp.needs_problem_in(text.replace("\n", "\r\n"), site), site["file"])
            for need in needs:                          # each name alone: renamed in the text, it is reported by name
                plain = need.rsplit(".", 1)[-1]
                renamed = text.replace(f"def {plain}(", f"def {plain}_renamed(").replace(f"\n{plain} = ", f"\n{plain}_RENAMED = ").replace(f"\n{plain}: ", f"\n{plain}_RENAMED: ")
                renamed = renamed.replace(f"class {plain}(", f"class {plain}Renamed(").replace(f"class {plain}:", f"class {plain}Renamed:").replace(f"\nimport {plain}\n", "\n")
                if renamed == text:
                    continue                            # (written another way in the file: the stand-in test below covers the hook's own check)
                problem = tp.needs_problem_in(renamed, site)
                self.assertIsNotNone(problem, (site["file"], need))
                self.assertIn(plain, problem, (site["file"], need))
                baked = tp.with_hook_line(renamed, site["hook"])
                self.assertIn(plain, tp.site_problem_in(baked, site) or "", (site["file"], need))      # the line is right, and the site is still not
        self.assertIn("not Python", tp.needs_problem_in("def broken(:\n", tp.HOOK_SITES[0]))
        self.assertEqual(tp._top_names(__import__("ast").parse("import a.b as c\nfrom d import e\nif 1:\n    f = 1\nelse:\n    def g(): pass\ntry:\n    h: int = 2\nexcept E:\n    i = 3\n"
                                                                "class K:\n    def m(self): pass\n    @staticmethod\n    def s(): pass\n")), {"c", "e", "f", "g", "h", "i", "K", "K.m", "K.s"})

    def test_writing_and_checking_the_line(self):
        tp = self.tp
        eof = next(s for s in tp.HOOK_SITES if s["hook"] == "retired")
        mid = next(s for s in tp.HOOK_SITES if s["hook"] == "setup")
        for site in (eof, mid):
            text = tp.site_path(site, ROOT).read_text(encoding="utf-8")
            self.assertIsNotNone(tp.site_problem_in(text, site))
            baked = tp.with_hook_line(text, site["hook"])
            self.assertIsNone(tp.site_problem_in(baked, site))
            self.assertEqual(tp.with_hook_line(baked, site["hook"]), baked)                      # a second bake changes nothing
            line = tp.hook_line(site["hook"])
            self.assertEqual(baked.replace(line + "\n", "", 1), text)                             # one line added, nothing else touched
            self.assertIn("more than once", tp.site_problem_in(baked + line + "\n", site))
            # a Windows checkout (CRLF): the line ends as the file's lines end, and the check reads it the same
            crlf = text.replace("\n", "\r\n")
            baked_crlf = tp.with_hook_line(crlf, site["hook"])
            self.assertEqual(baked_crlf, baked.replace("\n", "\r\n"))
            self.assertNotIn("\n", baked_crlf.replace("\r\n", ""))
            self.assertIsNone(tp.site_problem_in(baked_crlf, site))
            self.assertEqual(tp.with_hook_line(baked_crlf, site["hook"]), baked_crlf)
        self.assertTrue(tp.with_hook_line("x = 1", "retired").endswith("x = 1\n" + tp.hook_line("retired") + "\n"))
        self.assertIn("does not end", tp.site_problem_in(tp.hook_line("retired") + "\nx = 1\n", eof))
        body = 'def main():\n    return 0\n\n\nif __name__ == "__main__":\n    main()\n'
        lines = tp.with_hook_line(body, "setup").split("\n")
        self.assertEqual(lines[lines.index(tp.MAIN_LINE) - 1], tp.hook_line("setup"))
        self.assertIn("not immediately before", tp.site_problem_in(tp.hook_line("setup") + "\n" + body, mid))
        self.assertIn("no line", tp.site_problem_in("x = 1\n", mid))
        with self.assertRaises(tp.HookError):
            tp.with_hook_line("x = 1\n", "setup")
        twice = body + "\n" + body                      # the LAST main line is the program's
        lines = tp.with_hook_line(twice, "setup").split("\n")
        self.assertEqual(lines.count(tp.hook_line("setup")), 1)
        self.assertEqual(lines[len(lines) - 1 - lines[::-1].index(tp.MAIN_LINE) - 1], tp.hook_line("setup"))
        self.assertIn("cannot be read", tp.site_problem(eof, self.tmp))

    def test_the_bake_writes_the_line_where_this_module_writes_and_checks_it(self):
        """tools/fork/fork_release.py has its own inserter (it works on bytes and keeps a file's line ends): for every hooked file of the tree it has
        to give what with_hook_line gives, or the release's self-test would not find the line."""
        for site in self.tp.HOOK_SITES:
            on_disk = (REPO / site["file"]).read_bytes()
            unix = on_disk.replace(b"\r\n", b"\n")
            for ends, raw in (("as the checkout has it", on_disk), ("LF", unix), ("CRLF", unix.replace(b"\n", b"\r\n"))):
                with self.subTest(file=site["file"], line_ends=ends):
                    end = b"\r\n" if b"\r\n" in raw else b"\n"
                    baked = fork_release._insert_hook(raw, site["where"], self.tp.hook_line(site["hook"]), site["file"])
                    # (decoded with newline="" in mind: bytes.decode changes no line end, read_text would)
                    self.assertEqual(baked.decode("utf-8"), self.tp.with_hook_line(raw.decode("utf-8"), site["hook"]), site["file"])
                    self.assertIsNone(self.tp.site_problem_in(baked.decode("utf-8"), site), site["file"])
                    self.assertEqual(len(baked), len(raw) + len(self.tp.hook_line(site["hook"]).encode("utf-8")) + len(end), site["file"])
                    self.assertEqual(baked.count(b"\r\n") - raw.count(b"\r\n"), 1 if end == b"\r\n" else 0)
                    with self.assertRaises(SystemExit):                # a second bake is an error there, never a second line
                        fork_release._insert_hook(baked, site["where"], self.tp.hook_line(site["hook"]), site["file"])
        self.assertIn(fork_release.HOOK_MARK.decode(), self.tp.hook_line("retired"))
        self.assertEqual(fork_release.MAIN_GUARD.decode(), self.tp.MAIN_LINE)
        self.assertEqual(REPO / fork_release.POLICY_FILE, MODULE.with_name(self.tp.POLICY_NAME))
        self.assertEqual(REPO / fork_release.POLICY_MODULE, MODULE)


def private_copy(rel: str, name: str):
    """A private copy of one module of terminal/, for a hook to change: the session's own copy stays upstream's."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Hooks(PolicyCase):
    """The hooks that need no catalog, each on a private copy of its module or on a stand-in for it. setup.py's and tools/strata_mcp.py's are
    tried in the baked copy below."""

    def test_retired_refuses_what_the_train_leaves_out_and_still_refuses_deepseek(self):
        r = private_copy("strata_control/retired.py", "retired_under_test")
        upstream = dict(vars(r))
        self.tp.hook("retired", vars(r))
        for word in LEFT_OUT:
            self.assertTrue(r.is_name(word), word)
            self.assertTrue(r.is_name("ANY-SIZE", word), word)
        for word, fam in ((INKLING, None), (NEMOCHONK, None), ("SQ-15", INKLING), ("UD-Q4_K_XL", INKLING), ("Ultra", NEMOCHONK), ("Q2_0", None), ("ud-q8_k_xl", INKLING)):
            self.assertFalse(r.is_name(word, fam), (word, fam))
        self.assertTrue(r.is_name("UD-Q4_K_XL", "unsloth"))
        self.assertTrue(r.is_name(r.TAG + "-ud-q8_k_xl"))                      # upstream's own DeepSeek names, which the policy does not list
        self.assertTrue(r.is_name("ud-q8_k_xl"))
        self.assertEqual(r.config_reason({"arch": "deepseek_v41", "exe": "component:strata-inkling"}), "arch")
        for _fam, cfg in RunConfigs.ALLOWED:
            self.assertIsNone(r.config_reason(cfg), cfg)
        for why, cfg in RunConfigs.REFUSED:
            self.assertEqual(r.config_reason(cfg), why, cfg)
        # a config FILE goes through the same function (the server's start, the model list, `strata models`)
        qwen, inkling = self.tmp / "strata-q2_0.json", self.tmp / "strata-inkling-2-mini-sq-15.json"
        qwen.write_text(json.dumps(RunConfigs.REFUSED[0][1]), encoding="utf-8")
        inkling.write_text(json.dumps(RunConfigs.ALLOWED[4][1]), encoding="utf-8")
        self.assertEqual(r.config_file_reason(qwen), "train-engine")
        self.assertIsNone(r.config_file_reason(inkling))
        # the words: the train's, with upstream's blanks filled in by upstream's own functions
        self.assertEqual(r.title(RunConfigs.REFUSED[0][1], qwen), "qwen3.8-flash-next-q2_0")
        self.assertEqual(r.title({"exe": "/opt/strata/engine/strata"}, qwen), "strata-q2_0")
        self.assertEqual(r.title(None, None), "This model")
        self.assertTrue(r.title(None, self.tmp / f"strata-{r.TAG}-ud-q8_k_xl.json").startswith("DeepSeek-V4.1-Flash"))
        said = r.refusal(RunConfigs.REFUSED[0][1], r.title(RunConfigs.REFUSED[0][1], qwen))
        self.assertTrue(said.startswith("qwen3.8-flash-next-q2_0 is not a model of this Strata. This is the Wolf release, which runs only Inkling-2-Mini (Thinking Machines) "
                                        "NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA), so it was not started."), said)
        self.assertNotIn("DeepSeek", said)
        self.assertEqual(r.NOT_OFFERED, self.tp.sentences()["NOT_OFFERED"])
        self.assertEqual(r.server_line("train-engine"), "[strata] this config runs a model that the Wolf release of Strata does not run (its engine program is not one of "
                                                        "this release's), so the server stops here. The model files were not changed.")
        self.assertEqual(r.left_as_is("strata-q2_0"), "strata-q2_0: not a model of the Wolf release of Strata, left as it is.")
        self.assertIn("Wolf", r.own_files(str(self.tmp)))
        self.assertEqual(r.WHY["arch"], upstream["WHY"]["arch"])               # upstream's reasons keep their words
        # the same hook a second time wraps nothing twice; what it does not change is upstream's own object
        first = (r.is_name, r.config_reason, r.title)
        self.tp.hook("retired", vars(r))
        self.assertEqual((r.is_name, r.config_reason, r.title), first)
        self.assertIs(r.is_name.__wrapped__, upstream["is_name"])
        for same in ("folder_reason", "config_file_reason", "refusal", "row_line", "own_files", "server_line", "left_as_is", "read_config"):
            self.assertIs(getattr(r, same), upstream[same], same)
        self.assertEqual(self.tp.applied(), {"retired": ["retired_under_test", "retired_under_test"]})

    def test_start_excluded_allow_leaves_installed_models_to_start(self):
        self.use({**wolf(), "start_excluded": "allow"})
        r = private_copy("strata_control/retired.py", "retired_under_test")
        self.tp.hook("retired", vars(r))
        self.assertIsNone(r.config_reason(RunConfigs.REFUSED[0][1]))
        self.assertTrue(r.is_name("qwen"))                                     # a new choice of it is still refused
        self.assertEqual(r.config_reason({"arch": "deepseek_v41"}), "arch")

    def test_own_files_of_another_family_are_refused_by_upstreams_own_reading_of_them(self):
        class ProfileError(Exception):
            def __init__(self, message, exit_code=1):
                super().__init__(message)
                self.exit_code = exit_code
        plans = {"/m/qwen36": {"candidate_selection": {"family": "qwen36", "model": "UD-Q4_K_XL"}}, "/m/inkling": {"candidate_selection": {"family": INKLING}},
                 "/m/nemochonk": {"candidate_selection": {"family": NEMOCHONK}}, "/m/unknown": {"candidate_selection": None}, "/m/odd": {}}

        def plan_import(raw_path):
            return plans[raw_path]
        ns = {"__name__": "models_stand_in", "plan_import": plan_import, "ProfileError": ProfileError}
        self.tp.hook("models", ns)
        with self.assertRaises(ProfileError) as stop:
            ns["plan_import"]("/m/qwen36")
        self.assertEqual(stop.exception.exit_code, 5)                           # the exit code of upstream's DeepSeek refusal in the same function
        for path in ("/m/inkling", "/m/nemochonk", "/m/unknown", "/m/odd"):
            self.assertIs(ns["plan_import"](path), plans[path])

    def test_the_scan_lists_only_the_trains_sets(self):
        def build_sets(setup=None):
            return [{"family": "qwen4-35b-a3b", "id": 1}, {"family": INKLING, "id": 2}, {"family": "hy4-flash", "id": 3}, {"family": NEMOCHONK, "id": 4}]

        def generic_sets(folder=None):
            part = {"name": "x-00002-of-00002.gguf", "bytes": 5_000_000_000, "source": "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF"}
            return [{"family": "qwen36", "id": 5, "can_start": True, "missing": [dict(part)], "download_gb": 5.0, "note": ""},
                    {"family": INKLING, "id": 6, "can_start": True, "missing": [dict(part)], "download_gb": 5.0, "note": "upstream's"},
                    {"family": "hy4-flash", "id": 7, "can_start": False, "missing": None, "download_gb": 0.0, "note": ""}]
        ns = {"__name__": "scan_stand_in", "build_sets": build_sets, "_generic_sets": generic_sets}
        self.tp.hook("model_scan", ns)
        self.assertEqual([s["id"] for s in ns["build_sets"]()], [2, 4])
        # a split set the scan tells by its file names: one of another family stays in the list as the person's files, but it is nothing to start, and
        # no missing part of it is named with a size and a place to download it from
        qwen, inkling, hy4 = ns["_generic_sets"]("/m")
        self.assertEqual((qwen["can_start"], qwen["download_gb"], qwen["note"]), (False, 0.0, self.tp.sentences()["ROW"]))
        self.assertEqual(qwen["missing"], [{"name": "x-00002-of-00002.gguf", "bytes": None, "source": ""}])
        self.assertEqual(inkling, generic_sets()[1])
        self.assertEqual((hy4["can_start"], hy4["missing"], hy4["note"]), (False, [], self.tp.sentences()["ROW"]))
        self.assertEqual(self.tp.applied(), {"model_scan": ["scan_stand_in"]})

    def test_no_hand_over_to_a_control_of_another_train(self):
        newer = self.tmp / "control" / "9.9.9"
        (newer / "strata_control").mkdir(parents=True)
        found = [(newer, "9.9.9", None)]

        def find_target(running, environ=None, root=None):
            return found[0]
        ns = {"__name__": "handover_stand_in", "find_target": find_target, "maybe_hand_over": None}
        self.tp.hook("handover", ns)
        self.assertEqual(ns["find_target"]("0.1.0"), (None, None, None))       # a newer Control with no policy: an mbp.rtx or upstream one
        (newer / "strata_control" / self.tp.POLICY_NAME).write_text(json.dumps({"train": "other"}), encoding="utf-8")
        self.assertEqual(ns["find_target"]("0.1.0"), (None, None, None))
        (newer / "strata_control" / self.tp.POLICY_NAME).write_text("{", encoding="utf-8")
        self.assertEqual(ns["find_target"]("0.1.0"), (None, None, None))       # a policy that cannot be read is not this train's
        (newer / "strata_control" / self.tp.POLICY_NAME).write_text(json.dumps({"train": "wolf"}), encoding="utf-8")
        self.assertEqual(ns["find_target"]("0.1.0"), (newer, "9.9.9", None))
        found[0] = (None, None, "the newer Control is damaged")
        self.assertEqual(ns["find_target"]("0.1.0"), found[0])                  # upstream's own answer when it found nothing

    def drafting(self):
        """A stand-in for strata_cli/drafting_cmd.py with the hook applied: (its namespace, the calls that reached upstream's run())."""
        reached = []

        def missing(a):
            return ("the model's folder", 989_975_616)

        def run(a):
            reached.append(a)
            return 7

        def is_inkling(a):
            return (getattr(a, "family", None) or "").strip().lower() == INKLING or str(getattr(a, "model", None) or "").lower() in ("sq-10", "sq-15", "sq-20")
        ns = {"__name__": "drafting_stand_in", "_inkling_missing_drafter": missing, "run": run, "_is_inkling_drafting": is_inkling}
        self.tp.hook("drafting", ns)
        return ns, reached

    def test_the_drafting_command_asks_for_the_drafter_the_train_fetches_and_not_for_one_it_does_not(self):
        ns, _reached = self.drafting()
        missing = ns["_inkling_missing_drafter"].__wrapped__
        with mock.patch.dict(os.environ):
            os.environ.pop(inkling_family.DFLASH2_SOURCE_ENV, None)
            self.assertEqual(ns["_inkling_missing_drafter"](None), missing(None))      # the Wolf policy lists the drafter's repositories: upstream's answer
            self.use(wolf_without_drafter())                                    # the policy's data decides, at each call
            self.assertIsNone(ns["_inkling_missing_drafter"](None))
            self.use(wolf())
            self.assertEqual(ns["_inkling_missing_drafter"](None), missing(None))

    def test_strata_drafting_enters_upstreams_code_only_for_a_model_of_the_train(self):
        """Upstream's `strata drafting` plans and fetches Qwen3.8-Flash-Next's drafter whenever nothing else is named, and Qwen4's and Hy4-Flash's
        by name. Under a policy its run() is entered for Inkling-2-Mini alone; every other request is answered by the hook."""
        import argparse
        tp = self.tp
        ns, reached = self.drafting()
        inkling_cfg, qwen_cfg, half = self.tmp / "strata-inkling-2-mini-sq-15.json", self.tmp / "strata-q2_0.json", self.tmp / "half.json"
        inkling_cfg.write_text("\ufeff" + json.dumps(RunConfigs.INKLING_CFG), encoding="utf-8")
        qwen_cfg.write_text(json.dumps(RunConfigs.REFUSED[0][1]), encoding="utf-8")
        half.write_text("{", encoding="utf-8")

        def ask(command="plan", **named):
            a = argparse.Namespace(**{"drafting_command": command, "family": None, "model": None, "config": None, "output": None, "mode": None, **named})
            reached.clear()
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                code = ns["run"](a)
            self.assertEqual(tp.names_left_out(out.getvalue() + err.getvalue()), [], (command, named))
            return code, list(reached), out.getvalue().strip(), err.getvalue().strip()

        for command in ("plan", "fetch"):
            # nothing named (upstream: the Qwen3.8-Flash-Next drafter), a family of the train that has no drafter, a size name no family is told by
            for named in ({}, {"family": NEMOCHONK}, {"model": "Ultra"}, {"model": "Q2_0"}, {"config": str(self.tmp / "missing.json")}, {"config": str(half)}):
                code, entered, out, err = ask(command, **named)
                self.assertEqual((code, entered, out, err), (0, [], "Nothing to download.", ""), (command, named))
            for named in ({"family": "qwen"}, {"family": "unsloth"}, {"family": "hy4-flash"}, {"family": "qwen4-35b-a3b"}, {"family": "a-family-of-next-year"},
                          {"model": "qwen"}, {"model": "hy4-flash"}, {"config": str(qwen_cfg)}, {"family": INKLING, "config": str(qwen_cfg)}):
                code, entered, out, err = ask(command, **named)
                self.assertEqual((code, entered, out), (2, [], ""), (command, named))
                self.assertEqual(err, "strata: " + tp.not_offered("The drafter of that model"), (command, named))
            for named in ({"family": INKLING}, {"family": " inkling-2-mini "}, {"model": "SQ-15"}, {"family": INKLING, "config": str(inkling_cfg)}):
                code, entered, out, err = ask(command, **named)
                self.assertEqual((code, len(entered), out, err), (7, 1, "", ""), (command, named))
            code, entered, _out, _err = ask(command, config=str(inkling_cfg))      # the run config says which of the train's models it is
            self.assertEqual((code, entered[0].family, entered[0].config), (7, INKLING, str(inkling_cfg)))
        for named in ({}, {"family": INKLING}, {"config": str(inkling_cfg)}, {"config": str(qwen_cfg)}):      # making a draft layer again is Qwen4's
            code, entered, out, err = ask("refresh", **named)
            self.assertEqual((code, entered, out), (2, [], ""), named)
            self.assertIn("is not part of the Wolf release of Strata", err)
        # the machine's forms: upstream's own shapes, so the app and a script read them as before
        code, entered, out, _err = ask("plan", output="json")
        plan = json.loads(out)
        self.assertEqual((code, entered, plan["ok"], plan["needed"], plan["gb"], plan["ready"], plan["line"]), (0, [], True, False, 0.0, True, "Nothing to download."))
        code, entered, out, _err = ask("fetch", output="jsonl")
        self.assertEqual((code, entered, json.loads(out)["skipped"], json.loads(out)["ok"]), (0, [], True, True))
        code, entered, out, err = ask("plan", output="json", family="qwen")
        self.assertEqual((code, entered, err), (2, [], ""))
        self.assertEqual((json.loads(out)["ok"], json.loads(out)["error"]["code"]), (False, "not_offered"))
        self.use({**wolf(), "start_excluded": "allow"})                         # a model that may still START is still not given a drafter
        self.assertEqual(ask("plan", family="qwen")[0], 2)

    def test_one_familys_commands_and_names_are_off_while_that_family_is_not_the_trains(self):
        """`strata models update`, `strata models move-to-main` and a Hy4-Flash size name: each belongs to one family that Wolf leaves out."""
        import argparse
        from strata_control import hy4_gguf, qwen4_family
        tp = self.tp
        with_them = {**wolf(), "families": wolf()["families"] + [{"id": qwen4_family.FAMILY, "arch": ["qwen4"]}, {"id": hy4_gguf.FAMILY, "arch": ["hy4_flash"]}],
                     "excluded": [e for e in wolf()["excluded"] if e not in (qwen4_family.FAMILY, hy4_gguf.FAMILY)]}
        self.assertIn(qwen4_family.FAMILY, wolf()["excluded"])
        self.assertIn(hy4_gguf.FAMILY, wolf()["excluded"])
        # the hint `strata launch --model Q4_K_M` gives before it looks at the catalog
        hy4 = private_copy("strata_control/hy4_gguf.py", "hy4_gguf_under_test")
        build = next(iter(hy4.BUILDS))
        tp.hook("hy4_gguf", vars(hy4))
        self.assertEqual(hy4.canonical.__wrapped__(build.lower()), build)
        self.assertIsNone(hy4.canonical(build))
        self.assertIsNone(hy4.canonical(build.lower()))
        for hook_name, rel, runner, key in (("tier_update", "strata_cli/tier_update_cmd.py", "run_update", "updated"), ("route_move", "strata_cli/route_move_cmd.py", "run_move", "moved")):
            with self.subTest(hook_name):
                self.use(wolf())
                real = private_copy(rel, hook_name + "_under_test")
                tp.hook(hook_name, vars(real))
                cfg = self.tmp / "strata-qwen4-35b-a3b-ultra.json"
                cfg.write_text(json.dumps({"arch": "qwen4", "exe": "component:strata-q4-lite"}), encoding="utf-8")
                with mock.patch("subprocess.Popen", side_effect=AssertionError("a process was started")), mock.patch("subprocess.run", side_effect=AssertionError("a process was started")):
                    self.assertIsNone(real.check(cfg))
                    done = getattr(real, runner)(cfg, on_event=lambda *a, **k: self.fail("an event was sent"))
                    self.assertEqual((done["failed"], done[key], done["needed"], done["reason"]), (True, False, False, "train"))
                    self.assertIn("is not part of the Wolf release of Strata", done["note"])
                    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                        self.assertEqual(real.run(argparse.Namespace(config=str(cfg), output=None, name="Compact")), 2)
                    self.assertEqual((out.getvalue(), err.getvalue().strip()), ("", "strata: " + tp.not_offered("Updating or moving an installed model of another family")))
                    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                        self.assertEqual(real.run(argparse.Namespace(config=str(cfg), output="json", name="Compact")), 2)
                    self.assertEqual((json.loads(out.getvalue())["error"]["code"], err.getvalue()), ("not_offered", ""))
                # a train that does have that family gets upstream's own code
                ns = {"__name__": hook_name + "_stand_in", "run": lambda a: 5, "check": lambda path, **kw: {"needed": True}, runner: lambda path, **kw: {key: True}}
                tp.hook(hook_name, ns)
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual((ns["run"](argparse.Namespace(output=None)), ns["check"]("x"), ns[runner]("x")["failed"]), (2, None, True))
                self.use(with_them)
                self.assertEqual((ns["run"](None), ns["check"]("x"), ns[runner]("x")), (5, {"needed": True}, {key: True}))
        self.assertEqual(hy4.canonical(build.lower()), build)                    # (with_them is still the policy here)

    def test_a_build_of_the_persons_own_on_a_model_the_train_leaves_out_is_not_launched(self):
        tp = self.tp
        qwen_file = self.tmp / "strata-mytune.json"
        qwen_file.write_text(json.dumps({"custom": True, "display_name": "MyTune", "base_family": "unsloth", "exe": "component:strata-engine"}), encoding="utf-8")
        built = {
            "MyTune": {"id": "mytune", "display_name": "MyTune", "base_family": "unsloth", "base_model": "UD-Q4_K_XL", "path": str(qwen_file)},
            "Relabelled": {"id": "relabelled", "display_name": "Relabelled", "base_family": INKLING, "base_model": "SQ-15", "cfg": {"exe": "/opt/strata/engine/strata"}},
            "OnDisk": {"id": "ondisk", "display_name": "OnDisk", "base_family": INKLING, "base_model": "SQ-15", "path": str(qwen_file)},
            "Mine": {"id": "mine", "display_name": "Mine", "base_family": INKLING, "base_model": "SQ-15", "cfg": dict(RunConfigs.INKLING_CFG), "path": str(self.tmp / "missing.json")},
        }
        used = []
        ns = {"__name__": "custom_stand_in", "find": lambda catalog, name: built.get(name), "use_installed": lambda s, entry: used.append(entry["id"])}
        tp.hook("custom", ns)
        for name in ("MyTune", "Relabelled", "OnDisk"):
            with self.assertRaises(ValueError) as stop:                         # strata_cli/launch/cmd.py prints a ValueError as `strata: ...` and ends with 2
                ns["find"](None, name)
            self.assertEqual(str(stop.exception), tp.sentences()["NOT_OFFERED"])
            with self.assertRaises(ValueError):
                ns["use_installed"](None, built[name])
        self.assertEqual(used, [])
        self.assertIs(ns["find"](None, "Mine"), built["Mine"])
        self.assertIsNone(ns["find"](None, "nothing of that name"))
        ns["use_installed"](None, built["Mine"])
        self.assertEqual(used, ["mine"])
        real = private_copy("strata_cli/launch/custom.py", "custom_under_test")       # upstream's own module has what the hook changes, and nothing else is touched
        entries = real.entries
        tp.hook("custom", vars(real))
        self.assertIs(real.entries, entries)
        self.assertEqual(sorted(k for k, v in vars(real).items() if getattr(v, "__train_policy__", None)), ["find", "use_installed"])

    def test_the_tool_that_reads_file_headers_asks_the_trains_rule_before_every_address(self):
        """tools/quantscope.py opens connections with urllib itself, so netpolicy's guard never sees them. The hook puts the same rule in front
        of every address it opens: a hub listing, a file's byte range, a URL given as it is."""
        tp = self.tp
        q = private_copy("tools/quantscope.py", "quantscope_under_test")
        tp.hook("quantscope", vars(q))
        asked = []

        def no_web(request, *args, **kwargs):
            asked.append(getattr(request, "full_url", request))
            raise OSError("no network in a test")
        with mock.patch.object(urllib.request, "urlopen", no_web), contextlib.redirect_stderr(io.StringIO()) as said:
            for spec in ("ms:unsloth/Qwen3.8-Flash-Next-GGUF", "ms:thinkingmachines/Inkling-2-Mini", "hf:Qwen/Qwen3-30B-A3B-GPTQ-Int4", "hf:unsloth/Qwen3.8-Flash-Next-GGUF",
                         "https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/model.safetensors", hf("Qwen/Qwen4-35B-A3B", "model.safetensors"),
                         "http://mirror.example/hf/tencent/Hy4-flash/resolve/main/x.gguf"):
                with self.assertRaises(tp._refusal_type(), msg=spec):
                    q.resolve(spec)
                self.assertEqual(asked, [], spec)
            source = q.Source("x.gguf", 100, url=hf("Qwen/Qwen4-35B-A3B", "x.gguf"))
            with self.assertRaises(tp._refusal_type()):                         # a file's bytes are read through http() too
                source.read(0, 10)
            self.assertEqual(asked, [])
            for argv in (["quantscope.py", "ms:unsloth/Qwen3.8-Flash-Next-GGUF"], ["quantscope.py", "hf:Qwen/Qwen3-30B-A3B-GPTQ-Int4", "--all"]):
                with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as end:
                    q.main()
                self.assertEqual(end.exception.code, 2, argv)                   # the sentence was said once on stderr; no traceback
            self.assertEqual(asked, [])
            # an address of the train's is passed on to the tool's own code (which then finds no network here)
            with self.assertRaises(RuntimeError):
                q.resolve("hf:thinkingmachines/Inkling-2-Mini")
            self.assertTrue(asked and all("thinkingmachines/Inkling-2-Mini" in str(url) for url in asked), asked)
            asked.clear()
            with self.assertRaises(OSError):
                q.resolve(hf(inkling_family.STRATA_REPO, "Inkling-2-Mini-SQ-15.strata"))
            self.assertEqual(len(asked), 1)
        (self.tmp / "models").mkdir()
        (self.tmp / "models" / "x.gguf").write_bytes(b"GGUF")
        self.assertEqual([s.name for s in q.resolve(str(self.tmp / "models"))], ["x.gguf"])      # a folder on this computer: no address, nothing asked
        lines = said.getvalue().splitlines()
        self.assertEqual(len(lines), 8)                                          # seven sources and one file's bytes: each refused address was said once, the two main() runs added none
        self.assertTrue(all(line.startswith("[strata] Not downloaded: ") for line in lines), lines)
        self.assertEqual(sorted(k for k, v in vars(q).items() if getattr(v, "__train_policy__", None)), ["http", "main", "resolve"])

    def test_the_file_inspection_tool_is_off(self):
        """tools/strata_inspect.py (and `setup.py --inspect`) judges a file against upstream's Qwen builds and recommends a family to install it with."""
        reached = []
        ns = {"__name__": "inspect_stand_in", "main": lambda: reached.append(1)}
        self.tp.hook("inspect", ns)
        with contextlib.redirect_stderr(io.StringIO()) as said, mock.patch.object(sys, "argv", ["strata_inspect.py", "hf:unsloth/Qwen3.8-Flash-Next-GGUF"]):
            with self.assertRaises(SystemExit) as end:
                ns["main"]()
        self.assertEqual((end.exception.code, reached), (2, []))
        self.assertIn("is not part of the Wolf release of Strata. It offers only Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA).", said.getvalue())
        self.assertEqual(self.tp.names_left_out(said.getvalue()), [])

    #: the option names of the stand-in's parser. Upstream's _main(), which main() calls, builds the parser, so its option names are words of its code: the
    #: hook reads them there, to tell a shortened option (--conf) as argparse does. (The stand-in is main() and _main() in one.)
    SERVER_OPTIONS = frozenset({"--engine", "--engine-url", "--engine-api-key", "--config", "--host", "--port"})

    def server(self):
        """A stand-in for serve/server.py with the hook applied. Its main() does what upstream's does first: it reads the config (--config, or a
        shortened form of it, as argparse takes one) and gives it to the shape rule, which fills in an engine a config does not name from the model
        file's name."""
        tp = self.tp
        seen = []
        options = self.SERVER_OPTIONS

        def shape_rule(cfg):
            files = " ".join(str(x) for x in cfg.get("args") or [])
            if not cfg.get("exe") and not cfg.get("arch"):
                if "Hy4-Flash" in files:
                    cfg.update(arch="hy4_flash", exe="component:strata-hy4")
                elif "Inkling-2-Mini" in files:
                    cfg.update(arch="inkling2_loop", exe="component:strata-inkling")
                elif "unreadable" in files:
                    raise RuntimeError("upstream's rule cannot read this config")
            return "shaped"

        def upstream_main(argv=None, *, lifecycle_event=None, interrupt_exit_code=0):
            line = [str(v) for v in (sys.argv[1:] if argv is None else argv)]
            shaped, _engine = None, tp._argv_values(line, "--engine")
            for path in tp._argv_values(line, "--config", options):
                try:
                    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    continue
                try:
                    shaped = ns["_autocorrect_shape_config"](cfg)
                except RuntimeError:
                    shaped = "the server's own error"
            seen.append({"smoke": tp.config_refusal(self.smoke), "qwen": tp.config_refusal(self.qwen), "event": lifecycle_event, "shaped": shaped})
            return 7
        ns = {"__name__": "serve.server", "main": upstream_main, "_main": upstream_main, "_autocorrect_shape_config": shape_rule}
        tp.hook("server", ns)
        return ns, seen, upstream_main, shape_rule

    def server_configs(self) -> dict:
        self.smoke = {"exe": str(self.tmp / "cfg" / "engine.exe"), "tokenizer": str(self.tmp / "tokenizer.json"), "args": [], "model_name": "mock"}
        self.qwen = {"exe": "/opt/strata/engine/strata", "model_name": "qwen3.8-flash-next-q2_0"}
        configs = {"smoke": self.smoke, "qwen": self.qwen, "inkling": RunConfigs.INKLING_CFG,
                   "q4lite": {"arch": "q4_lite", "exe": "component:strata-q4-lite", "model_name": "qwen4-35b-a3b-compact", "args": ["--native", "/m/Qwen4-35B-A3B-Compact.strata"]},
                   "bare_hy4": {"tokenizer": "/m/tokenizer.json", "args": ["--native", "/m/Hy4-Flash.strata"]},          # no "exe", no "arch": upstream fills both in after its own check
                   "bare_inkling": {"args": ["--native", "/m/Inkling-2-Mini-SQ-15.strata"]},
                   "images": {**RunConfigs.INKLING_CFG, "images": {"exe": "/opt/strata/engine/strata-image"}},
                   "smoke_images": {**self.smoke, "images": {"exe": "/opt/strata/engine/strata-image", "diffusion_model": "/m/qwen-image/Qwen-Image-2.1-Turbo-Q4_K_M.gguf"}},
                   "fallback": {**RunConfigs.INKLING_CFG, "split_fallback": {"exe": "/opt/strata/engine/strata"}},
                   "deepseek": {"arch": "deepseek_v41", "exe": "component:strata-dsv41"},
                   "unreadable": {"args": ["--native", "/m/unreadable.bin"]}}
        paths = {}
        for name, cfg in configs.items():
            paths[name] = self.tmp / f"strata-{name}.json"
            paths[name].write_text("\ufeff" + json.dumps(cfg), encoding="utf-8")       # (Notepad's BOM, as the server reads it)
        return paths

    def test_a_server_on_the_scripted_engine_is_not_judged_by_its_config(self):
        """tools/packaging/smoke_terminal.py, the release build's smoke test, starts `strata serve --engine mock` with a config whose "exe" is a file
        called engine.exe. The scripted engine never starts it, so the hook on serve/server.py lets that one config through, in that server only."""
        tp = self.tp
        paths = self.server_configs()
        ns, seen, upstream_main, _rule = self.server()
        self.assertEqual((tp.config_refusal(self.smoke), tp.config_refusal(self.qwen)), ("train-engine", "train-engine"))
        self.assertIs(ns["main"].__wrapped__, upstream_main)
        mock_line = ["--engine", "mock", "--config", str(paths["smoke"]), "--port", "0"]
        self.assertEqual(ns["main"](mock_line, lifecycle_event="given on"), 7)
        self.assertEqual(seen.pop(), {"smoke": None, "qwen": "train-engine", "event": "given on", "shaped": "shaped"})        # its own config, and no other, while it runs
        self.assertEqual(tp.config_refusal(self.smoke), "train-engine")                 # and not after it ended
        ns["main"](["--engine=mock", f"--config={paths['smoke']}"])
        self.assertEqual(seen.pop()["smoke"], None)
        with mock.patch.object(sys, "argv", ["server.py", *mock_line]):                 # started as a program: the command line is sys.argv
            self.assertEqual(ns["main"](), 7)
        self.assertEqual(seen.pop()["smoke"], None)
        for line in (["--engine", "mock", "--conf", str(paths["smoke"])], ["--engine=mock", f"--confi={paths['smoke']}"]):     # a shortened --config is the same config
            self.assertEqual(ns["main"](line), 7, line)
            self.assertEqual(seen.pop()["smoke"], None, line)
        for name in ("qwen", "q4lite", "bare_hy4", "deepseek"):                         # any config on the scripted engine loads no weights; the shape rule's own check is quiet there
            self.assertEqual(ns["main"](["--engine", "mock", "--config", str(paths[name])]), 7, name)
            self.assertEqual(seen.pop()["smoke"], "train-engine", name)
        for line in (["--engine", "mock", "--config", str(self.tmp / "missing.json")], ["--engine", "mock"]):
            self.assertEqual(ns["main"](line), 7, line)
            self.assertEqual(seen.pop()["smoke"], "train-engine", line)
        def crashes(argv=None, flags=None):
            return 1 / 0 if argv else ((flags or {}).get("--engine"), (flags or {}).get("--config"))
        with self.assertRaises(ZeroDivisionError):                                      # a server that ends with an error leaves nothing behind
            tp.hook("server", crash := {"__name__": "serve.server", "main": crashes, "_main": crashes, "_autocorrect_shape_config": len}) or crash["main"](mock_line)
        self.assertEqual((tp.config_refusal(self.smoke), tp._scripted, tp._mock_servers), ("train-engine", [], []))

    def test_a_server_on_the_scripted_engine_does_not_serve_an_image_generation_section(self):
        """serve/server.py sets image generation up for every engine: on --engine mock too, a config with an "images" section came up ready with
        POST /v1/images/generations. So that section is judged before the scripted engine is let through, and the start ends with 2."""
        tp = self.tp
        paths = self.server_configs()
        ns, seen, _main, shape_rule = self.server()
        line_said = tp.server_line("train-images")
        self.assertIn("it carries an image generation section, which this release does not run", line_said)
        for name in ("images", "smoke_images"):
            before = paths[name].read_bytes()
            for line in (["--engine", "mock", "--config", str(paths[name]), "--port", "0"], ["--engine=mock", f"--config={paths[name]}"],
                         ["--engine", "mock", "--conf", str(paths[name])], ["--engine", "mock", f"--confi={paths[name]}"],
                         ["--engine", "mock", "--config", str(paths["smoke"]), "--config", str(paths[name])],
                         ["--engine", "mock", "--config", str(paths[name]), "--config", str(paths["smoke"])]):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(ns["main"](line), 2, (name, line))
                self.assertEqual(seen, [], (name, line))                                # upstream's main() was not entered: nothing was set up
                self.assertEqual(out.getvalue().strip(), line_said, (name, line))
            with mock.patch.object(sys, "argv", ["server.py", "--engine", "mock", "--config", str(paths[name])]), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns["main"](), 2, name)
            self.assertEqual((seen, paths[name].read_bytes()), ([], before), name)
        self.assertEqual((tp._scripted, tp._mock_servers), ([], []))
        # the same at the shape rule of a server that runs on the scripted engine: the engine is let through there, the section is not
        rule = ns["_autocorrect_shape_config"]
        tp._mock_servers.append(True)
        try:
            for name in ("images", "smoke_images"):
                with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as end:
                    rule(json.loads(paths[name].read_text(encoding="utf-8-sig")))
                self.assertEqual((end.exception.code, out.getvalue().strip()), (2, line_said), name)
            for name in ("smoke", "qwen", "bare_hy4"):
                self.assertEqual(rule(json.loads(paths[name].read_text(encoding="utf-8-sig"))), "shaped", name)
        finally:
            tp._mock_servers.clear()
        # the release's smoke test (tools/packaging/smoke_terminal.py) starts the scripted engine with this config: it has no such section, and still starts
        smoke_py = (REPO / "tools" / "packaging" / "smoke_terminal.py").read_text(encoding="utf-8")
        self.assertIn('"--engine", "mock"', smoke_py)
        self.assertNotIn('"images"', smoke_py)                                          # (should upstream's smoke test ever write one, the release's smoke test would stop: look here first)
        self.assertEqual(sorted(self.smoke), ["args", "exe", "model_name", "tokenizer"])
        self.assertEqual(ns["main"](["--engine", "mock", "--config", str(paths["smoke"]), "--port", "0"]), 7)
        self.assertEqual(seen.pop()["smoke"], None)
        self.use({**wolf(), "start_excluded": "allow"})                                 # what is installed may start: the server is upstream's again
        self.assertEqual(ns["main"](["--engine", "mock", "--config", str(paths["images"])]), 7)

    def test_every_other_server_start_is_judged_before_upstreams_main_does_anything(self):
        """Upstream's main() moves a Qwen4 model to another engine and repairs a config BEFORE its own check, and fills in a missing engine AFTER
        it. So the hook judges the config first, also as the shape rule would rewrite it, and upstream's main() is not entered at all."""
        tp = self.tp
        paths = self.server_configs()
        ns, seen, _main, shape_rule = self.server()
        refused = {"smoke": "train-engine", "qwen": "train-engine", "q4lite": "train-arch", "bare_hy4": "train-arch", "images": "train-images", "fallback": "train-engine",
                   "deepseek": "arch"}
        for name, why in refused.items():
            before = paths[name].read_bytes()
            for line in (["--engine", "strata", "--config", str(paths[name])], ["--config", str(paths[name])], [f"--config={paths[name]}", "--port", "0"],
                         ["--engine", "strata", "--conf", str(paths[name])], [f"--confi={paths[name]}"],    # argparse takes a shortened option: the same config
                         ["--conf", str(paths["inkling"]), "--config", str(paths[name])], ["--config", str(paths["inkling"]), "--conf", str(paths[name])],
                         ["--engine", "mock", "--config", str(paths[name]), "--engine", "strata"],      # argparse keeps the last one
                         ["--engine", "remote", "--config", str(paths[name])],
                         ["--config", str(paths["inkling"]), "--config", str(paths[name])], ["--config", str(paths[name]), "--config", str(paths["inkling"])]):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(ns["main"](line), 2, (name, line))
                self.assertEqual(seen, [], (name, line))                                # upstream's main() was not entered: nothing moved, repaired or prepared
                self.assertEqual(out.getvalue().strip(), tp.server_line(why), (name, line))
            self.assertEqual(paths[name].read_bytes(), before, name)                    # the file is as it was
        self.assertIn("so the server stops here", tp.server_line("train-arch"))
        for name in ("inkling", "bare_inkling", "unreadable"):                           # the train's own, and a config only the server can report on
            for flag in ("--config", "--conf"):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(ns["main"](["--engine", "strata", flag, str(paths[name])]), 7, name)
                self.assertEqual((len(seen), out.getvalue()), (1, ""), name)
                seen.clear()
        with contextlib.redirect_stdout(io.StringIO()):                                  # another option that only begins like it is not --config
            self.assertEqual(ns["main"](["--engine", "strata", "--config", str(paths["inkling"]), "--port", str(paths["qwen"]), "--host", str(paths["qwen"])]), 7)
        seen.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ns["main"](["--config", str(self.tmp / "missing.json")]), 7)      # a file that is not there is the server's to report
            self.assertEqual(ns["main"]([]), 7)
        seen.clear()
        # the same judgement at the shape rule itself, for a config the lines above could not read as the server does
        rule = ns["_autocorrect_shape_config"]
        self.assertIs(rule.__wrapped__, shape_rule)
        for name in ("bare_hy4", "qwen", "images"):
            cfg = json.loads(paths[name].read_text(encoding="utf-8-sig"))
            with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as end:
                rule(cfg)
            self.assertEqual((end.exception.code, out.getvalue().strip()), (2, tp.server_line(refused[name])), name)
        self.assertEqual(rule(json.loads(paths["bare_inkling"].read_text(encoding="utf-8-sig"))), "shaped")
        self.assertEqual(rule(dict(RunConfigs.INKLING_CFG)), "shaped")
        tp.hook("server", ns)                                                            # the hook a second time wraps nothing twice
        self.assertIs(ns["_autocorrect_shape_config"], rule)
        self.use({**wolf(), "start_excluded": "allow"})                                 # what is installed may start: the server is upstream's again
        self.assertEqual(ns["main"](["--config", str(paths["qwen"])]), 7)

    def test_a_module_that_lost_what_a_hook_changes_is_an_error(self):
        """Upstream renames a function in a later version: the hook must not quietly do less. The bake's self-test then fails and no release is published."""
        for site in self.tp.HOOK_SITES:
            with self.assertRaises(self.tp.HookError) as stop:
                self.tp.hook(site["hook"], {"__name__": "a_module_upstream_changed"})
            self.assertIn("a_module_upstream_changed", str(stop.exception))
        with self.assertRaises(self.tp.HookError) as stop:
            self.tp.hook("retired", {"__name__": "m", "config_reason": len})
        self.assertIn("is_name", str(stop.exception))
        # serve/server.py's _main() builds the parser: the hook reads the option names there, to tell a shortened --conf. A _main() without them stops the hook
        both = lambda argv=None, flags=None: ((flags or {}).get("--config"), (flags or {}).get("--engine"))       # noqa: E731
        for inner, gone in ((lambda argv=None: 0, "--config"), (lambda argv=None, flags=None: (flags or {}).get("--config"), "--engine"),
                            (lambda argv=None, flags=None: (flags or {}).get("--engine"), "--config")):
            with self.assertRaises(self.tp.HookError) as stop:
                self.tp.hook("server", {"__name__": "serve.server", "main": both, "_main": inner, "_autocorrect_shape_config": len})
            self.assertIn(f"_main() no longer has the option {gone}", str(stop.exception))
        with self.assertRaises(self.tp.HookError) as stop:                              # and a server without _main at all
            self.tp.hook("server", {"__name__": "serve.server", "main": both, "_autocorrect_shape_config": len})
        self.assertIn("no longer has _main", str(stop.exception))
        self.assertEqual(self.tp.applied(), {})


# =================================================================================================== 3. a baked copy of terminal/
def bake(dst: Path, tp) -> Path:
    """The hook lines of `tools/fork/fork_release.py bake . --train wolf`, written by the bake's own inserter (fork_release._insert_hook) into a
    copy of terminal/ in `dst`, and nothing else of the bake: the policy file is put in place by the tests, so that the copy can first be tried
    without one, and the addresses, keys and data stay the tree's. (The whole bake, run as the release runs it, is test_fork_wolf_e2e.py.)"""
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "test_*.py", "tests", tp.POLICY_NAME)
    for folder in ("strata_control", "strata_cli", "serve", "tools", "data"):
        shutil.copytree(ROOT / folder, dst / folder, ignore=skip)
    for name in ("setup.py", "strata.py"):
        shutil.copy2(ROOT / name, dst / name)
    for site in tp.HOOK_SITES:
        path = tp.site_path(site, dst)
        path.write_bytes(fork_release._insert_hook(path.read_bytes(), site["where"], tp.hook_line(site["hook"]), site["file"]))
        assert tp.site_problem(site, dst) is None, site                # the bake writes the line where the module's own check looks for it
    return dst


MARK = "@@train-policy-test@@"
#: the hooks applied in the child that loads the catalog (BAKED): the modules that child loads, by itself or through the catalog
APPLIED_IN_BAKED = ["custom", "hy4_gguf", "mcp", "model_scan", "netpolicy", "retired", "setup"]
#: the start of every child script: argv[1] is the folder that holds strata_control (the baked copy, or the tree), argv[2] a temp folder of its own
CHILD_HEAD = r'''
import argparse, contextlib, email, importlib.util, io, json, sys, tempfile, types, urllib.request, urllib.response
from pathlib import Path
root, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(root))
MARK = "''' + MARK + r'''"
def result(data):
    sys.stdout.write("\n" + MARK + json.dumps(data, default=str) + "\n")
def quietly():
    return contextlib.redirect_stdout(sys.stderr)        # setup.py and the catalog print while they load
'''

#: what the hooked modules ARE in a process: every function (by its code) and class, the family tables, retired.py's sentences. Run on the tree
#: and on a copy with the hook lines and no policy file, the two answers have to be the same.
FINGERPRINT = CHILD_HEAD + r'''
import hashlib
from strata_control import hy4_gguf, model_scan, models, netpolicy, retired, train_policy
LINE_NAMES = ("_strata_train_policy", "_strata_sys", "_strata_pathlib")      # the names a hook line itself leaves in its module
from strata_cli import drafting_cmd, handover, route_move_cmd, tier_update_cmd
from strata_cli.launch import catalog as C, custom
with quietly():
    from serve import server
    cat = C.Catalog(src=root, root=work / "install", hardware={"ram_gb": 32.0, "gpus": []})
    strata = cat.strata
    setup = strata.setup_module()
    sys.path.append(str(root / "tools"))                 # the two tools are programs of tools/: loaded here as modules, by the names they import each other by
    import quantscope, strata_inspect
mcp = sys.modules[type(strata).__module__]
HOOKED = (retired, models, model_scan, netpolicy, hy4_gguf, handover, drafting_cmd, tier_update_cmd, route_move_cmd, custom, setup, server, mcp, quantscope, strata_inspect)
def function(v):
    v = getattr(v, "__func__", v)
    return ["function", v.__qualname__, v.__code__.co_firstlineno, hashlib.sha256(v.__code__.co_code).hexdigest()[:16], bool(getattr(v, "__train_policy__", None))]
def mark(key, v, texts):
    if isinstance(getattr(v, "__func__", v), types.FunctionType):
        return function(v)
    if isinstance(v, type):
        return ["class", v.__qualname__, sorted([k, function(x)] for k, x in vars(v).items() if isinstance(getattr(x, "__func__", x), types.FunctionType))]
    if isinstance(v, dict) and key.endswith("FAMILIES"):
        return ["families", sorted(map(str, v))]
    if texts and isinstance(v, str):
        return ["text", v]
    return None
out = {"modules": {}}
for mod in HOOKED:
    texts = mod is retired or mod is mcp                 # retired.py's sentences, and what the MCP server tells an assistant (INSTRUCTIONS)
    marks = {k: mark(k, v, texts) for k, v in vars(mod).items() if not k.startswith("__") and k not in LINE_NAMES}
    out["modules"][mod.__name__] = {k: v for k, v in marks.items() if v is not None}
out["wrapped"] = sorted(f"{m}.{k}" for m, marks in out["modules"].items() for k, v in marks.items() if v[0] == "function" and v[-1])
out["hook_names"] = sorted({k for mod in HOOKED for k in vars(mod) if k in LINE_NAMES})
out["lines_ran"] = sorted(mod.__name__ for mod in HOOKED if "_strata_train_policy" in vars(mod))
out["active"], out["applied"], out["pruned"] = train_policy.active(), train_policy.applied(), train_policy.pruned()
out["families"] = sorted(strata.tables()[1])
out["sizes"] = sorted(map(str, strata.tables()[0]))
out["tool_defs"] = hashlib.sha256(json.dumps(mcp.tool_defs(*strata.tables()[:3]), sort_keys=True, default=str).encode()).hexdigest()      # what an assistant is shown
out["guards"] = [type(h).__name__ for h in netpolicy.build_opener().handlers if type(h).__name__ == "TrainGuard"]
result(out)
'''

#: the baked copy as a Terminal uses it: the launch catalog, the recommendation, the refusals, the download guard
BAKED = CHILD_HEAD + r'''
from strata_control import hy4_gguf, model_scan, netpolicy, retired, train_policy as tp, transfer
from strata_cli.launch import catalog as C
out = {"recommend": {}, "resolve": {}, "configs": {}, "fetch": {}}
with quietly():
    cat = C.Catalog(src=root, root=work / "install", hardware=dict(tp.SELFTEST_COMPUTERS[0][1]))
    strata = cat.strata
    setup = strata.setup_module()
    mcp = sys.modules[type(strata).__module__]
    out["families"] = sorted(strata.tables()[1])
    out["own_families"] = sorted(strata.own_families())
    out["tables"] = {f"{m.__name__.rsplit('.', 1)[-1]}.{k}": sorted(v) for m in (setup, mcp) for k, v in vars(m).items() if k.endswith("FAMILIES") and isinstance(v, dict)}
    out["sizes"] = {f: list(strata.sizes_of(strata.tables()[0], f)) for f in out["families"]}
    out["size_table"] = sorted(map(str, strata.tables()[0]))
    out["unknown"] = {}
    for model in ("nosuch", "Q2_O", "Gyro", "Q4_K_M"):
        try:
            out["unknown"][model] = [str(x) for x in cat.resolve(model, None)][:2]
        except ValueError as exc:
            out["unknown"][model] = str(exc)
    out["hy4_names"] = [b for b in hy4_gguf.BUILDS if hy4_gguf.canonical(b) is not None]
    out["instructions"] = mcp.INSTRUCTIONS
    for label, hw in tp.SELFTEST_COMPUTERS:
        hw = dict(hw, disk_free_gb=500.0)
        rec, launch = strata.recommend(hw), cat.recommendation(hw)
        out["recommend"][label] = {"family": rec.get("family"), "model": rec.get("model"), "why": rec.get("why"), "launch": [launch.get("family"), launch.get("model")],
                                   "listed": sorted({str(f.get("family")) for f in strata.model_table(hw)}), "rows": sorted({str(r.family) for r in cat.rows(hw)})}
    for model, family in (("sq-15", None), ("ud-q4_k_xl", None), ("ultra", None), ("compact", "nemochonk"), ("q2_0", None), ("q2_0", "qwen"), ("ultra", "qwen4-35b-a3b")):
        try:
            out["resolve"][f"{model} {family}"] = [str(x) for x in cat.resolve(model, family)][:2]
        except Exception as exc:
            out["resolve"][f"{model} {family}"] = {"error": str(exc)}
    tools = mcp.Tools(strata)
    out["install_plan"] = {}
    for family, model in (("qwen", "Q2_0"), ("hy4-flash", None), (None, "Q2_0"), ("a-family-of-next-year", None)):
        try:
            tools.install_plan(family, model, None, None, None, None, None, None, None, None, None)
            out["install_plan"][f"{family} {model}"] = "planned"
        except mcp.ToolError as exc:
            out["install_plan"][f"{family} {model}"] = str(exc)
    out["visible"] = sorted(k for k in vars(mcp.Strata) if k.endswith("_visible") and getattr(strata, k)())
    out["scan"] = sorted({str(s.get("family")) for s in model_scan.build_sets()})
    pruned_at_load = tp.pruned()
    # the catalog's own two layers, with setup.py's pruning out of the way.  1: tables() on a catalog whose setup.py still holds every family
    class Unpruned:
        def setup_module(self):
            return types.SimpleNamespace(MODELS={"Q2_0": {"ram_gb": 32}, "UD-Q4_K_XL": {"families": ("unsloth",)}, "SQ-TEST": {"families": ("unsloth", "inkling-2-mini")}},
                                         FAMILIES={"qwen": {"title": "Qwen"}, "unsloth": {"title": "Unsloth"}}, CONTEXTS=[32768])
        def own_families(self):
            return {"qwen36": {"title": "Qwen3.6"}, "hy4-flash": {"title": "Hy4-Flash"}, "inkling-2-mini": {"title": "Inkling-2-Mini"}, "nemochonk": {"title": "NemoChonk"}}
    models, fams, contexts, source = mcp.Strata.tables(Unpruned())
    out["direct"] = {"tables": [sorted(models), sorted(fams), contexts, source]}
    # 2: setup_module() for a setup.py whose tables hold other families when the catalog takes it (they are put back into the loaded one here)
    put_back = {"FAMILIES": "qwen", "HY4_FAMILIES": "hy4-flash", "QWEN4_FAMILIES": "qwen4-35b-a3b"}
    for table, fid in put_back.items():
        getattr(setup, table)[fid] = {"title": "put back by the test"}
    again = strata.setup_module()
    out["direct"]["setup_module"] = {"same": again is setup, "tables": {table: sorted(getattr(setup, table)) for table in put_back}}
    for table, fid in put_back.items():                  # (a hook that did not take them out must not change the rest of this child)
        getattr(setup, table).pop(fid, None)

configs = {"qwen": {"exe": str(root / "engine" / "strata"), "model_name": "qwen3.8-flash-next-q2_0", "args": ["--pack", "/models/q2_0.pack"]},
           "inkling": {"arch": "inkling2_loop", "exe": "component:strata-inkling", "model_name": "inkling-2-mini-sq-15", "args": ["--native", "/models/inkling-2-mini/Inkling-2-Mini-SQ-15.strata"]},
           "nemochonk": {"arch": "nemochonk", "exe": "component:strata-nemochonk", "model_name": "nemochonk-ultra"}}
for name, cfg in configs.items():
    path = work / f"strata-{cfg['model_name']}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    why = retired.config_reason(cfg)
    out["configs"][name] = {"reason": why, "file": retired.config_file_reason(path), "said": retired.refusal(cfg, retired.title(cfg, path)) if why else None,
                            "server": retired.server_line(why) if why else None}
out["names"] = {word: retired.is_name(word) for word in ("qwen", "hy4-flash", "ling-3.2-air", "ornith", "qwen36", "deepseek41", "inkling-2-mini", "nemochonk", "SQ-15", "Ultra")}
out["not_offered"] = retired.NOT_OFFERED

class FakeWeb(urllib.request.BaseHandler):
    handler_order = 100
    asked = []
    def _answer(self, req):
        FakeWeb.asked.append(req.full_url)
        answer = urllib.response.addinfourl(io.BytesIO(b"body"), email.message_from_string("Content-Length: 4\n\n"), req.full_url, 200)
        answer.msg = "OK"
        return answer
    http_open = https_open = _answer
opener = netpolicy.build_opener(FakeWeb())
for url in json.loads(sys.argv[3]):
    try:
        opener.open(url, timeout=5).read()
        out["fetch"][url] = "sent"
    except tp._refusal_type() as exc:
        out["fetch"][url] = "refused: " + str(exc)
out["asked"] = list(FakeWeb.asked)
out["guards"] = {"netpolicy.build_opener": [type(h).__name__ for h in netpolicy.build_opener().handlers].count("TrainGuard"),
                 "transfer._opener": [type(h).__name__ for h in transfer._opener.handlers].count("TrainGuard")}
for label, fetch in (("netpolicy.urlopen", lambda u: netpolicy.urlopen(u, timeout=5)), ("transfer._opener", lambda u: transfer._opener.open(u, timeout=5))):
    try:                                                 # the real openers, with an address that is refused before a connection is opened
        fetch("https://huggingface.co/tencent/Hy4-flash/resolve/main/tokenizer.json")
        out["fetch"][label] = "sent"
    except tp._refusal_type() as exc:
        out["fetch"][label] = "refused: " + str(exc)

out["applied"], out["pruned"] = tp.applied(), pruned_at_load
result(out)
'''

#: setup.py as the PROGRAM (`python setup.py ...`, what `strata launch` runs to install): its own body with the hook line, and upstream's main()
#: replaced by a note of the call BEFORE the hook wraps it, so that nothing is installed. Any use of the network is an error.
PROGRAM = CHILD_HEAD + r'''
import socket
from strata_control import netpolicy, train_policy as tp
def no_network(*a, **k):
    raise AssertionError("the network was used")
socket.socket.connect = no_network
socket.create_connection = no_network
netpolicy.urlopen = no_network
text = (root / "setup.py").read_text(encoding="utf-8")
head, _tail = text.split(tp.hook_line("setup"), 1)
ns = {"__name__": "__main__", "__file__": str(root / "setup.py")}
with quietly():
    exec(compile(head, str(root / "setup.py"), "exec"), ns)
reached, fed, said_by_setup = [], [], []
upstream_main = ns["main"]
tp.standin_main(ns, reached)                               # a main() that only notes the command line it is reached with, and names what upstream's names
ns["mac_control_setup"] = lambda a: "upstream's own"       # (--check is upstream's to answer: it looks at the Mac and stops before any choice)
ns["feed_models_setup"] = lambda feed=None, fetch=True: fed.append((feed, fetch))        # upstream's would read the signed feed and ADD families to the tables
ns["_urlopen"] = no_network
plain = dict(ns)                                           # setup.py before the hook, for the guards on main() below
exec(tp.hook_line("setup"), ns)
out = {"runs": [], "calls": {}, "wrapped": sorted(k for k, v in ns.items() if getattr(v, "__train_policy__", None))}
def run(fn, argv=()):
    reached.clear()
    old, sys.argv = sys.argv, ["setup.py", *argv]
    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            try:
                code = fn()
            except SystemExit as stop:
                code = f"exit {stop.code}"
            except Exception as exc:                       # (upstream's own function, entered where the hook should have stopped: the test says which)
                code = f"{type(exc).__name__}: {exc}"
    finally:
        sys.argv = old
    return {"argv": list(argv), "code": code, "reached": [list(r) for r in reached], "said": said.getvalue().strip()}
for argv in json.loads(sys.argv[3]):
    out["runs"].append(run(ns["main"], argv))
a = argparse.Namespace
out["calls"]["menu, nothing named"] = run(lambda: ns["menu_families"](False), ["--yes"])
out["calls"]["menu, family named"] = run(lambda: ns["menu_families"](False), ["--yes", "--family", "inkling-2-mini"])
for name in sorted(k for k in ns if k.startswith("install_") and getattr(ns[k], "__train_policy__", None)):
    out["calls"][name] = run(lambda: ns[name](a(family="qwen"), "qwen"))
for name in ("intel_control_setup", "prepare_pack_only"):
    out["calls"][name + " qwen"] = run(lambda: ns[name](a(family="qwen")))
    out["calls"][name + " nothing"] = run(lambda: ns[name](a(family=None)))
out["calls"]["mac_setup"] = run(lambda: ns["mac_setup"](["--yes"]))
out["calls"]["sycl_setup"] = run(lambda: ns["sycl_setup"](["--backend", "sycl", "--yes"]))
out["calls"]["mac_control_setup nothing"] = run(lambda: ns["mac_control_setup"](a(family=None, check=False, yes=False)))
out["calls"]["mac_control_setup nothing, --yes"] = run(lambda: ns["mac_control_setup"](a(family=None, check=False, yes=True)))
out["calls"]["mac_control_setup qwen"] = run(lambda: ns["mac_control_setup"](a(family="qwen", check=False, yes=True)))
out["calls"]["mac_control_setup --check"] = run(lambda: ns["mac_control_setup"](a(family=None, check=True)))
out["calls"]["feed_models_setup"] = run(lambda: ns["feed_models_setup"]())
out["calls"]["feed_models_setup, a feed named"] = run(lambda: ns["feed_models_setup"]("https://example.com/strata-feed.json", True))
out["fed"] = list(fed)
out["title"] = run(lambda: ns["say"]("Strata - Qwen3.8-Flash-Next on a normal PC (CPU + NVIDIA GPU)"))["said"]
out["other_lines"] = run(lambda: ns["say"]("  [1/7] Checking this computer"))["said"]
out["calls"]["setup_images"] = run(lambda: ns["setup_images"](a(images="qwen-image"), {}, False, work))
# `--check` on a PC: upstream's main() judges every size of its main engine's models for this PC and lists them, whichever --family is named
out["main_engine_sizes"] = list(ns["MODELS"])
card = {"index": 0, "name": "NVIDIA 24 GB", "vram_gb": 24.0, "arch": "89", "driver": "580.65"}
for size in ("Q2_0", "IQ1_M", "UD-Q4_K_XL", "NVFP4", "no-such-size"):
    out["calls"]["size check " + size] = run(lambda: ns["model_fit_label"](size, 64.0, card), ["--check"])
out["calls"]["size check, family named"] = run(lambda: ns["model_fit_label"]("Q2_0", 64.0, card), ["--check", "--family", "inkling-2-mini"])
# the RAM lines of a PC, in upstream's own words (sys.argv[4], written out in the test: not put together from the module's pieces), on the screen and
# in the event stream of --output jsonl
ram = json.loads(sys.argv[4])
out["ram_in_main"] = [w for w in ram["pieces"] if w in tp._code_names(upstream_main)]
out["ram_pieces"] = list(tp._PC_RAM)
events = io.StringIO()
ns["_JSONL"].append(events)
try:
    out["calls"]["ram line"] = run(lambda: ns["confirm_risk"](ram["warning"], False, True, ram["stop"], ram["hint"]))
    out["calls"]["ram line, asked for"] = run(lambda: ns["confirm_risk"](ram["warning"], True, True, ram["stop"], ram["hint"]))
    out["calls"]["another risk"] = run(lambda: ns["confirm_risk"]("Q2_0 needs 38 GB", True, True, "stopped", question="  Go on?"))
    out["calls"]["ram line of the check"] = run(lambda: ns["warn"](ram["less"]))
    out["calls"]["ram line of the check, low-RAM mode"] = run(lambda: ns["ok"](ram["less"] + ram["low"]))
    out["calls"]["another warning"] = run(lambda: ns["warn"]("less than 12 GB of VRAM: Strata will run, but most experts stay on the CPU and it will be slow"))
    out["calls"]["another ok line"] = run(lambda: ns["ok"]("RAM: 64 GB"))
finally:
    ns["_JSONL"].remove(events)
out["ram_events"] = [json.loads(l) for l in events.getvalue().splitlines()]
out["tables_whole"] = sorted(ns["FAMILIES"]) + sorted(ns["HY4_FAMILIES"])
out["applied"], out["pruned"] = tp.applied(), tp.pruned()

# the hook reads main() itself: where it goes through, what it calls, the options it has, the title it prints.  Each change upstream could make stops the hook.
def variant(drop=(), add=(), give=()):
    v = dict(plain)
    for name in give:
        v[name] = lambda *a, **k: 0
    names = [n for n in sorted(tp._code_names(plain["main"])) if not any(n == d or (d.endswith("*") and n.startswith(d[:-1])) for d in drop)] + list(add)
    idents = [n for n in names if n.isidentifier() and n in v]
    words = [n for n in names if not n.isidentifier()]
    source = ("def main():\n    _train_policy_reached.append(list(sys.argv[1:]))\n    if _train_policy_reached is None:\n        return ("
              + "".join(n + ", " for n in idents) + "".join(repr(w) + ", " for w in words) + ")\n    return 0\n")
    exec(compile(source, "<a main() upstream changed>", "exec"), v)
    try:
        tp.hook("setup", v)
    except tp.HookError as exc:
        return str(exc)
    return None
out["main"] = {"upstream's own": tp.setup_main_problem({**plain, "main": upstream_main}), "the stand-in": tp.setup_main_problem(plain), "as it is": variant(),
               "no menu": variant(drop=("menu_families",)), "no mac setup": variant(drop=("mac_control_setup",)), "no pack-only path": variant(drop=("prepare_pack_only",)),
               "a new setup": variant(add=("glm_setup",), give=("glm_setup",)), "a new installer": variant(add=("install_glm5",), give=("install_glm5",)),
               "no title": variant(drop=(" on a normal PC*",)), "another title": variant(drop=("Qwen3.8-Flash-Next",)),
               "no size check": variant(drop=("model_fit_label",)), "no risk question": variant(drop=("confirm_risk",)), "another RAM line": variant(drop=(" GB - the smallest model*",)),
               "another reason in the RAM warning": variant(drop=(" GB: Strata keeps all of*",)), "another RAM hint": variant(drop=("Strata keeps all of the model's experts*",)),
               "a RAM hint with a word more": variant(drop=("Strata keeps all of the model's experts*",), add=(ram["hint"] + " (or more)",)),
               "another RAM line of the check": variant(drop=(" GB the smallest model needs)",)), "another start of that line": variant(drop=(" GB (less than the ",)),
               "no --inspect": variant(drop=("--inspect",)), "no --family": variant(drop=("--family",)), "no --update-tier": variant(drop=("--update-tier",)),
               "not a function": tp.setup_main_problem({**plain, "main": None})}
changed = dict(plain)
changed["install_qwen4"] = lambda args, fam, *rest: 0       # an installer that no longer takes (a, family, ...): the hook could not refuse a family there
try:
    tp.hook("setup", changed)
    out["main"]["an installer with other parameters"] = None
except tp.HookError as exc:
    out["main"]["an installer with other parameters"] = str(exc)
out["options"] = sorted(n for n in tp._code_names(upstream_main) if n.startswith("--"))
result(out)
'''

#: setup.py's RAM lines of a PC under the policy file that is in the copy: upstream's words (argv[3]) through the hooked confirm_risk, warn and ok
RAM_LINES = CHILD_HEAD + r'''
from strata_control import train_policy as tp
text = (root / "setup.py").read_text(encoding="utf-8")
head, _tail = text.split(tp.hook_line("setup"), 1)
ns = {"__name__": "__main__", "__file__": str(root / "setup.py")}
with quietly():
    exec(compile(head, str(root / "setup.py"), "exec"), ns)
tp.standin_main(ns, [])
exec(tp.hook_line("setup"), ns)
def said(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            fn(*args)
        except SystemExit as stop:
            out.write(f"exit {stop.code}")
    return out.getvalue()
ram = json.loads(sys.argv[3])
result({"offered": sorted(tp.families()), "stop": said(ns["confirm_risk"], ram["warning"], False, True, ram["stop"], ram["hint"]),
        "less": said(ns["warn"], ram["less"]), "low": said(ns["ok"], ram["less"] + ram["low"])})
'''

#: Inkling-2-Mini's drafter in the baked copy: setup's own fetch with its downloader replaced by a note of the call, and what `strata drafting` asks for
DRAFTER = CHILD_HEAD + r'''
from strata_control import train_policy as tp
from strata_cli import drafting_cmd
from strata_cli.launch import catalog as C
with quietly():
    setup = C.Catalog(src=root, root=work / "install", hardware={"ram_gb": 32.0, "gpus": []}).strata.setup_module()
fetched = []
def inkling_fetch(a, name, folder, own):
    fetched.append(name)
    return Path(folder) / name
setup.inkling_fetch = inkling_fetch
folder = work / "models" / "inkling-2-mini"
folder.mkdir(parents=True, exist_ok=True)
config = work / "strata-inkling-2-mini-sq-15.json"
config.write_text(json.dumps({"arch": "inkling2_loop", "exe": "component:strata-inkling", "args": ["--native", str(folder / "Inkling-2-Mini-SQ-15.strata")]}), encoding="utf-8")
with quietly():
    got = setup.inkling_fetch_dflash2(argparse.Namespace(gguf_dir=None), folder, False)
missing = drafting_cmd._inkling_missing_drafter(argparse.Namespace(config=str(config), mode=None))
result({"allowed": tp.inkling_drafter_allowed(), "fetched": fetched, "returned": None if got is None else Path(got).name, "asks": missing is not None})
'''


class BakedCopy(unittest.TestCase):
    """A copy of terminal/ with the hook lines in place, in a temp folder: first without a policy file, then with Wolf's. Every check of the
    copy runs in a child process (a hook changes its module for the whole process); the children run once, in setUpClass."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.work = Path(cls._tmp.name).resolve()
        cls.tp = load_module("train_policy_for_the_baked_copy")
        cls.copy = bake(cls.work / "terminal", cls.tp)
        # the words of the Wolf policy, for the checks of what the copy's programs said (names_left_out, server_line).  cls.tp reads no policy (the tree has
        # none beside the module), and with no policy names_left_out() finds nothing in any text
        cls.words = load_module("train_policy_with_the_wolf_words")
        cls.words.POLICY_FILE = WOLF_POLICY
        assert cls.words.names_left_out("Qwen3.8-Flash-Next and the Coder") == ["Qwen", "the Coder"] and not cls.tp.active()
        cls.policy_file = cls.copy / "strata_control" / cls.tp.POLICY_NAME
        cls.tree_is_baked = (ROOT / "strata_control" / cls.tp.POLICY_NAME).exists()
        # 1. no policy file
        cls.tree = None if cls.tree_is_baked else cls.result(FINGERPRINT, root=ROOT)
        cls.without = cls.result(FINGERPRINT)
        cls.gate_without = [cls.child("-m", "strata_control.train_policy", "--selftest", "--expect", expect) for expect in ("none", "wolf")]
        # 2. Wolf's policy file, as the bake step copies it
        shutil.copyfile(WOLF_POLICY, cls.policy_file)
        cls.gate = cls.child("-m", "strata_control.train_policy", "--selftest", "--expect", "wolf")
        cls.baked = cls.result(BAKED, json.dumps(cls.addresses()))
        cls.program = cls.result(PROGRAM, json.dumps(cls.COMMANDS), json.dumps(cls.UPSTREAMS_RAM))

    # ---- the children
    @classmethod
    def child(cls, *args, stdin: str | None = None, **more_env) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("STRATA_INKLING_", "STRATA_NEMOCHONK_"))}        # (a developer's own mirror would change what is fetched from where)
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", **more_env)
        return subprocess.run([sys.executable, *args], cwd=cls.copy, env=env, input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)

    @classmethod
    def result(cls, script: str, *args, root: Path | None = None) -> dict:
        """Run one child script on the copy (or on `root`) and return what it handed to result()."""
        path = cls.work / "child.py"
        path.write_text(script, encoding="utf-8")
        own = tempfile.mkdtemp(dir=cls.work)
        done = cls.child(str(path), str(root or cls.copy), own, *args)
        line = next((l for l in done.stdout.splitlines() if l.startswith(MARK)), None)
        if done.returncode != 0 or line is None:
            raise AssertionError(f"the child process ended with {done.returncode}:\n{done.stderr[-4000:]}\n{done.stdout[-1000:]}")
        return json.loads(line[len(MARK):])

    #: `python setup.py ...` command lines that are refused: exit code 2, and upstream's main() is never entered
    REFUSED = [
        ["--family", "qwen", "--model", "q2_0", "--yes"],
        ["--family", "qwen", "--model", "q2_0", "--plan"],
        ["--family=unsloth", "--model", "UD-Q4_K_XL", "--yes"],
        ["--family", "qwen36", "--yes"],
        ["--family", "ornith", "--yes"],
        ["--family", "qwen4-35b-a3b", "--model", "Ultra", "--yes"],
        ["--family", "hy4-flash", "--yes"],
        ["--family", "ling-3.2-air", "--yes"],
        ["--family", "deepseek41", "--yes"],
        ["--model", "q2_0", "--yes"],
        ["--model", "Balanced", "--yes"],
        ["--images", "qwen-image", "--family", INKLING, "--model", "SQ-15", "--yes"],
        # setup's argparse keeps the LAST of an option given twice, and takes a shortened option: every --family the line carries has to be the train's
        ["--family", INKLING, "--family", "qwen", "--model", "q2_0", "--yes"],
        ["--family", "qwen", "--family", INKLING, "--model", "SQ-15", "--yes"],
        [f"--family={INKLING}", "--family=qwen36"],
        ["--family", INKLING, "--fam", "qwen"],
        [f"--family={INKLING}", "--famil=unsloth"],
        ["--fam", "qwen"],
        ["--fa", "qwen", "--yes"],
        ["--famil", "qwen", "--yes"],
        ["--famil=hy4-flash"],
        ["--model", "SQ-15", "--fami", "ornith"],
        ["--family", INKLING, "--model", "SQ-15", "--images", "no", "--images", "qwen-image"],
        ["--family", INKLING, "--model", "SQ-15", "--imag=qwen-image"],
        # the switches for an installed model of one family, which read their own download sources, and the tool that judges files for other families
        ["--update-tier", "strata-qwen4-35b-a3b-ultra.json"],
        ["--update-tier=strata-qwen4-35b-a3b-ultra.json", "--yes"],
        ["--refresh-draft-layer", "strata-qwen4-35b-a3b-ultra.json"],
        ["--move-to-main", "strata-qwen4-35b-a3b-compact.json"],
        ["--move-to", "strata-qwen4-35b-a3b-compact.json"],
        ["--inspect", "hf:unsloth/Qwen3.8-Flash-Next-GGUF"],
        ["--inspect=ms:ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "IQ3_S"],
    ]
    #: and the ones that reach upstream's main(): (argv, the command line it is reached with)
    REACHED = [
        (["--family", INKLING, "--model", "SQ-15", "--yes"], None),             # a named family: the command line as it was
        (["--family", NEMOCHONK, "--model", "Ultra", "--yes"], None),
        (["--model", "Ultra", "--yes"], ["--model", "Ultra", "--yes", "--family", NEMOCHONK]),          # upstream gives this size to Qwen4 first
        (["--model", "ud-q4_k_xl", "--yes"], ["--model", "ud-q4_k_xl", "--yes", "--family", INKLING]),  # and this one to Unsloth's Qwen
        (["--model", "sq-10"], ["--model", "sq-10", "--family", INKLING]),
        (["--images", "no", "--family", INKLING, "--model", "SQ-15"], None),
        (["--update"], None),                                                   # (not a short --update-tier: it is an option of its own)
        (["--fam", INKLING, "--model", "SQ-15"], ["--family", INKLING, "--model", "SQ-15"]),            # a shortened option is written out, for every later reader
        ([f"--famil={NEMOCHONK}", "--model", "Ultra"], [f"--family={NEMOCHONK}", "--model", "Ultra"]),
        (["--family", NEMOCHONK, "--family", INKLING, "--model", "SQ-15"], None),
        (["--check"], None),
    ]
    COMMANDS = REFUSED + [argv for argv, _reached in REACHED]

    GOOD = 5                                            # the first five addresses are the train's (the last two of them: Inkling's drafter); the rest are refused

    @classmethod
    def addresses(cls) -> list:
        return [hf(inkling_family.STRATA_REPO, "Inkling-2-Mini-SQ-15.strata", inkling_family.STRATA_PACK_COMMIT), hf(nemochonk_family.HF_REPO, "NemoChonk-Nano-95B-A7B-Ultra.strata"),
                "https://github.com/kingdonb/Strata/releases/download/wolf/strata-feed.json", *Addresses.DRAFTER, *(url for _kind, url in Addresses.OTHERS)]

    # ---- 1. no policy file
    def test_1_the_hook_lines_without_a_policy_file_change_nothing(self):
        without = self.without
        self.assertFalse(without["active"])
        self.assertEqual((without["applied"], without["pruned"], without["wrapped"], without["guards"]), ({}, {}, [], []))
        self.assertEqual(without["hook_names"], ["_strata_pathlib", "_strata_sys", "_strata_train_policy"])     # the lines did run: these are the names they leave behind
        self.assertEqual(len(without["lines_ran"]), len(self.tp.HOOK_SITES), without["lines_ran"])                # in every one of the hooked files
        for fam in ("qwen", "qwen36", "qwen4-35b-a3b", "hy4-flash", "ling-3.2-air", INKLING, NEMOCHONK):
            self.assertIn(fam, without["families"])
        if self.tree is None:
            self.skipTest("this checkout is baked: there is no tree without a policy to compare with")
        self.assertEqual(self.tree["hook_names"], [])
        self.assertEqual(without["families"], self.tree["families"])
        self.assertEqual(without["sizes"], self.tree["sizes"])
        self.assertEqual(without["tool_defs"], self.tree["tool_defs"])          # what the MCP server shows an assistant, word for word
        self.assertEqual(len(self.tree["modules"]), len(self.tp.HOOK_SITES))
        self.assertEqual(sorted(without["modules"]), sorted(self.tree["modules"]))
        for module, marks in self.tree["modules"].items():                     # every function (the same code at the same line), class, family table and sentence
            self.assertGreater(len(marks), 3, module)
            self.assertEqual(without["modules"][module], marks, module)

    def test_1_the_release_gate_tells_no_policy_from_the_trains(self):
        none, wolf_expected = self.gate_without
        self.assertEqual((none.returncode, none.stdout.strip()), (0, "ok    this Terminal has no train policy"), none.stderr)
        self.assertEqual(wolf_expected.returncode, 1, wolf_expected.stdout)
        self.assertIn("FAIL", wolf_expected.stdout)

    # ---- 2. the policy's self-test, the release gate
    def test_2_the_self_test_passes_in_the_baked_copy(self):
        lines = self.gate.stdout.strip().splitlines()
        self.assertEqual(self.gate.returncode, 0, self.gate.stdout + self.gate.stderr[-2000:])
        self.assertEqual(lines[-1], "train policy self-test: passed (wolf)")
        self.assertEqual([l for l in lines[:-1] if not l.startswith("ok    ")], [])
        for site in self.tp.HOOK_SITES:
            self.assertIn(f"ok    the hook line is in {site['file']}", lines)
        for about in ("fail closed:", "names:", "run configs:", "own files and the scan:", "downloads:", "the scripted engine", "hand-over:", "Inkling's drafter:", "`strata drafting`:",
                      "one family's own commands and names", "the tools that fetch by themselves:", "the catalog loads", "the catalog offers exactly", "what an assistant is told",
                      "installs:", "a model of another family that is still on the disk:", "setup.py as a program:",
                      "the recommendation for a 16 GB NVIDIA card", "the recommendation for a 24 GB NVIDIA card", "the recommendation for a 32 GB NVIDIA card",
                      "the recommendation for an Apple Silicon Mac", "the recommendation for a PC with no graphics card"):
            self.assertEqual(len([l for l in lines if l.startswith("ok    " + about)]), 1, about)
        self.assertEqual(len(lines), 1 + len(self.tp.HOOK_SITES) + 22 + 1, self.gate.stdout)       # the train, a line for each hooked file, the checks above, the result
        # the gate's own words name no model the train leaves out (the path of a hooked file, strata_control/hy4_gguf.py, is not a name given to a reader)
        self.assertEqual(self.words.names_left_out("\n".join(l for l in lines if not l.startswith("ok    the hook line is in "))), [])

    def test_2_the_self_test_fails_for_another_train_a_missing_hook_line_and_a_policy_that_only_logs(self):
        other = self.child("-m", "strata_control.train_policy", "--selftest", "--expect", "mbp-rtx")
        self.assertEqual(other.returncode, 1, other.stdout)
        handover = self.tp.site_path(next(s for s in self.tp.HOOK_SITES if s["hook"] == "handover"), self.copy)
        kept, policy = handover.read_text(encoding="utf-8"), self.policy_file.read_text(encoding="utf-8")
        try:
            handover.write_text(kept.replace(self.tp.hook_line("handover") + "\n", ""), encoding="utf-8")
            done = self.child("-m", "strata_control.train_policy", "--selftest", "--expect", "wolf")
            self.assertEqual(done.returncode, 1, done.stdout)
            failed = [l for l in done.stdout.splitlines() if l.startswith("FAIL")]
            self.assertEqual(len(failed), 2, done.stdout)                       # the line is not there, and the hand-over is not guarded: nothing else fails
            self.assertTrue(failed[0].startswith("FAIL  the hook line is in terminal/strata_cli/handover.py"), failed)
            self.assertTrue(failed[1].startswith("FAIL  hand-over"), failed)
            self.assertTrue(done.stdout.strip().endswith("train policy self-test: FAILED, 2 check(s) (wolf)"), done.stdout)
            # the line is there and the function the hook changes was renamed upstream: found from the file's text, and by the check of what it does
            handover.write_text(kept.replace("def find_target(", "def find_newer_target("), encoding="utf-8")
            done = self.child("-m", "strata_control.train_policy", "--selftest", "--expect", "wolf")
            self.assertEqual(done.returncode, 1, done.stdout)
            failed = [l for l in done.stdout.splitlines() if l.startswith("FAIL")]
            self.assertTrue(failed and failed[0].startswith("FAIL  the hook line is in terminal/strata_cli/handover.py"), done.stdout)
            self.assertIn("it no longer has find_target", failed[0])
            handover.write_text(kept, encoding="utf-8")
            self.policy_file.write_text(json.dumps({**wolf(), "network": {**wolf()["network"], "mode": "log"}}), encoding="utf-8")
            done = self.child("-m", "strata_control.train_policy", "--selftest", "--expect", "wolf")
            self.assertEqual(done.returncode, 1, done.stdout)
            self.assertEqual([l[:16] for l in done.stdout.splitlines() if l.startswith("FAIL")], ["FAIL  downloads:"], done.stdout)
            allowed = self.child("-m", "strata_control.train_policy", "--selftest", "--expect", "wolf", "--allow-log")
            self.assertEqual(allowed.returncode, 0, allowed.stdout)
            self.policy_file.write_text(policy[:300], encoding="utf-8")         # a damaged file: 2, and every hooked module refuses to load
            broken = self.child("-m", "strata_control.train_policy", "--selftest", "--expect", "wolf")
            self.assertEqual(broken.returncode, 2, broken.stdout)
            stopped = self.child("-c", "import strata_control.retired")
            self.assertEqual(stopped.returncode, 1, stopped.stderr)
            self.assertEqual(len(stopped.stderr.strip().splitlines()), 1, stopped.stderr)       # the sentence alone: no traceback
            self.assertTrue(stopped.stderr.startswith("strata: The release policy of this Strata ("), stopped.stderr)
            self.assertIn("cannot be used", stopped.stderr)
            # a place in upstream's code that imports a hooked module inside `try: ... except Exception:` must not go on without its check
            swallowed = self.child("-c", "try:\n    import strata_control.retired\nexcept Exception:\n    print('went on without the check')")
            self.assertEqual((swallowed.returncode, swallowed.stdout), (1, ""), swallowed.stderr)
            for program in ("strata.py", "setup.py"):
                ended = self.child(str(self.copy / program), "--version")
                self.assertNotEqual(ended.returncode, 0, program)
                self.assertNotIn("Traceback", ended.stderr, program)
                self.assertIn("The release policy of this Strata (", ended.stdout + ended.stderr, program)
            self.policy_file.write_bytes(b"\xff\xfe{}")                         # not UTF-8 text: the same sentence, and the same exit code of the gate
            broken = self.child("-m", "strata_control.train_policy", "--selftest", "--expect", "wolf")
            self.assertEqual(broken.returncode, 2, broken.stdout)
            self.assertIn("it is not UTF-8 text", broken.stdout)
            shown = self.child("-m", "strata_control.train_policy", "--show")
            self.assertEqual(shown.returncode, 2, shown.stderr)
            self.assertNotIn("Traceback", shown.stderr)
        finally:
            handover.write_text(kept, encoding="utf-8")
            self.policy_file.write_text(policy, encoding="utf-8")

    def test_2_show_names_the_train_and_its_makers(self):
        done = self.child("-m", "strata_control.train_policy", "--show")
        self.assertEqual(done.returncode, 0, done.stderr)
        for words in ("Release train: Wolf (wolf)", "Inkling-2-Mini, by Thinking Machines", "NemoChonk-Nano-95B-A7B, by Mistral AI", "is not started", "modelscope"):
            self.assertIn(words, done.stdout)

    # ---- 3. what the Terminal offers
    def test_3_the_catalog_lists_exactly_the_two_families(self):
        baked = self.baked
        self.assertEqual(baked["families"], [INKLING, NEMOCHONK])
        self.assertEqual(baked["own_families"], [INKLING, NEMOCHONK])
        self.assertEqual(sorted({f for table in baked["tables"].values() for f in table}), [INKLING, NEMOCHONK])       # setup.py's and tools/strata_mcp.py's tables
        self.assertEqual(sorted(k for k, v in baked["tables"].items() if v), ["strata_setup_for_mcp.INKLING_FAMILIES", "strata_setup_for_mcp.NEMOCHONK_FAMILIES"])
        self.assertEqual(baked["sizes"][NEMOCHONK], ["Ultra", "Compact"])
        self.assertEqual(baked["sizes"][INKLING], list(inkling_family.BUILD_ABOUT))
        self.assertEqual(baked["visible"], ["inkling_visible", "nemochonk_visible"])
        self.assertLessEqual(set(baked["scan"]), {INKLING, NEMOCHONK})
        for label, rec in baked["recommend"].items():
            self.assertEqual(rec["listed"], [INKLING, NEMOCHONK], label)
            self.assertEqual(rec["rows"], [INKLING, NEMOCHONK], label)
        self.assertEqual(sorted(baked["applied"]), APPLIED_IN_BAKED)            # (the hooks of the modules this child loaded)
        # the size table too: an unknown --model, "did you mean" and the install tool's choices are made from it
        mine = set(baked["sizes"][INKLING]) | set(baked["sizes"][NEMOCHONK])
        self.assertEqual(baked["size_table"], [])                                # upstream's size table holds the sizes of its main engine's families: none is the train's
        for model, said in baked["unknown"].items():
            self.assertIsInstance(said, str, model)                              # no such model
            self.assertIn(" Models: ", said, model)
            listed = said.split(" Models: ", 1)[1].rstrip(".").split(", ")
            self.assertEqual(set(listed), mine, model)
            self.assertEqual(self.words.names_left_out(said), [], model)
            for other in ("Q2_0", "Gyro", "NVFP4", "Hy4", "IQ3_XXS", "Balanced"):
                self.assertNotIn(other, said.split("'", 2)[2], model)
        self.assertEqual(baked["hy4_names"], [])                                 # `strata launch --model Q4_K_M` gets the catalog's answer, not advice to fetch a Hy4-Flash build
        self.assertEqual(self.words.names_left_out(baked["instructions"]), [])
        self.assertTrue(baked["instructions"].startswith("This is the Wolf release of Strata. It runs these AI models locally on this computer's GPU and RAM, and no others: "
                                                         "Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA). "), baked["instructions"])
        self.assertIn("Call strata_status first.", baked["instructions"])
        self.assertNotRegex(baked["instructions"], r"\d GB")                     # (upstream's download size is another model's)
        self.assertEqual(sorted(baked["pruned"]["strata_setup_for_mcp"]), ["FAMILIES", "HY4_FAMILIES", "LING32_FAMILIES", "OWN_PATH_FAMILIES", "QWEN4_FAMILIES"])

    def test_3_the_catalogs_own_layers_hold_without_setups_pruning(self):
        """setup.py's hook takes the other families out of setup's tables when the catalog loads it, and that hides what the catalog's own hook does:
        tables() filters the family table and the size table again, and setup_module() prunes the module it hands out. Both are tried here with
        setup's own pruning out of the way."""
        direct = self.baked["direct"]
        # tables() on a catalog whose setup.py holds qwen, unsloth, qwen36 and hy4-flash beside the train's two: a size stays when one of its families is the train's
        self.assertEqual(direct["tables"], [["SQ-TEST"], [INKLING, NEMOCHONK], [32768], "setup.py"])
        # setup_module() after other families were put back into the loaded setup.py's tables: taken out again before the module is handed out
        self.assertEqual(direct["setup_module"], {"same": True, "tables": {"FAMILIES": [], "HY4_FAMILIES": [], "QWEN4_FAMILIES": []}})

    def test_3_a_name_resolves_to_the_trains_family_or_to_nothing(self):
        resolve = self.baked["resolve"]
        self.assertEqual(resolve["sq-15 None"], [INKLING, "SQ-15"])
        self.assertEqual(resolve["ud-q4_k_xl None"], [INKLING, "UD-Q4_K_XL"])  # upstream gives this size to Unsloth's Qwen first
        self.assertEqual(resolve["ultra None"], [NEMOCHONK, "Ultra"])           # and this one to Qwen4
        self.assertEqual(resolve["compact nemochonk"], [NEMOCHONK, "Compact"])
        for refused in ("q2_0 None", "q2_0 qwen", "ultra qwen4-35b-a3b"):
            self.assertIn("error", resolve[refused], refused)

    def test_3_the_recommendation_is_one_of_the_two_or_nothing_fits(self):
        recommend = self.baked["recommend"]
        for size in ("a 16 GB NVIDIA card", "a 24 GB NVIDIA card", "a 32 GB NVIDIA card", "an Apple Silicon Mac"):
            self.assertEqual(len([label for label in recommend if label.startswith(size)]), 1, size)
        for label, rec in recommend.items():
            if rec["family"] is None:
                self.assertTrue(rec["why"], label)                              # "nothing fits", with the reason
                self.assertIsNone(rec["model"], label)
            else:
                self.assertIn(rec["family"], (INKLING, NEMOCHONK), label)
                self.assertIn(rec["model"], self.baked["sizes"][rec["family"]], label)
                self.assertIn("Wolf", rec["why"], label)
            self.assertEqual(rec["launch"], [rec["family"], rec["model"]], label)       # `strata launch` shows the same one
            self.assertNotIn("Qwen", str(rec["why"]), label)
        nothing = recommend["a PC with no graphics card"]
        self.assertEqual((nothing["family"], nothing["model"]), (None, None))
        # (which build a computer gets is the families' own fit rules, and for NemoChonk also what this system has an engine for; a computer
        # that Inkling-2-Mini fits gets a recommendation on every system)
        self.assertTrue(any(rec["family"] for rec in recommend.values()), recommend)

    def test_3_an_install_plan_of_another_family_is_refused(self):
        for asked, answer in self.baked["install_plan"].items():
            self.assertNotEqual(answer, "planned", asked)
            self.assertIn("Wolf release of Strata", answer, asked)

    # ---- 4. setup.py as the program
    def test_4_setup_refuses_another_family_before_it_does_anything(self):
        runs = self.program["runs"]
        self.assertEqual([r["argv"] for r in runs], self.COMMANDS)
        self.assertGreaterEqual(len(self.REFUSED), 30)
        for run in runs[:len(self.REFUSED)]:
            self.assertEqual((run["code"], run["reached"]), (2, []), run)       # exit code 2, and upstream's main() was never entered: no download, no engine, no config
            self.assertIn("is not part of the Wolf release of Strata. It offers only Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA).", run["said"])
            self.assertEqual(len(run["said"].splitlines()), 1, run)
        for run in runs[len(self.REFUSED):]:
            self.assertEqual((run["code"], len(run["reached"]), run["said"]), (0, 1, ""), run)
        # the options the hook reads are setup's own: read from main(), so `--update` is not taken for a short `--update-tier`
        for flag in ("--family", "--model", "--images", "--inspect", "--update", "--update-tier", "--refresh-draft-layer", "--move-to-main", "--yes", "--check"):
            self.assertIn(flag, self.program["options"])

    def test_4_a_size_named_alone_goes_to_the_trains_family_and_a_short_option_is_written_out(self):
        runs = self.program["runs"][len(self.REFUSED):]
        for run, (argv, reached) in zip(runs, self.REACHED):
            self.assertEqual(run["argv"], argv)
            self.assertEqual(run["reached"][0], argv if reached is None else reached, argv)

    def test_4_the_hook_stops_when_upstreams_main_is_no_longer_what_it_was_written_for(self):
        """The guards sit at the places main() goes through. If upstream moves the choice of a family into main() itself, adds a setup path or an
        installer, drops an option or rewords its title, the guards would still be "in place" and no longer on the way: the hook reads main()
        and stops (the self-test and the bake then fail, and no release is published)."""
        main = self.program["main"]
        for kept in ("upstream's own", "the stand-in", "as it is"):
            self.assertIsNone(main[kept], kept)
        for what, words in (("no menu", "no longer goes through menu_families"), ("no mac setup", "no longer goes through mac_control_setup"),
                            ("no pack-only path", "no longer goes through prepare_pack_only"), ("a new setup", "calls glm_setup, which nobody has read"),
                            ("a new installer", "calls install_glm5, which nobody has read"), ("no title", "no longer prints the title"), ("another title", "no longer prints the title"),
                            ("no size check", "no longer goes through model_fit_label"), ("no risk question", "no longer goes through confirm_risk"),
                            ("another RAM line", "no longer says the RAM lines this hook rewords"),
                            ("another reason in the RAM warning", "no longer says the RAM lines this hook rewords"), ("another RAM hint", "no longer says the RAM lines this hook rewords"),
                            ("a RAM hint with a word more", "no longer says the RAM lines this hook rewords"),
                            ("another RAM line of the check", "no longer says the RAM lines this hook rewords"),
                            ("another start of that line", "no longer says the RAM lines this hook rewords"),
                            ("no --inspect", "no longer has the option --inspect"), ("no --family", "no longer has the option --family"),
                            ("no --update-tier", "no longer has the option --update-tier"), ("not a function", "not a function this hook can read"),
                            ("an installer with other parameters", "install_qwen4 no longer takes (a, family, ...)")):
            self.assertIn(words, main[what] or "", what)
        for what in main:
            if main[what] and what != "not a function":
                self.assertIn("train policy hook 'setup'", main[what], what)

    def test_4_setups_own_choices_and_installers_are_guarded(self):
        calls, wrapped = self.program["calls"], self.program["wrapped"]
        for name in ("main", "say", "menu_families", "feed_models_setup", "setup_images", "inkling_fetch_dflash2", "mac_setup", "intel_control_setup", "prepare_pack_only",
                     "mac_control_setup", "sycl_setup", "install_own_path", "install_hy4_flash", "install_ling32_air", "install_qwen4", "install_inkling2", "install_nemochonk", "install_cascade3",
                     "model_fit_label", "confirm_risk", "ok", "warn"):
            self.assertIn(name, wrapped)
        # where setup chooses a family by itself (a PC's menu, the Mac's Terminal setup) it asks for a name instead, and stops as upstream stops a setup:
        # exit code 1 and "Setup stopped", which is what tools/packaging/smoke_terminal.py looks for in the release build
        for name in ("menu, nothing named", "mac_control_setup nothing", "mac_control_setup nothing, --yes"):
            self.assertEqual(calls[name]["code"], "exit 1", name)
            self.assertIn("--family inkling-2-mini", calls[name]["said"])
            self.assertIn("Setup stopped.", calls[name]["said"])
            self.assertIn("offers only Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA)", calls[name]["said"])
        self.assertEqual(calls["mac_control_setup qwen"]["code"], "exit 2")
        self.assertIn("The model family qwen is not part of the Wolf release", calls["mac_control_setup qwen"]["said"])
        self.assertEqual(calls["mac_control_setup --check"], {**calls["mac_control_setup --check"], "code": "upstream's own", "said": ""})
        self.assertEqual(calls["sycl_setup"]["code"], 2)
        self.assertIn("is not part of the Wolf release", calls["sycl_setup"]["said"])
        self.assertEqual(calls["menu, family named"]["code"], [])               # (upstream's menu holds no family of the train)
        for name in (k for k in calls if k.startswith("install_")):
            self.assertEqual(calls[name]["code"], "exit 2", name)
        for name in ("intel_control_setup qwen", "intel_control_setup nothing", "prepare_pack_only qwen", "prepare_pack_only nothing"):
            self.assertEqual(calls[name]["code"], "exit 2", name)
        self.assertEqual(calls["mac_setup"]["code"], 2)                          # upstream's Mac path builds the main (Qwen) engine
        for name in ("feed_models_setup", "feed_models_setup, a feed named"):
            self.assertEqual((calls[name]["code"], calls[name]["said"]), (None, ""), name)
        self.assertEqual(self.program["fed"], [])                                # upstream's function, which adds the signed feed's families to the tables, was never entered
        # the title a PC setup prints before it comes to the place that stops it names the release, not a model it does not offer; other lines are upstream's
        self.assertEqual(self.program["title"], "Strata - the Wolf release on a normal PC (CPU + NVIDIA GPU)")
        self.assertEqual(self.program["other_lines"], "[1/7] Checking this computer")
        self.assertIsNone(calls["setup_images"]["code"])
        self.assertIn("It was left out.", calls["setup_images"]["said"])
        # run as the program, setup's tables stay whole (its main() indexes them by name); the functions above are what refuses
        self.assertIn("qwen", self.program["tables_whole"])
        self.assertIn("hy4-flash", self.program["tables_whole"])
        self.assertEqual(self.program["pruned"], {})

    CHECK_STOP = ("The list of sizes that setup would show here (they are sizes of other models) is not part of the Wolf release of Strata. It offers only Inkling-2-Mini "
                  "(Thinking Machines) and NemoChonk-Nano-95B-A7B (Mistral AI). Run `strata launch --plan` to see which sizes of this release's models fit this computer; "
                  "nothing is changed by it.")

    #: upstream's RAM lines on a PC with 8 GB of RAM, word for word (setup.py's main(), v0.2.35): the warning before its question, the stop and its hint, and
    #: the line that `--check` and a setup that goes on say ("low": what main() adds to it when its low-RAM mode fits). "pieces": how main() holds them
    _RAM_WHY = (" GB: Strata keeps all of the model's experts in RAM (23-50 GB, whatever the GPU), so the OS will page them from disk. Expect it to be very slow, and it "
                "may not start at all.")
    _RAM_HINT = ("Strata keeps all of the model's experts in RAM (23-50 GB, whatever the GPU) and the GPU holds a copy of the most-used ones: it needs 32 GB of RAM or more "
                 "(48 GB for the full model); --model NAME --yes installs one anyway")
    UPSTREAMS_RAM = {"warning": "RAM: 8 GB - the smallest model (the Coder) needs about 32" + _RAM_WHY, "stop": "RAM: 8 GB - the smallest model (the Coder) needs about 32 GB",
                     "hint": _RAM_HINT, "less": "RAM: 8 GB (less than the 32 GB the smallest model needs)", "low": "; the GPU's VRAM makes up for it (the low-RAM mode)",
                     "pieces": [" GB - the smallest model (the Coder) needs about ", _RAM_WHY, _RAM_HINT, " GB (less than the ", " GB the smallest model needs)"]}
    #: the same lines as a Wolf Terminal says them ({ram}: the PC's RAM; {low}: what main() adds for its low-RAM mode)
    RAM_WARNING = ("RAM: {ram} GB - the smallest size of Strata's main engine needs about 32 GB, and setup judges this PC by that figure. The Wolf release does not offer the "
                   "main engine's sizes, so this figure is not about its models: `strata launch --plan` judges this computer for this release's models and changes nothing.")
    RAM_STOP = "RAM: {ram} GB - the smallest size of Strata's main engine needs about 32 GB, and setup stops here by that figure"
    RAM_HINT = ("the Wolf release does not offer the main engine's sizes, so this figure is not about its models: `strata launch --plan` judges this computer for this "
                "release's models and changes nothing; --model NAME --yes goes on with this setup anyway")
    RAM_LESS = ("RAM: {ram} GB (less than the 32 GB the smallest size of Strata's main engine needs){low}. The Wolf release does not offer the main engine's sizes: "
                "`strata launch --plan` judges this computer for this release's models.")
    SETUP_STOPPED = "Setup stopped. Fix the item above and run it again - everything already done is kept and skipped."

    def test_4_the_place_setup_judges_another_models_size_stops_and_the_ram_line_names_no_model(self):
        """On a PC `setup.py --check` lists the sizes of upstream's main engine's models (22 Qwen sizes), also with --family inkling-2-mini: main()
        comes to that list before it sends a family to its own setup. And its RAM line says "the smallest model (the Coder)" before it looks at
        the family. The hook stops at the place the first size is judged, and no RAM line names a model the train leaves out."""
        calls = self.program["calls"]
        self.assertGreater(len(self.program["main_engine_sizes"]), 15)
        for name in [k for k in calls if k.startswith("size check")]:
            self.assertEqual((calls[name]["code"], calls[name]["said"], calls[name]["reached"]), ("exit 2", self.CHECK_STOP, []), name)
        self.assertEqual(len([k for k in calls if k.startswith("size check")]), 6)
        self.assertEqual(self.words.names_left_out(self.CHECK_STOP), [])
        # the RAM lines: upstream's own words hold the name; what is said and what goes to the event stream do not
        self.assertEqual(self.words.names_left_out(self.UPSTREAMS_RAM["warning"]), ["the Coder"])
        said = [calls[k]["said"] for k in ("ram line", "ram line, asked for", "ram line of the check", "ram line of the check, low-RAM mode")]
        for text in (*said, json.dumps(self.program["ram_events"])):
            self.assertIn("RAM: 8 GB", text)
            self.assertEqual(self.words.names_left_out(text), [], text)
            self.assertNotIn("Coder", text)

    def test_4_the_ram_lines_of_a_pc_say_whose_figure_they_give(self):
        """main() judges every PC's RAM by the smallest size of its main engine's models ("the smallest model needs about 32 GB"), also in a setup of
        Inkling-2-Mini, whose smallest build is 10.47 GB. Wolf offers none of those sizes. So each of the lines says whose figure it is, and the
        reader is sent to `strata launch --plan`, which judges the computer for the release's own models. Only the words change: upstream's stop
        (exit code 1, "Setup stopped"), its question and its going on are as they were, on the screen and in the events of --output jsonl."""
        calls, events = self.program["calls"], self.program["ram_events"]
        warning, stop, less = self.RAM_WARNING.format(ram=8), self.RAM_STOP.format(ram=8), self.RAM_LESS.format(ram=8, low="")
        # the pieces the hook rewords are upstream's own, as main() holds them, and the module's list is the same five
        self.assertEqual(self.program["ram_in_main"], self.UPSTREAMS_RAM["pieces"])
        self.assertEqual(self.program["ram_pieces"], self.UPSTREAMS_RAM["pieces"])
        # --yes alone: upstream's stop, that is its rule
        self.assertEqual(calls["ram line"]["code"], "exit 1", calls["ram line"]["said"])
        self.assertEqual(calls["ram line"]["said"].splitlines(), ["[!]  " + warning, "", "  [X]  " + stop, "       " + self.RAM_HINT, "", self.SETUP_STOPPED])
        # asked for explicitly (--model with --yes): upstream goes on, after the warning
        self.assertEqual((calls["ram line, asked for"]["code"], calls["ram line, asked for"]["said"]), (None, "[!]  " + warning))
        # the line `--check` says, and a setup that goes on: through warn(), or through ok() when upstream's low-RAM mode fits (its words stay where they were)
        self.assertEqual((calls["ram line of the check"]["code"], calls["ram line of the check"]["said"]), (None, "[!]  " + less))
        self.assertEqual(calls["ram line of the check, low-RAM mode"]["said"], "[ok] " + self.RAM_LESS.format(ram=8, low=self.UPSTREAMS_RAM["low"]))
        # the event stream gets the same words
        self.assertEqual(events, [{"schema_version": 1, "event": "warning", "message": warning},
                                  {"schema_version": 1, "event": "error", "message": stop, "hint": self.RAM_HINT, "exit_code": 1},
                                  {"schema_version": 1, "event": "warning", "message": warning},
                                  {"schema_version": 1, "event": "warning", "message": "Q2_0 needs 38 GB"},
                                  {"schema_version": 1, "event": "warning", "message": less},
                                  {"schema_version": 1, "event": "ok", "message": self.RAM_LESS.format(ram=8, low=self.UPSTREAMS_RAM["low"])},
                                  {"schema_version": 1, "event": "warning", "message": "less than 12 GB of VRAM: Strata will run, but most experts stay on the CPU and it will be slow"},
                                  {"schema_version": 1, "event": "ok", "message": "RAM: 64 GB"}])
        # every line says whose figure it is; all but the one-line stop (its hint follows it) say where the answer for this release is
        for text in (warning, stop, self.RAM_HINT, less):
            self.assertIn("main engine", text)
            self.assertNotIn("the smallest model", text)
        for text in (warning, self.RAM_HINT, less):
            self.assertIn("`strata launch --plan` judges this computer for this release's models", text)
        # every other question and line is upstream's, word for word
        self.assertEqual((calls["another risk"]["code"], calls["another risk"]["said"]), (None, "[!]  Q2_0 needs 38 GB"))
        self.assertEqual(calls["another warning"]["said"], "[!]  less than 12 GB of VRAM: Strata will run, but most experts stay on the CPU and it will be slow")
        self.assertEqual(calls["another ok line"]["said"], "[ok] RAM: 64 GB")

    #: the stand-in PC's child process when its RAM must read as too little on every system: /proc/meminfo is not read (main() then counts 0 GB), and no
    #: connection is opened, whatever upstream's main() goes on to
    PC_WITH_NO_RAM = ("import builtins, runpy, socket, sys\n"
                      "real_open = builtins.open\n"
                      "def open_but_not_meminfo(file, *args, **kwargs):\n"
                      "    if str(file) == '/proc/meminfo':\n"
                      "        raise OSError('the stand-in PC: its RAM is not read')\n"
                      "    return real_open(file, *args, **kwargs)\n"
                      "def no_network(*args, **kwargs):\n"
                      "    raise OSError('the stand-in PC opens no connection')\n"
                      "builtins.open = open_but_not_meminfo\n"
                      "socket.socket.connect = socket.create_connection = no_network\n"
                      "sys.platform = 'linux'; sys.argv[0] = 'setup.py'; runpy.run_path('setup.py', run_name='__main__')")

    def pc(self, *line, no_ram: bool = False) -> tuple:
        """(the ended process, its install folder): setup.py as the program it is, on a stand-in for a PC with an NVIDIA card. A stand-in nvidia-smi is
        the only program on the path, and on a Mac the child is told that it runs on Linux (a stand-in for a PC, not a PC). `no_ram`: the PC's RAM
        reads as 0 GB (PC_WITH_NO_RAM)."""
        tools = self.work / "pc-path"
        tools.mkdir(exist_ok=True)
        (tools / "nvidia-smi").write_text("#!/bin/sh\necho '0, NVIDIA GeForce RTX 4090, 24564, 8.9, 580.65, 24000'\n", encoding="utf-8")
        (tools / "nvidia-smi").chmod(0o755)
        setup = ["setup.py"]
        if no_ram:
            setup = ["-c", self.PC_WITH_NO_RAM]
        elif sys.platform == "darwin":
            setup = ["-c", "import runpy, sys; sys.platform = 'linux'; sys.argv[0] = 'setup.py'; runpy.run_path('setup.py', run_name='__main__')"]
        home, install = tempfile.mkdtemp(dir=self.work), tempfile.mkdtemp(dir=self.work)
        done = self.child(*setup, *line, HOME=home, USERPROFILE=home, XDG_CONFIG_HOME=str(Path(home) / ".config"), XDG_STATE_HOME=str(Path(home) / ".local" / "state"),
                          XDG_DATA_HOME=str(Path(home) / ".local" / "share"), PATH=str(tools), STRATA_CONTROL_INSTALL="1", STRATA_INSTALL_DIR=install,
                          HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9", http_proxy="http://127.0.0.1:9", https_proxy="http://127.0.0.1:9")
        return done, install

    @unittest.skipIf(os.name == "nt", "the stand-in for nvidia-smi is a shell script; the train builds no Terminal for Windows")
    def test_4_setup_on_a_pc_with_too_little_ram_says_whose_figure_stops_it(self):
        """setup.py as the program it is, on the PC stand-in with a RAM that reads as 0 GB: upstream's main() runs and says its RAM lines itself. This
        is the test that fails if upstream words them another way at the place it says them, or no longer says them through confirm_risk, ok
        and warn. A setup of Inkling-2-Mini with --yes alone is stopped by the main engine's figure (upstream's rule, exit code 1, nothing
        installed); what is said tells whose figure that is. `--check` says the line and ends as it does on every PC (CHECK_STOP, exit code 2)."""
        warning, stop, less = self.RAM_WARNING.format(ram=0), self.RAM_STOP.format(ram=0), self.RAM_LESS.format(ram=0, low="")
        for line in (["--setup", "--yes"], ["--setup", "--yes", "--family", INKLING]):
            done, install = self.pc(*line, no_ram=True)
            said = done.stdout + done.stderr
            self.assertEqual(done.returncode, 1, (line, said[-3000:]))
            self.assertIn("NVIDIA GeForce RTX 4090", said, line)
            self.assertEqual([l for l in done.stdout.splitlines() if l.strip()][-4:], ["  [!]  " + warning, "  [X]  " + stop, "       " + self.RAM_HINT, self.SETUP_STOPPED], line)
            self.assertNotIn("the smallest model", said, line)
            self.assertNotIn("Traceback", said, line)
            self.assertEqual(self.words.names_left_out(said), [], (line, said[-3000:]))
            self.assertEqual(list(Path(install).iterdir()), [], line)              # nothing was set up
        # the same stop as the app reads it: the events of --output jsonl
        done, install = self.pc("--setup", "--yes", "--family", INKLING, "--output", "jsonl", no_ram=True)
        events = [json.loads(l) for l in done.stdout.splitlines() if l.startswith("{")]
        self.assertEqual(done.returncode, 1, (done.stdout + done.stderr)[-3000:])
        self.assertEqual(events[-2:], [{"schema_version": 1, "event": "warning", "message": warning},
                                       {"schema_version": 1, "event": "error", "message": stop, "hint": self.RAM_HINT, "exit_code": 1}])
        self.assertEqual(self.words.names_left_out(done.stdout + done.stderr), [])
        self.assertEqual(list(Path(install).iterdir()), [])
        # `--check` only looks: the line, and then the stop at upstream's list of sizes
        done, install = self.pc("--check", no_ram=True)
        said = done.stdout + done.stderr
        self.assertEqual(done.returncode, 2, said[-3000:])
        self.assertIn("  [!]  " + less, done.stdout.splitlines())
        self.assertEqual(done.stdout.rstrip().splitlines()[-1].strip(), self.CHECK_STOP)
        self.assertNotIn("the smallest model", said)
        self.assertEqual(len([l for l in said.splitlines() if "RAM: " in l]), 1, said[-3000:])

    def test_4_a_train_that_offers_a_size_of_the_main_engine_keeps_upstreams_ram_lines(self):
        """The RAM lines are reworded because the train offers none of the main engine's sizes. For a train that offers one, the figure is a figure
        of its own models: upstream's lines stay, and only the name of the one model is taken out where it was taken out before."""
        policy = wolf()
        policy["families"].append({"id": "qwen", "title": "A main engine family", "programs": ["strata"]})
        policy["excluded"] = [f for f in policy["excluded"] if f != "qwen"]
        kept = self.policy_file.read_bytes()
        try:
            self.policy_file.write_text(json.dumps(policy), encoding="utf-8")
            got = self.result(RAM_LINES, json.dumps(self.UPSTREAMS_RAM))
        finally:
            self.policy_file.write_bytes(kept)
        ram = self.UPSTREAMS_RAM
        self.assertEqual(got["offered"], ["inkling-2-mini", "nemochonk", "qwen"])
        self.assertEqual(got["stop"].splitlines(), ["  [!]  " + ram["warning"].replace(" (the Coder)", ""), "", "  [X]  " + ram["stop"].replace(" (the Coder)", ""),
                                                    "       " + ram["hint"], "", self.SETUP_STOPPED, "exit 1"])
        self.assertEqual(got["less"], "  [!]  " + ram["less"] + "\n")
        self.assertEqual(got["low"], "  [ok] " + ram["less"] + ram["low"] + "\n")

    @unittest.skipIf(os.name == "nt", "the stand-in for nvidia-smi is a shell script; the train builds no Terminal for Windows")
    def test_4_check_on_a_pc_lists_no_size_of_another_model(self):
        """setup.py as the program it is, on a PC with an NVIDIA card: a stand-in nvidia-smi on the path, and on a Mac the child is told that it runs
        on Linux (a stand-in for a PC, not a PC). Upstream's main() runs: this is the test that fails if upstream moves its list of sizes away
        from the place the hook stops at."""
        sizes = self.program["main_engine_sizes"]
        for line in (["--check"], ["--check", "--family", INKLING], ["--chec", "--fam", NEMOCHONK, "--model", "Ultra"]):
            done, install = self.pc(*line)
            said = done.stdout + done.stderr
            self.assertIn("NVIDIA GeForce RTX 4090", said, line)                # the stand-in card was found: main() went on to its own check of the PC
            self.assertEqual(done.returncode, 2, (line, said[-3000:]))
            self.assertEqual(done.stdout.rstrip().splitlines()[-1].strip(), self.CHECK_STOP, line)       # the last thing said, and nothing of the list after it
            self.assertNotIn("Traceback", said, line)
            for size in sizes:                                                   # no line of upstream's list: "  Q2_0     needs ~38 GB of RAM + VRAM: fits"
                self.assertEqual([l for l in said.splitlines() if l.split()[:1] == [size]], [], (line, size))
            self.assertNotIn("installs one anyway", said, line)
            # upstream's sentence for an ARM64 PC (a DGX Spark) names the models it was tested with.  Only the Mac stand-in gets it: the train builds no
            # Terminal for ARM64 Linux (tools/fork/trains/wolf.json "control")
            rest = "\n".join(l for l in said.splitlines() if not (sys.platform == "darwin" and l.lstrip().startswith("[!]  ARM64 CPU")))
            self.assertEqual(self.words.names_left_out(rest), [], (line, rest[-3000:]))
            self.assertEqual(list(Path(install).glob("strata-*.json")), [], line)

    # ---- 5. what is on the disk already, and what is fetched
    def test_5_a_qwen_run_config_is_refused_and_the_trains_two_start(self):
        configs = self.baked["configs"]
        self.assertEqual((configs["qwen"]["reason"], configs["qwen"]["file"]), ("train-engine", "train-engine"))
        self.assertIn("qwen3.8-flash-next-q2_0 is not a model of this Strata. This is the Wolf release", configs["qwen"]["said"])
        self.assertIn("the server stops here", configs["qwen"]["server"])
        for name in ("inkling", "nemochonk"):
            self.assertEqual(configs[name], {"reason": None, "file": None, "said": None, "server": None}, name)
        names = self.baked["names"]
        self.assertEqual(sorted(k for k, v in names.items() if v), ["deepseek41", "hy4-flash", "ling-3.2-air", "ornith", "qwen", "qwen36"])
        self.assertIn("Wolf", self.baked["not_offered"])

    def test_5_the_download_guard_is_in_the_real_openers(self):
        fetch, good = self.baked["fetch"], self.addresses()[:self.GOOD]
        self.assertEqual(good[-2:], list(Addresses.DRAFTER))
        self.assertEqual(self.baked["guards"], {"netpolicy.build_opener": 1, "transfer._opener": 1})
        self.assertEqual(self.baked["asked"], good)                             # only the train's five addresses were sent on
        for url in good:
            self.assertEqual(fetch[url], "sent", url)
        for _kind, url in Addresses.OTHERS:
            self.assertTrue(fetch[url].startswith("refused: Not downloaded: "), (url, fetch[url]))
        for opener in ("netpolicy.urlopen", "transfer._opener"):
            self.assertEqual(fetch[opener], "refused: Not downloaded: the model repository tencent/hy4-flash is not part of the Wolf release of Strata, which fetches only "
                                            "Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA).")

    def test_5_inklings_drafter_is_fetched_and_asked_for_and_the_policy_file_alone_turns_it_off(self):
        on = self.result(DRAFTER)                        # Wolf's policy file as the bake step copies it: setup fetches the file, `strata drafting` reports it missing
        self.assertEqual(on, {"allowed": True, "fetched": [inkling_family.DFLASH2_FILE], "returned": inkling_family.DFLASH2_FILE, "asks": True})
        kept = self.policy_file.read_bytes()
        try:
            self.policy_file.write_text(json.dumps(wolf_without_drafter()), encoding="utf-8")
            off = self.result(DRAFTER)
            gate = self.child("-m", "strata_control.train_policy", "--selftest", "--expect", "wolf")
        finally:
            self.policy_file.write_bytes(kept)
        self.assertEqual(off, {"allowed": False, "fetched": [], "returned": None, "asks": False})       # nothing fetched, nothing reported as missing
        # the release gate passes either way (both are policies the code carries out), and its line says which way the policy has it
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr[-2000:])
        self.assertIn("ok    Inkling's drafter: the policy does not list where it comes from, so it is not fetched and not asked for", gate.stdout.splitlines())
        self.assertIn("ok    Inkling's drafter: the policy lists where it comes from, so it is fetched and asked for when it is missing", self.gate.stdout.splitlines())

    # ---- 6. tools/strata_mcp.py started as a program (the MCP server): only tools/ is on its path, and its hook line has to find strata_control
    def mcp(self, calls: list) -> dict:
        done = self.child(str(self.copy / "tools" / "strata_mcp.py"), "--root", str(self.copy), stdin="".join(json.dumps({"jsonrpc": "2.0", **c}) + "\n" for c in calls))
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        answers = {m["id"]: m for m in (json.loads(l) for l in done.stdout.splitlines() if l.startswith("{"))}
        self.assertEqual(sorted(answers), sorted(c["id"] for c in calls), done.stderr[-2000:])
        return answers

    def install_sizes(self) -> list:
        return [size for fam in (INKLING, NEMOCHONK) for size in self.baked["sizes"][fam]]

    def test_6_the_mcp_server_starts_as_a_program_and_refuses_another_family(self):
        helped = self.child(str(self.copy / "tools" / "strata_mcp.py"), "--help")
        self.assertEqual(helped.returncode, 0, helped.stderr[-2000:])
        answers = self.mcp([{"id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}},
                            {"id": 2, "method": "tools/call", "params": {"name": "strata_install", "arguments": {"family": "qwen", "model": "Q2_0"}}},
                            {"id": 3, "method": "tools/call", "params": {"name": "strata_install", "arguments": {"model": "Q2_0"}}},
                            {"id": 4, "method": "tools/call", "params": {"name": "strata_install", "arguments": {"family": "hy4-flash"}}}])
        for call in (2, 3, 4):                           # sent at once: the first one loads setup.py while the others wait for it (no answer from an empty built-in table)
            answer = answers[call]["result"]
            self.assertTrue(answer.get("isError"), answer)
            text = answer["content"][0]["text"]
            self.assertNotIn("Plan:", text)
            # the train's sentence, or the tool's own check of its choices, which are the train's families and sizes
            self.assertTrue("inkling-2-mini, nemochonk" in text or "Wolf release of Strata" in text or "model must be one of: " + ", ".join(self.install_sizes()) in text, text)

    def test_6_what_the_mcp_server_tells_an_assistant_names_the_trains_models_and_no_other(self):
        """An assistant reads the server's instructions and its tool list before it does anything. Upstream's name Qwen3.8-Flash-Next, its makers and
        its sizes in both; a Wolf server names its two models, and the choices of the install tool are theirs."""
        answers = self.mcp([{"id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}},
                            {"id": 2, "method": "tools/list"}])
        told = answers[1]["result"]["instructions"]
        self.assertEqual(told, self.baked["instructions"])
        tools = {tool["name"]: tool for tool in answers[2]["result"]["tools"]}
        self.assertGreater(len(tools), 8)
        self.assertEqual(self.words.names_left_out(json.dumps(answers[2]["result"])), [])
        for word in ("unsloth", "gyro", "nvfp4", "ISTA-DASLab", "Q2_0", "IQ3_XXS"):
            self.assertNotIn(word.lower(), json.dumps(answers[2]["result"]).lower(), word)
        install = tools["strata_install"]["inputSchema"]["properties"]
        self.assertEqual(install["family"]["enum"], [INKLING, NEMOCHONK])
        self.assertIn("Inkling-2-Mini (Thinking Machines)", install["family"]["description"])
        self.assertIn("NemoChonk-Nano-95B-A7B (Mistral AI)", install["family"]["description"])
        self.assertEqual(install["model"]["enum"], self.install_sizes())
        for tool in tools.values():
            for key, prop in tool["inputSchema"].get("properties", {}).items():
                if key == "family" and "enum" in prop:
                    self.assertLessEqual(set(prop["enum"]), {INKLING, NEMOCHONK}, tool["name"])
                if key == "model" and "enum" in prop:
                    self.assertLessEqual(set(prop["enum"]), set(self.install_sizes()), tool["name"])

    def test_6_a_model_of_another_family_left_on_the_disk_is_listed_apart_and_not_started(self):
        """A person installs Wolf over an upstream Strata: the Qwen run configs are still in the folder. The server's status must not list them as
        installed models an assistant can start, and strata_start must not start one."""
        left = {"strata-qwen4-35b-a3b-compact.json": {"exe": "component:strata-q4-lite", "arch": "q4_lite", "model_name": "qwen4-35b-a3b-compact", "args": ["--native", "/m/Qwen4-35B-A3B-Compact.strata"]},
                "strata-q2_0.json": {"exe": str(self.copy / "engine" / "strata"), "model_name": "qwen3.8-flash-next-q2_0", "args": ["--pack", "/m/q2_0.pack"]}}
        try:
            for name, cfg in left.items():
                (self.copy / name).write_text(json.dumps(cfg), encoding="utf-8")
            answers = self.mcp([{"id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}},
                                {"id": 2, "method": "tools/call", "params": {"name": "strata_status", "arguments": {"hardware": False}}},
                                {"id": 3, "method": "tools/call", "params": {"name": "strata_start", "arguments": {"model": "qwen4-35b-a3b-compact"}}},
                                {"id": 4, "method": "tools/call", "params": {"name": "strata_start", "arguments": {"model": "q2_0"}}},
                                {"id": 5, "method": "tools/call", "params": {"name": "strata_start", "arguments": {}}}])
        finally:
            for name in left:
                (self.copy / name).unlink(missing_ok=True)
        status = json.loads(answers[2]["result"]["content"][0]["text"])["installed"]
        self.assertEqual(status["models"], [])
        self.assertEqual(sorted(row["config"] for row in status["not_run_by_this_release"]), sorted(left))
        for row in status["not_run_by_this_release"]:
            self.assertEqual(row["note"], "Not run by the Wolf release of Strata.")
        for call in (3, 4, 5):                           # by name, and with nothing named (upstream: the most recently used one)
            answer = answers[call]["result"]
            self.assertTrue(answer.get("isError"), answer)
            self.assertNotIn("started", answer["content"][0]["text"].replace("was not started", ""), call)
        for call in (3, 4):
            self.assertIn("is not a model of this Strata. This is the Wolf release, which runs only Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA)",
                          answers[call]["result"]["content"][0]["text"])
        self.assertIn("is not a model of this Strata. This is the Wolf release", answers[5]["result"]["content"][0]["text"])       # nothing of the train's is installed

    def test_6_with_nothing_named_the_newest_model_of_the_train_is_started_not_the_newest_file(self):
        """strata_start with no model named takes the most recently used run config. When that one is a model the train leaves out and older
        configs are the train's, the NEWEST of the train's is the one that is started: upstream is entered for it. Its files are missing here, so
        upstream's answer is "refers to missing files" and no process is started. Two configs of the train are there, and the older one comes
        first by its name, so neither the oldest file nor the first name is what is taken."""
        mine, older = "strata-inkling-2-mini-sq-15.json", "strata-inkling-2-mini-sq-10.json"
        left = {"strata-qwen4-35b-a3b-compact.json": {"exe": "component:strata-q4-lite", "arch": "q4_lite", "model_name": "qwen4-35b-a3b-compact", "args": ["--native", "/m/Qwen4-35B-A3B-Compact.strata"]},
                "strata-q2_0.json": {"exe": str(self.copy / "engine" / "strata"), "model_name": "qwen3.8-flash-next-q2_0", "args": ["--pack", "/m/q2_0.pack"]}}
        try:
            (self.copy / mine).write_text(json.dumps({"arch": "inkling2_loop", "exe": "component:strata-inkling", "model_name": "inkling-2-mini-sq-15",
                                                      "args": ["--native", str(self.work / "not-here" / "Inkling-2-Mini-SQ-15.strata")]}), encoding="utf-8")
            (self.copy / older).write_text(json.dumps({"arch": "inkling2_loop", "exe": "component:strata-inkling", "model_name": "inkling-2-mini-sq-10",
                                                       "args": ["--native", str(self.work / "not-here" / "Inkling-2-Mini-SQ-10.strata")]}), encoding="utf-8")
            old = (self.copy / mine).stat().st_mtime - 3600
            os.utime(self.copy / mine, (old, old))                # written an hour before the two left-out ones: it is not the newest file
            os.utime(self.copy / older, (old - 3600, old - 3600))                # the train's other config, an hour older still
            for name, cfg in left.items():
                (self.copy / name).write_text(json.dumps(cfg), encoding="utf-8")
            self.assertLess((self.copy / mine).stat().st_mtime, min((self.copy / name).stat().st_mtime for name in left))
            self.assertLess((self.copy / older).stat().st_mtime, (self.copy / mine).stat().st_mtime)
            self.assertLess(older, mine)
            answers = self.mcp([{"id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}},
                                {"id": 2, "method": "tools/call", "params": {"name": "strata_status", "arguments": {"hardware": False}}},
                                {"id": 3, "method": "tools/call", "params": {"name": "strata_start", "arguments": {}}},
                                {"id": 4, "method": "tools/call", "params": {"name": "strata_start", "arguments": {"model": "q2_0"}}}])
        finally:
            for name in (mine, older, *left):
                (self.copy / name).unlink(missing_ok=True)
        status = json.loads(answers[2]["result"]["content"][0]["text"])["installed"]
        self.assertEqual([row["config"] for row in status["models"]], [mine, older])        # the train's two, newest first
        self.assertEqual(sorted(row["config"] for row in status["not_run_by_this_release"]), sorted(left))
        answer = answers[3]["result"]
        text = answer["content"][0]["text"]
        self.assertTrue(answer.get("isError"), answer)
        self.assertIn(mine + " refers to missing files", text)                  # upstream's own answer, for the newer of the train's two models
        self.assertIn("Inkling-2-Mini-SQ-15.strata", text)
        self.assertNotIn("sq-10", text.lower())                                 # the older one was not the one upstream was entered for
        self.assertNotIn("is not a model of this Strata", text)
        self.assertEqual(self.words.names_left_out(text), [])
        self.assertIn("is not a model of this Strata. This is the Wolf release", answers[4]["result"]["content"][0]["text"])       # a left-out one by its name: refused as before

    # ---- 7. the other programs of the copy, started as a person or the Terminal starts them
    def test_7_strata_drafting_names_sizes_and_fetches_no_drafter_of_another_model(self):
        strata = str(self.copy / "strata.py")
        for line in (["drafting", "plan"], ["drafting", "fetch"], ["drafting", "plan", "--family", NEMOCHONK]):
            done = self.child(strata, *line)
            self.assertEqual((done.returncode, done.stdout.strip()), (0, "Nothing to download."), (line, done.stderr[-1500:]))
            self.assertEqual(self.words.names_left_out(done.stdout + done.stderr), [], line)
        done = self.child(strata, "drafting", "plan", "--output", "json")
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])
        plan = json.loads(done.stdout)
        self.assertEqual((plan["ok"], plan["needed"], plan["gb"]), (True, False, 0.0))
        for family in ("qwen", "unsloth", "hy4-flash", "qwen4-35b-a3b"):
            for command in ("plan", "fetch"):
                done = self.child(strata, "drafting", command, "--family", family)
                self.assertEqual((done.returncode, done.stdout), (2, ""), (family, command, done.stderr[-1500:]))
                self.assertEqual(done.stderr.strip(), "strata: The drafter of that model is not part of the Wolf release of Strata. It offers only Inkling-2-Mini (Thinking Machines) "
                                                      "NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA).", (family, command))

    def test_7_one_familys_commands_stop_with_the_trains_sentence(self):
        strata = str(self.copy / "strata.py")
        cfg = self.work / "strata-qwen4-35b-a3b-ultra.json"
        cfg.write_text(json.dumps({"arch": "qwen4", "exe": "component:strata-q4-lite"}), encoding="utf-8")
        for line in (["models", "update", "--config", str(cfg)], ["models", "move-to-main", "Compact"]):
            done = self.child(strata, *line)
            self.assertEqual((done.returncode, done.stdout), (2, ""), (line, done.stderr[-1500:]))
            self.assertIn("is not part of the Wolf release of Strata. It offers only Inkling-2-Mini", done.stderr, line)
            self.assertNotIn("Traceback", done.stderr, line)

    def test_7_the_tools_that_fetch_by_themselves_are_guarded_or_off(self):
        """tools/strata_inspect.py and tools/quantscope.py are shipped and open connections with urllib themselves; `setup.py --inspect` runs the
        first. Started as programs (only tools/ on their path), each stops before any address is opened."""
        for line, more_env in (([str(self.copy / "tools" / "strata_inspect.py"), "hf:unsloth/Qwen3.8-Flash-Next-GGUF"], {}),
                               ([str(self.copy / "tools" / "strata_inspect.py"), "ms:ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "IQ3_S"], {}),
                               ([str(self.copy / "setup.py"), "--inspect", "ms:unsloth/Qwen3.8-Flash-Next-GGUF"], {"STRATA_CONTROL_INSTALL": "1"}),
                               ([str(self.copy / "setup.py"), "--inspect", "hf:unsloth/Qwen3.8-Flash-Next-GGUF"], {})):
            done = self.child(*line, **more_env)
            self.assertEqual(done.returncode, 2, (line, done.stdout[-800:], done.stderr[-1500:]))
            self.assertIn("is not part of the Wolf release of Strata. It offers only Inkling-2-Mini", done.stdout + done.stderr, line)
            self.assertNotIn("Traceback", done.stderr, line)
        for spec, why in (("ms:unsloth/Qwen3.8-Flash-Next-GGUF", "the host "), ("hf:Qwen/Qwen3-30B-A3B-GPTQ-Int4", "the model repository qwen/qwen3-30b-a3b-gptq-int4"),
                          (hf("Qwen/Qwen4-35B-A3B", "model.safetensors"), "the model repository qwen/qwen4-35b-a3b")):
            done = self.child(str(self.copy / "tools" / "quantscope.py"), spec)
            self.assertEqual((done.returncode, done.stdout), (2, ""), (spec, done.stderr[-1500:]))
            self.assertEqual(len(done.stderr.strip().splitlines()), 1, done.stderr)
            self.assertTrue(done.stderr.startswith("[strata] Not downloaded: " + why), done.stderr)

    def test_7_the_server_stops_at_another_models_config_before_it_prepares_anything(self):
        """serve/server.py as a program, with a config of Qwen4-35B-A3B on its small engine (upstream would move the model to another engine first),
        one that names no engine (upstream fills it in after its own check), and an Inkling config with an image generation section."""
        configs = {"q4lite": ({"arch": "qwen4exp_q4_lite", "exe": "component:strata-q4-lite/strata-q4-lite", "backend": "cuda", "model_name": "qwen4-35b-a3b-compact",
                               "args": ["--native", str(self.work / "Qwen4-35B-A3B-Compact.strata")]}, "its arch is not one of this release's models"),
                   "bare_hy4": ({"tokenizer": str(self.work / "tokenizer.json"), "args": ["--native", str(self.work / "Hy4-Flash.strata")]}, None),
                   "images": ({**RunConfigs.INKLING_CFG, "images": {"exe": str(self.work / "strata-image")}}, "it carries an image generation section")}
        # the first one is a config upstream WOULD move before its own check (it prints "Preparing the model for the faster engine" first): without that
        # this test could not fail on the order it is named for
        self.assertTrue(qwen4_kind.needs_move_before_start(configs["q4lite"][0]))
        self.assertFalse(qwen4_kind.needs_move_before_start(configs["images"][0]))
        for name, (cfg, why) in configs.items():
            path = self.work / f"strata-server-{name}.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            for flag in ("--config", "--conf"):                                 # (the server's argparse takes the shortened option too)
                done = self.child(str(self.copy / "serve" / "server.py"), "--engine", "strata", flag, str(path), "--port", "0")
                self.assertEqual(done.returncode, 2, (name, flag, done.stdout[-800:], done.stderr[-1500:]))
                lines = done.stdout.strip().splitlines()
                self.assertEqual(len(lines), 1, (name, flag, done.stdout))
                self.assertTrue(lines[0].startswith("[strata] this config runs a model that the Wolf release of Strata does not run ("), (name, flag, lines))
                if why:
                    self.assertIn(why, lines[0], (name, flag))
                self.assertNotIn("Preparing", done.stdout + done.stderr, (name, flag))
                self.assertEqual(json.loads(path.read_text(encoding="utf-8")), cfg, (name, flag))       # the file was not rewritten
        # on the scripted engine too an image generation section is not served: the server would set it up for every engine
        path = self.work / "strata-server-images.json"
        done = self.child(str(self.copy / "serve" / "server.py"), "--engine", "mock", "--config", str(path), "--port", "0")
        self.assertEqual((done.returncode, done.stdout.strip()), (2, self.words.server_line("train-images")), done.stderr[-1500:])
        self.assertNotIn("image generation:", done.stdout + done.stderr)

    def test_7_a_build_of_the_persons_own_on_another_model_is_not_planned(self):
        mine = self.copy / "strata-custom-mytune.json"
        try:
            mine.write_text(json.dumps({"custom": True, "display_name": "MyTune", "base_family": "unsloth", "base_model": "UD-Q4_K_XL", "exe": "component:strata-engine", "args": []}),
                            encoding="utf-8")
            done = self.child(str(self.copy / "strata.py"), "launch", "--plan", "--model", "MyTune")
        finally:
            mine.unlink(missing_ok=True)
        self.assertEqual(done.returncode, 2, (done.stdout[-800:], done.stderr[-1500:]))
        self.assertNotIn("Plan for", done.stdout)
        self.assertIn("Wolf", done.stderr)
        self.assertEqual(self.words.names_left_out(done.stdout + done.stderr), [])


class Fetches(PolicyCase):
    """The guard is in netpolicy's opener. A file that opens a connection by itself goes around it, so every such file of a Control package has
    been read, and is listed with the reason it is no way around the guard (train_policy.DIRECT_FETCH_REVIEWED)."""
    policy = None

    def shipped_tools(self) -> list:
        """The tools/ modules tools/packaging/package_terminal.py puts into a Control package."""
        sys.path.insert(0, str(REPO / "tools" / "packaging"))
        try:
            import package_terminal as pt
        finally:
            sys.path.remove(str(REPO / "tools" / "packaging"))
        return pt.local_imports(ROOT, tuple(sorted(set(pt.INSTALLER_TOOLS) | set(pt.INSTALLER_SCRIPTS) | set(pt.setup_tool_imports(ROOT)))))

    def test_what_counts_as_opening_a_connection(self):
        calls = self.tp.fetch_calls_in
        self.assertEqual(calls("import urllib.request\nurllib.request.urlopen(u)\n"), ["urlopen"])
        self.assertEqual(calls("from urllib.request import urlopen, build_opener\nurlopen(u)\nbuild_opener().open(u)\n"), ["urlopen", "build_opener"])
        self.assertEqual(calls("cls = http.client.HTTPSConnection if tls else http.client.HTTPConnection\ncls(host)\n"), ["HTTPSConnection", "HTTPConnection"])     # the name alone counts
        self.assertEqual(calls("s = socket.create_connection((h, p))\nurllib.request.urlretrieve(u, f)\n"), ["create_connection", "urlretrieve"])
        self.assertEqual(calls("netpolicy.urlopen(u)\nloopback.urlopen(u)\n_netpolicy.build_opener()\nopen(path)\n# urlopen(u)\ntext = 'urlopen('\n"), [])
        # a listed name under another name: its uses no longer carry the name, so the import counts
        self.assertEqual(calls("from urllib.request import urlopen as go\ngo(u)\n"), ["urlopen"])
        self.assertEqual(calls("from http.client import HTTPSConnection as Https, HTTPConnection\nHttps(h)\n"), ["HTTPSConnection"])
        self.assertEqual(calls("from socket import create_connection as dial\n"), ["create_connection"])
        self.assertEqual(calls("import urllib.request as web\nimport socket as sk\nweb.urlopen(u)\nsk.create_connection(a)\n"), ["urlopen", "create_connection"])
        self.assertEqual(calls("from strata_control.netpolicy import urlopen as fetch\nfrom .loopback import build_opener as local\nfetch(u)\n"), [])       # the two openers
        self.assertEqual(calls("from urllib.request import urlopen as urlopen\n"), [])           # (not another name: its uses are counted)
        # an opener made by hand, asyncio's connection, and a socket itself
        self.assertEqual(calls("urllib.request.OpenerDirector().open(u)\n"), ["OpenerDirector"])
        self.assertEqual(calls("reader, writer = await asyncio.open_connection(h, 443)\n"), ["open_connection"])
        self.assertEqual(calls("import socket\ns = socket.socket()\ns.connect((h, 443))\n"), ["socket"])
        self.assertEqual(calls("import socket as sk\nwith sk.socket(sk.AF_INET, sk.SOCK_DGRAM) as s:\n    pass\n"), ["socket"])
        self.assertEqual(calls("from socket import socket\nsocket().connect(a)\n"), ["socket"])
        self.assertEqual(calls("from socket import socket as S\nS().connect(a)\n"), ["socket"])
        self.assertEqual(calls("import socket\ntry:\n    pass\nexcept socket.timeout:\n    name = socket.gethostname()\n"), [])     # the module's own name is not a use
        # what the scan does not see (said in fetch_calls_in and above DIRECT_FETCH_REVIEWED): another client, a program started to fetch, a name made at run time
        for unseen in ("import requests\nrequests.get(u)\n", "subprocess.run(['curl', '-O', u])\n", "getattr(urllib.request, 'url' + 'open')(u)\n", "ftplib.FTP(h)\n"):
            self.assertEqual(calls(unseen), [], unseen)
        self.assertEqual(self.tp.fetch_calls_in(MODULE.read_text(encoding="utf-8")), [])        # the policy module opens nothing itself

    def test_every_shipped_file_that_opens_a_connection_itself_has_been_read(self):
        tools = self.shipped_tools()
        for name in ("strata_mcp", "strata_inspect", "quantscope", "strata_bench"):
            self.assertIn(name, tools)                  # (the list is the packaging tool's own: these are in every Control package)
        found = self.tp.direct_fetches(ROOT, tools)
        self.assertGreater(len(found), 10)
        self.assertEqual(sorted(set(found) - set(self.tp.DIRECT_FETCH_REVIEWED)), [],
                         "these shipped files open a connection themselves, not through strata_control/netpolicy.py: read each, then guard it with a hook or add it to "
                         "train_policy.DIRECT_FETCH_REVIEWED with the reason it is no way around the train's download rule")
        self.assertEqual(sorted(set(self.tp.DIRECT_FETCH_REVIEWED) - set(found)), [], "these are listed as read and open no connection any more: take them out of the list")
        for name in found:
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertLessEqual(set(self.tp.direct_fetches(ROOT)), set(found))                     # the self-test's own look is part of this one
        # the two tools that fetch MODEL files by themselves are the ones with a hook; setup.py and the downloaders go through netpolicy
        self.assertIn("tools/quantscope.py", found)
        # a file that only makes a socket is read too: these four bind a local port, speak to the owner's own Unix socket, or read this computer's address
        for name in ("strata_control/owner_transport.py", "strata_control/tune_session.py", "strata_control/updater.py", "strata_cli/launch/access.py"):
            self.assertEqual(sorted(set(found[name])), ["socket"], name)
        self.assertNotIn("tools/strata_inspect.py", found)
        self.assertNotIn("setup.py", found)
        self.assertEqual([n for n in found if n.startswith("strata_control/") and n.rsplit("/", 1)[-1] in ("transfer.py", "feed.py", "models.py", "components.py")], [])


if __name__ == "__main__":
    unittest.main()
