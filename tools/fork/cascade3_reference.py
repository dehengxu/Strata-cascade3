#!/usr/bin/env python3
"""cascade3_reference.py — reference capture and a pure NumPy Mamba-2 harness for
Nemotron-Labs-Cascade-3-30B-A3B (tools/fork, kingdonb/Strata).

Three modes:

  --self-test     CPU only, no weights, no downloads, no GPU. Runs the Mamba-2 reference on
                  tiny synthetic dims and checks that the single-token decode (conv shift +
                  selective_state_update semantics) matches the sequential prefill token for
                  token, that both end with the same conv and SSM states, that the first
                  scan step matches its hand-computed value, and that the gated RMSNorm is
                  the group RMS the fork works from. Needs numpy, nothing else.

  --model-path PATH --out-dir DIR --prompt TEXT
                  Reference capture. Loads the model with transformers (trust_remote_code),
                  runs one forward pass over the prompt and saves the token ids, the
                  first-position logits (and the last-position ones), and the per-layer
                  hidden states into DIR. Needs torch and transformers; run it where the
                  weights live, never in a sandbox without them.

Capture rules:
  - NVIDIA weights only. An id with an org must be nvidia/*; a path or id that names a GGUF
    or an abliterated/Heretic build is refused. The check reads names, not weights.
  - The EOS ids must be [2, 11] (tokenizer and generation config together); a mismatch is
    an error unless --allow-eos-mismatch.
  - DIR must be outside this checkout: captures are big and stay out of git and the release
    tree. --allow-in-repo overrides.

The Mamba-2 mixer facts this fork works from (given with the Cascade-3 work; the capture
re-checks the shapes it can see against the loaded weights and records them in the manifest):

  d_inner 4096 = 64 heads x 64 head_dim, n_groups 8, d_state 128, d_conv 4
  in_proj 10304 out = z 4096 | xBC 6144 | dt 64, and xBC = x 4096 | B 8x128 | C 8x128
  A = -exp(A_log) per head; dt = softplus(dt + dt_bias) per head; D skip per head
  conv: depthwise over the 6144 xBC channels, kernel 4; the decode state keeps the last 4
  columns of the raw xBC projection (the conv input), newest last — mamba_ssm's
  causal_conv1d_update layout
  scan: the SSM state per head is (head_dim, d_state); head h reads B and C group h // 8
  after the scan: y * z, RMS norm over groups of 512 (= d_inner / n_groups), then out_proj

The harness side is pure NumPy on purpose: it is the semantic spec the engine work checks
against, and it runs on a CPU without the CUDA mamba kernels. Torch appears only in the
capture mode; every saved array is written in a form numpy reads back (bf16 as its exact
bits in a uint16 .npy, everything else a plain .npy).

Importing this module runs nothing. numpy is needed for every mode (the checkout's venv has
it: .venv/bin/python tools/fork/cascade3_reference.py --self-test).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import numpy as np
except ImportError as _e:  # a clear message instead of a traceback
    raise SystemExit("cascade3_reference: numpy is missing (%s). Run it with the checkout's venv "
                     "python (.venv/bin/python) or install numpy." % _e)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

MODEL_ID = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
EOS_IDS = [2, 11]

MANIFEST_KIND = "cascade3-reference-capture"
MANIFEST_VERSION = 1

# The Cascade-3 mixer dims (see the docstring for what each means).
CASCADE3 = {
    "d_model": 4096,
    "d_inner": 4096,
    "n_heads": 64,
    "head_dim": 64,
    "n_groups": 8,
    "d_state": 128,
    "d_conv": 4,
}

# Weight names this tool refuses: NVIDIA weights only, never community GGUFs or
# abliterated / Heretic variants.
DENIED_WEIGHT_MARKERS = ("gguf", "heretic", "abliterated", "uncensored")


# ---- the Cascade-3 split arithmetic -----------------------------------------

def cascade3_split_table():
    """The Cascade-3 splits, derived from CASCADE3 and asserted here. Returns the table."""
    f = dict(CASCADE3)
    f["d_z"] = f["d_inner"]                                    # the gate, d_inner wide (expand = 1)
    f["d_xBC"] = f["d_inner"] + 2 * f["n_groups"] * f["d_state"]
    f["d_dt"] = f["n_heads"]                                   # one time step per head
    f["in_proj_out"] = f["d_z"] + f["d_xBC"] + f["d_dt"]
    f["norm_group_size"] = f["d_inner"] // f["n_groups"]
    f["heads_per_group"] = f["n_heads"] // f["n_groups"]
    assert f["n_heads"] * f["head_dim"] == f["d_inner"]
    assert f["d_inner"] % f["n_groups"] == 0
    assert f["n_heads"] % f["n_groups"] == 0
    assert f["in_proj_out"] == 10304
    assert f["d_xBC"] == 6144 and f["d_z"] == 4096 and f["d_dt"] == 64
    assert f["norm_group_size"] == 512 and f["heads_per_group"] == 8
    return f


# ---- the math pieces ---------------------------------------------------------

def softplus(x):
    """softplus(x) = log(1 + exp(x)), stable both ways, with torch's threshold (x > 20 stays x)."""
    x = np.asarray(x)
    return np.where(x > 20.0, x, np.logaddexp(0.0, x))


def silu(x):
    """x * sigmoid(x)."""
    with np.errstate(over="ignore"):  # exp(-x) overflows for very negative x; the result is 0
        return x / (1.0 + np.exp(-x))


def rmsnorm_gated(y, z, weight, group_size, eps=1e-5):
    """The mixer's gated RMSNorm: multiply by the gate z, then RMS-normalize each group of
    group_size trailing elements (x / sqrt(mean(x^2) + eps)), then the elementwise weight.

    This is F.rms_norm on (..., n_groups, group_size) views — the mixer's RMSNormGated
    semantics. Works on any leading shape as long as the last axis is a multiple of
    group_size.
    """
    y = np.asarray(y)
    z = np.asarray(z)
    if y.shape != z.shape:
        raise ValueError("rmsnorm_gated: y %s and z %s must have the same shape" % (y.shape, z.shape))
    x = y * z
    if x.shape[-1] % group_size:
        raise ValueError("rmsnorm_gated: last axis %d is not a multiple of group_size %d"
                         % (x.shape[-1], group_size))
    g = x.reshape(x.shape[:-1] + (-1, group_size))
    var = np.mean(g * g, axis=-1, keepdims=True)
    g = g / np.sqrt(var + eps)
    return g.reshape(x.shape) * weight


class Mamba2Ref:
    """One Mamba-2 mixer layer as pure NumPy, the Cascade-3 layout, one sequence (batch 1).

    decode_step is the engine semantics: a conv state of the last d_conv raw xBC columns
    (newest last) and an SSM state of (n_heads, head_dim, d_state), both updated in place —
    the shift and the update mamba_ssm's causal_conv1d_update and selective_state_update do.
    prefill runs the same math straight off the sequence with no state buffers (the conv
    window is read from the zero-padded sequence, the SSM state is a local running array),
    the way a sequential, non-parallel scan would. The self-test checks the two agree token
    for token and end with the same states.

    All weights must share one float dtype (the self-test uses float64; a capture can hand
    over float32). Biases are optional: pass None where the checkpoint has none.
    """

    def __init__(self, *, d_model, d_inner, n_heads, head_dim, n_groups, d_state, d_conv,
                 in_proj_w, conv_w, dt_bias, A_log, D, norm_w, out_proj_w,
                 in_proj_b=None, conv_b=None, out_proj_b=None,
                 norm_group_size=None, norm_eps=1e-5):
        if n_heads * head_dim != d_inner:
            raise ValueError("n_heads * head_dim = %d, not d_inner %d" % (n_heads * head_dim, d_inner))
        if n_heads % n_groups:
            raise ValueError("n_heads %d is not a multiple of n_groups %d" % (n_heads, n_groups))
        self.d_model = int(d_model)
        self.d_inner = int(d_inner)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.n_groups = int(n_groups)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.d_z = self.d_inner                       # the gate, d_inner wide (expand = 1)
        self.d_xBC = self.d_inner + 2 * self.n_groups * self.d_state
        self.d_dt = self.n_heads
        self.norm_eps = float(norm_eps)
        self.norm_group_size = int(norm_group_size) if norm_group_size else self.d_inner // self.n_groups
        if self.d_inner % self.norm_group_size:
            raise ValueError("d_inner %d is not a multiple of norm_group_size %d"
                             % (self.d_inner, self.norm_group_size))

        w = {"in_proj_w": in_proj_w, "dt_bias": dt_bias, "A_log": A_log, "D": D,
             "norm_w": norm_w, "out_proj_w": out_proj_w, "conv_w": conv_w}
        for name, b in (("in_proj_b", in_proj_b), ("conv_b", conv_b), ("out_proj_b", out_proj_b)):
            if b is not None:
                w[name] = b
        self._weights = {}
        dtypes = set()
        for name, a in w.items():
            a = np.asarray(a)
            if a.dtype.kind != "f":
                raise TypeError("%s must be a float array, got %s" % (name, a.dtype))
            dtypes.add(a.dtype)
            self._weights[name] = a
        if len(dtypes) > 1:
            raise ValueError("the weights must share one dtype, got %s" % sorted(str(d) for d in dtypes))
        self.dtype = dtypes.pop()

        self.in_proj_w = self._weights["in_proj_w"]
        if self.in_proj_w.shape != (self.d_z + self.d_xBC + self.d_dt, self.d_model):
            raise ValueError("in_proj_w is %s, expected (%d, %d) (z %d | xBC %d | dt %d)"
                             % (self.in_proj_w.shape, self.d_z + self.d_xBC + self.d_dt, self.d_model,
                                self.d_z, self.d_xBC, self.d_dt))
        conv_w = self._weights["conv_w"]
        if conv_w.ndim == 3 and conv_w.shape[1] == 1:
            conv_w = conv_w[:, 0, :]
        if conv_w.shape != (self.d_xBC, self.d_conv):
            raise ValueError("conv_w is %s, expected (%d, %d) (depthwise over the xBC channels)"
                             % (conv_w.shape, self.d_xBC, self.d_conv))
        self.conv_w = conv_w
        for name, shape in (("dt_bias", (self.d_dt,)), ("A_log", (self.d_dt,)), ("D", (self.d_dt,)),
                            ("norm_w", (self.d_inner,)), ("out_proj_w", (self.d_model, self.d_inner))):
            if self._weights[name].shape != shape:
                raise ValueError("%s is %s, expected %s" % (name, self._weights[name].shape, shape))
        for name in ("in_proj_b", "conv_b", "out_proj_b"):
            if name in self._weights and self._weights[name].ndim != 1:
                raise ValueError("%s must be 1-D" % name)
        if "conv_b" in self._weights and self._weights["conv_b"].shape[0] != self.d_xBC:
            raise ValueError("conv_b is %s, expected (%d,)" % (self._weights["conv_b"].shape, self.d_xBC))

        self.in_proj_b = self._weights.get("in_proj_b")
        self.conv_b = self._weights.get("conv_b")
        self.out_proj_b = self._weights.get("out_proj_b")
        self.dt_bias = self._weights["dt_bias"]
        self.A = -np.exp(self._weights["A_log"])      # A = -exp(A_log), negative per head
        self.D = self._weights["D"]
        self.norm_w = self._weights["norm_w"]
        self.out_proj_w = self._weights["out_proj_w"]
        # head h reads B and C group h // (n_heads // n_groups)
        self.head_group = (np.arange(self.n_heads) // (self.n_heads // self.n_groups)).astype(np.int64)

    def init_states(self):
        """Zero conv and SSM states: (d_xBC, d_conv) and (n_heads, head_dim, d_state)."""
        return (np.zeros((self.d_xBC, self.d_conv), dtype=self.dtype),
                np.zeros((self.n_heads, self.head_dim, self.d_state), dtype=self.dtype))

    # -- the two paths --

    def decode_step(self, hidden, conv_state, ssm_state):
        """One token in, one mixer output out. hidden (d_model,); conv_state (d_xBC, d_conv)
        holds the last d_conv raw xBC columns, newest last; ssm_state (n_heads, head_dim,
        d_state). Both states are updated in place. Returns (out, y_raw): out is the mixer
        output (d_model,), y_raw the pre-norm scan output (d_inner,)."""
        hidden = np.asarray(hidden)
        if hidden.shape != (self.d_model,):
            raise ValueError("hidden is %s, expected (%d,)" % (hidden.shape, self.d_model))
        if conv_state.shape != (self.d_xBC, self.d_conv):
            raise ValueError("conv_state is %s, expected (%d, %d)" % (conv_state.shape, self.d_xBC, self.d_conv))
        if ssm_state.shape != (self.n_heads, self.head_dim, self.d_state):
            raise ValueError("ssm_state is %s, expected (%d, %d, %d)"
                             % (ssm_state.shape, self.n_heads, self.head_dim, self.d_state))
        proj = hidden @ self.in_proj_w.T
        if self.in_proj_b is not None:
            proj = proj + self.in_proj_b
        z = proj[: self.d_z]
        xbc_new = proj[self.d_z: self.d_z + self.d_xBC]
        dt = proj[self.d_z + self.d_xBC:]
        xbc_t = silu(self.causal_conv1d_update(xbc_new, conv_state))
        x, B, C = self._split_xbc(xbc_t)
        y = self.selective_state_update(x, B, C, dt, ssm_state).reshape(-1)
        normed = rmsnorm_gated(y, z, self.norm_w, self.norm_group_size, self.norm_eps)
        out = normed @ self.out_proj_w.T
        if self.out_proj_b is not None:
            out = out + self.out_proj_b
        return out, y

    def causal_conv1d_update(self, xbc_new, conv_state):
        """The conv shift: state slides one column left, the new raw xBC column lands last,
        and the output is the depthwise dot of the window (weight index 0 on the oldest
        column) plus the bias. Returns the conv output column (d_xBC,)."""
        conv_state[:, :-1] = conv_state[:, 1:]
        conv_state[:, -1] = xbc_new
        out = np.sum(self.conv_w * conv_state, axis=1)
        if self.conv_b is not None:
            out = out + self.conv_b
        return out

    def selective_state_update(self, x, B, C, dt, ssm_state):
        """One scan step, in place on ssm_state: dt = softplus(dt + dt_bias) per head, the
        state decays by exp(dt * A) and takes in dt * x * B; the output is the state read
        out with C plus the D skip. x (n_heads, head_dim); B, C (n_groups, d_state);
        dt (n_heads,). Returns y (n_heads, head_dim)."""
        dt = softplus(dt + self.dt_bias)
        decay = np.exp(dt * self.A)
        B_h = B[self.head_group]
        C_h = C[self.head_group]
        ssm_state *= decay[:, None, None]
        ssm_state += (dt[:, None] * x)[:, :, None] * B_h[:, None, :]
        y = np.einsum("hds,hs->hd", ssm_state, C_h) + self.D[:, None] * x
        return y

    def prefill(self, H):
        """H (seq, d_model) in. The whole sequence, token by token, with no state buffers:
        each conv window is read straight off the zero-padded sequence and the SSM state is
        a local running array. Returns (outs (seq, d_model), y_raw (seq, d_inner),
        conv_state (d_xBC, d_conv), ssm_state (n_heads, head_dim, d_state)) — the states a
        decode started after this prefill must hold."""
        H = np.asarray(H)
        if H.ndim != 2 or H.shape[1] != self.d_model:
            raise ValueError("H is %s, expected (seq, %d)" % (H.shape, self.d_model))
        seq = H.shape[0]
        P = H @ self.in_proj_w.T
        if self.in_proj_b is not None:
            P = P + self.in_proj_b
        Z = P[:, : self.d_z]
        xbc_raw = P[:, self.d_z: self.d_z + self.d_xBC]
        DT = P[:, self.d_z + self.d_xBC:]

        # conv over the whole sequence: window k of token t is xbc_raw[t - d_conv + 1 + k],
        # zero when that index is negative
        padded = np.zeros((seq + self.d_conv - 1, self.d_xBC), dtype=xbc_raw.dtype)
        padded[self.d_conv - 1:] = xbc_raw
        conv_out = np.zeros_like(xbc_raw)
        for k in range(self.d_conv):
            conv_out += self.conv_w[:, k] * padded[k: k + seq]
        if self.conv_b is not None:
            conv_out = conv_out + self.conv_b
        XBC = silu(conv_out)

        ys = []
        ssm_state = np.zeros((self.n_heads, self.head_dim, self.d_state), dtype=XBC.dtype)
        ngs = self.n_groups * self.d_state
        for t in range(seq):
            x = XBC[t, : self.d_inner].reshape(self.n_heads, self.head_dim)
            B = XBC[t, self.d_inner: self.d_inner + ngs].reshape(self.n_groups, self.d_state)
            C = XBC[t, self.d_inner + ngs:].reshape(self.n_groups, self.d_state)
            dt = softplus(DT[t] + self.dt_bias)
            decay = np.exp(dt * self.A)
            B_h = B[self.head_group]
            C_h = C[self.head_group]
            ssm_state = ssm_state * decay[:, None, None] + (dt[:, None] * x)[:, :, None] * B_h[:, None, :]
            ys.append((np.einsum("hds,hs->hd", ssm_state, C_h) + self.D[:, None] * x).reshape(-1))
        y = np.asarray(ys)
        normed = rmsnorm_gated(y, Z, self.norm_w, self.norm_group_size, self.norm_eps)
        outs = normed @ self.out_proj_w.T
        if self.out_proj_b is not None:
            outs = outs + self.out_proj_b

        conv_state = np.zeros((self.d_xBC, self.d_conv), dtype=xbc_raw.dtype)
        for k in range(self.d_conv):
            src = seq - self.d_conv + k
            if src >= 0:
                conv_state[:, k] = xbc_raw[src]
        return outs, y, conv_state, ssm_state

    def _split_xbc(self, xbc_t):
        ngs = self.n_groups * self.d_state
        x = xbc_t[: self.d_inner].reshape(self.n_heads, self.head_dim)
        B = xbc_t[self.d_inner: self.d_inner + ngs].reshape(self.n_groups, self.d_state)
        C = xbc_t[self.d_inner + ngs:].reshape(self.n_groups, self.d_state)
        return x, B, C


# ---- capture storage (numpy side; capture() converts the torch tensors first) ------------

def pack_bf16_bits(a):
    """float32 in, the bf16 bit patterns out as uint16 (round to nearest even on the dropped
    16 bits, the way a bf16 cast rounds). A value that is already bf16-representable is kept
    exactly; capture uses the tensor's own bits, so nothing is rounded there."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32)
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def unpack_bf16_bits(bits):
    """The bf16 bit patterns (uint16) back to float32, exactly."""
    bits = np.ascontiguousarray(bits, dtype=np.uint32)
    return (bits << 16).view(np.float32)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_npy(out_dir, name, payload):
    p = out_dir / name
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, payload)
    return p


def save_capture_arrays(out_dir, token_ids, logits_first, logits_last, hidden_payloads):
    """Writes one capture's arrays and returns the manifest 'files' entries (name, format,
    logical shape, sha256). hidden_payloads: (name, payload, format, logical shape) per
    layer, payload already in its storage form (uint16 bf16 bits or a float .npy array)."""
    out_dir = Path(out_dir)
    entries = {}
    for key, name, arr in (("token_ids", "token_ids.npy", token_ids),
                           ("logits_first", "logits_first.npy", logits_first),
                           ("logits_last", "logits_last.npy", logits_last)):
        p = _save_npy(out_dir, name, arr)
        entries[key] = {"name": name, "shape": list(arr.shape), "sha256": _sha256(p)}
    hidden = []
    for name, payload, fmt, logical in hidden_payloads:
        p = _save_npy(out_dir, name, payload)
        hidden.append({"name": name, "format": fmt, "shape": list(logical), "sha256": _sha256(p)})
    entries["hidden_states"] = hidden
    return entries


def load_hidden_npy(path, fmt):
    """One saved hidden-state file back to float32. 'bfloat16-bits' files hold the exact
    bf16 bits as uint16; the others load as saved."""
    a = np.load(path)
    if fmt == "bfloat16-bits":
        a = unpack_bf16_bits(a)
    return a


def read_capture(out_dir):
    """Reads a capture back (numpy only): the manifest, the token ids, both logit rows and
    the hidden states as float32 (bf16 entries decoded from their bits)."""
    d = Path(out_dir)
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != MANIFEST_KIND:
        raise ValueError("%s is not a %s capture (kind %r)" % (d, MANIFEST_KIND, manifest.get("kind")))
    files = manifest["files"]
    out = {
        "manifest": manifest,
        "token_ids": np.load(d / files["token_ids"]["name"]),
        "logits_first": np.load(d / files["logits_first"]["name"]),
        "logits_last": np.load(d / files["logits_last"]["name"]),
        "hidden": [load_hidden_npy(d / e["name"], e["format"]) for e in files["hidden_states"]],
    }
    return out


def write_manifest(out_dir, manifest):
    p = Path(out_dir) / "manifest.json"
    p.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


# ---- capture guards -----------------------------------------------------------------------

def ensure_outside_repo(out_dir, allow=False):
    """Captures stay out of the checkout: they are big and never enter git or a release."""
    root = ROOT.resolve()
    d = Path(os.path.abspath(os.path.expanduser(str(out_dir))))
    if d == root or root in d.parents:
        if allow:
            print("note: --allow-in-repo: the capture lands inside the checkout (%s)" % d)
            return
        raise SystemExit("cascade3_reference: --out-dir %s is inside this checkout; captures stay "
                         "outside git and the release tree (move it out, or --allow-in-repo)." % d)


def guard_nvidia_weights(model_path):
    """NVIDIA weights only. An id with an org must be nvidia/*; a path or id that names a
    GGUF or an abliterated/Heretic build is refused. The check reads names, not weights."""
    p = str(model_path).strip()
    low = p.lower()
    for m in DENIED_WEIGHT_MARKERS:
        if m in low:
            raise SystemExit("cascade3_reference: %r carries %r — this tool captures NVIDIA weights "
                             "only (never community GGUFs or abliterated/Heretic builds)." % (p, m))
    if "/" in p:
        org = p.split("/", 1)[0].strip().lower()
        if org != "nvidia":
            raise SystemExit("cascade3_reference: %r is not an nvidia/* id — this tool captures "
                             "NVIDIA weights only." % p)


def _flat_eos(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple, set)):
        return [int(x) for x in v]
    return [int(v)]


def check_eos(tokenizer, model, allow_mismatch=False):
    """The tokenizer's and the generation config's EOS ids together must be [2, 11]."""
    want = set(EOS_IDS)
    got = set(_flat_eos(getattr(tokenizer, "eos_token_id", None)))
    gen = getattr(model, "generation_config", None)
    if gen is not None:
        got |= set(_flat_eos(getattr(gen, "eos_token_id", None)))
    if got != want:
        msg = "EOS ids are %s, expected %s — this tool captures %s only" % (sorted(got), EOS_IDS, MODEL_ID)
        if allow_mismatch:
            print("note: %s (--allow-eos-mismatch)" % msg)
            return sorted(got)
        raise SystemExit(msg + " (--allow-eos-mismatch to override)")
    return sorted(got)


# ---- capture ------------------------------------------------------------------------------

def find_mixer_in_proj_names(model, out_features):
    """Best effort: the Linear modules whose out_features is the mixer's in_proj width
    (10304 for Cascade-3). Names and weight shapes go into the manifest; finding none is a
    note, not an error (remote code can name things its own way)."""
    found = []
    try:
        for name, mod in model.named_modules():
            if mod.__class__.__name__ == "Linear" and int(getattr(mod, "out_features", -1)) == int(out_features):
                wshape = getattr(mod, "weight", None)
                found.append({"name": name,
                              "in_proj_shape": [int(x) for x in wshape.shape] if wshape is not None else None})
    except Exception as e:  # informational only
        print("note: the mixer scan failed (%s)" % e)
        return []
    return found


def capture(args):
    """The reference capture: load, one forward pass, save. Needs torch and transformers."""
    out_dir = Path(os.path.abspath(os.path.expanduser(args.out_dir)))
    ensure_outside_repo(out_dir, allow=args.allow_in_repo)
    guard_nvidia_weights(args.model_path)
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise SystemExit("capture needs torch and transformers (the self-test runs without them): %s" % e)

    model_path = os.path.expanduser(args.model_path)
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    print("loading tokenizer %s (trust_remote_code=True)" % model_path)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    try:
        import accelerate  # noqa: F401
        have_accelerate = True
    except ImportError:
        have_accelerate = False

    def _load(**extra):
        kw = dict(trust_remote_code=True, dtype=dt, attn_implementation="eager")
        kw.update(extra)
        try:
            return AutoModelForCausalLM.from_pretrained(model_path, **kw)
        except TypeError:  # older transformers name the argument torch_dtype
            kw.pop("dtype")
            kw["torch_dtype"] = dt
            return AutoModelForCausalLM.from_pretrained(model_path, **kw)

    device = args.device
    if device in (None, "cuda") and torch.cuda.is_available() and have_accelerate:
        print("loading the model (%s, device_map=auto over GPU and CPU RAM)..." % args.dtype)
        model = _load(device_map="auto")
    else:
        target = "cuda" if (device == "cuda" or (device is None and torch.cuda.is_available())) else "cpu"
        if target == "cuda" and not have_accelerate:
            print("note: accelerate is not installed — loading straight onto %s; for a 30B model "
                  "install accelerate so device_map=auto can spread it over GPU and CPU RAM." % target)
        print("loading the model (%s, then onto %s)..." % (args.dtype, target))
        model = _load()
        model.to(target)
    model.eval()

    eos_seen = check_eos(tok, model, allow_mismatch=args.allow_eos_mismatch)

    enc = tok(args.prompt, return_tensors="pt", add_special_tokens=True)
    ids = enc["input_ids"]
    seq_len = int(ids.shape[1])
    if args.max_prompt_tokens and seq_len > args.max_prompt_tokens:
        raise SystemExit("the prompt is %d tokens (limit %d; --max-prompt-tokens 0 disables the limit)"
                         % (seq_len, args.max_prompt_tokens))

    print("forward pass: %d tokens on %s" % (seq_len, model.device))
    with torch.no_grad():
        out = model(input_ids=ids.to(model.device), use_cache=False, output_hidden_states=True)
    hs = getattr(out, "hidden_states", None)
    if hs is None:
        raise SystemExit("the model returned no hidden states (output_hidden_states=True did not "
                         "reach its code); capture needs the per-layer states")
    logits = out.logits
    logits_first = logits[0, 0].detach().to("cpu").to(torch.float32).numpy().copy()
    logits_last = logits[0, -1].detach().to("cpu").to(torch.float32).numpy().copy()

    def hidden_payload(t):
        """One hidden-state tensor in its storage form. bf16 goes over as its exact bits."""
        t = t.detach().to("cpu").contiguous()[0]  # batch is 1
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy().copy(), "bfloat16-bits", np.float32
        if t.dtype == torch.float32:
            return t.numpy().copy(), "float32", np.float32
        if t.dtype == torch.float16:
            return t.numpy().copy(), "float16", np.float16
        raise SystemExit("unexpected hidden-state dtype %s (run capture with --dtype bfloat16, "
                         "float16 or float32)" % t.dtype)

    hidden_payloads = []
    for i, h in enumerate(hs):
        payload, fmt, logical = hidden_payload(h)
        hidden_payloads.append(("hidden/layer_%03d.npy" % i, payload, fmt, tuple(int(x) for x in payload.shape)))

    ids_np = ids.detach().to("cpu").numpy().astype(np.int64)
    entries = save_capture_arrays(out_dir, ids_np, logits_first, logits_last, hidden_payloads)
    del out, hs, logits, hidden_payloads

    table = cascade3_split_table()
    config = model.config
    manifest = {
        "kind": MANIFEST_KIND,
        "version": MANIFEST_VERSION,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "requested": args.model_path,
            "resolved": str(getattr(config, "name_or_path", getattr(config, "_name_or_path", model_path))),
            "hidden_size": getattr(config, "hidden_size", None),
            "num_hidden_layers": getattr(config, "num_hidden_layers", None),
            "vocab_size": getattr(config, "vocab_size", None),
            "dtype": args.dtype,
        },
        "eos": {"expected": EOS_IDS, "seen": eos_seen},
        "prompt": args.prompt,
        "seq_len": seq_len,
        "add_special_tokens": True,
        "cascade3_facts": table,
        "mixers": {"expected_in_proj_out": table["in_proj_out"],
                   "found": find_mixer_in_proj_names(model, table["in_proj_out"])},
        "files": entries,
        "hidden_states_note": "layer_000 is the embedding output (block 0's input); layer_i is "
                              "block i-1's output; the last entry feeds the final norm and "
                              "lm_head, which give the logits",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "numpy": np.__version__},
    }
    write_manifest(out_dir, manifest)

    total = sum((_sha256(out_dir / e["name"]) and os.path.getsize(out_dir / e["name"]))
                for e in [entries["token_ids"], entries["logits_first"], entries["logits_last"]]
                + entries["hidden_states"])
    print("saved %d files to %s (%.1f MB): %d token ids, logits %s (first) and %s (last), "
          "%d hidden states, manifest.json"
          % (3 + len(entries["hidden_states"]) + 1, out_dir, total / 1e6, seq_len,
             list(logits_first.shape), list(logits_last.shape), len(entries["hidden_states"])))
    return 0


# ---- self-test ----------------------------------------------------------------------------

def _tiny_mixer(rng):
    """A Mamba2Ref on synthetic dims that exercise every split: 4 heads x 3 (d_inner 12),
    2 B/C groups, d_state 5, d_conv 4, d_model 7 (deliberately different from d_inner).
    in_proj 48 out = z 12 | xBC 32 | dt 4; norm groups of 6."""
    total = 12 + (12 + 2 * 2 * 5) + 4
    return Mamba2Ref(
        d_model=7, d_inner=12, n_heads=4, head_dim=3, n_groups=2, d_state=5, d_conv=4,
        in_proj_w=rng.standard_normal((total, 7)) * 0.3,
        in_proj_b=rng.standard_normal(total) * 0.1,
        conv_w=rng.standard_normal((12 + 20, 4)) * 0.3,
        conv_b=rng.standard_normal(12 + 20) * 0.1,
        dt_bias=rng.standard_normal(4) * 0.5,
        A_log=rng.standard_normal(4) * 0.3,
        D=rng.standard_normal(4) * 0.5,
        norm_w=1.0 + rng.standard_normal(12) * 0.2,
        out_proj_w=rng.standard_normal((7, 12)) * 0.3,
        out_proj_b=rng.standard_normal(7) * 0.1,
        norm_eps=1e-5,
    )


def _rmsnorm_checks(rng, check):
    """The gated RMSNorm against hand-computed values and its invariants."""
    eps = 0.0
    y = np.array([[3.0, 4.0, 0.5, -1.5]])         # two groups of 2, both non-zero
    z = np.array([[1.0, 1.0, 1.0, 1.0]])
    w = np.array([2.0, 3.0, 5.0, 7.0])
    expect = np.array([[3.0 / 12.5 ** 0.5 * 2.0, 4.0 / 12.5 ** 0.5 * 3.0,
                        0.5 / 1.25 ** 0.5 * 5.0, -1.5 / 1.25 ** 0.5 * 7.0]])  # mean square per group
    got = rmsnorm_gated(y, z, w, group_size=2, eps=eps)
    check("gated RMSNorm, hand-computed groups (eps 0)", np.allclose(got, expect, rtol=0, atol=1e-12),
          "got %s" % np.array2string(got[0], precision=6))

    # scaling the input and the gate by a constant cancels
    got_scaled = rmsnorm_gated(y * 3.0, z * 3.0, w, group_size=2, eps=eps)
    check("gated RMSNorm is scale invariant (input and gate)", np.allclose(got_scaled, got, rtol=0, atol=1e-12))

    # the gate multiplies in before the norm: a zero gate zeroes the group (with the
    # mixer's eps; with eps 0 a zero group is 0/0)
    z_zero = np.array([[0.0, 0.0, 1.0, 1.0]])
    got_zero = rmsnorm_gated(y, z_zero, w, group_size=2, eps=1e-5)
    check("a zero gate zeroes the group", np.all(got_zero[0, :2] == 0.0) and got_zero[0, 2] != 0.0)

    # eps sits inside the sqrt: ones give w / sqrt(1 + eps)
    y1 = np.ones((2, 6))
    got1 = rmsnorm_gated(y1, np.ones_like(y1), np.ones(6), group_size=3, eps=1e-5)
    want = 1.0 / (1.0 + 1e-5) ** 0.5
    check("eps sits inside the sqrt", np.allclose(got1, want, rtol=0, atol=1e-15),
          "1/sqrt(1+1e-5) = %.15f" % want)

    # groups are independent: changing group 1 leaves group 0 alone
    y2 = y.copy()
    y2[0, 2:] += 100.0
    got2 = rmsnorm_gated(y2, z, w, group_size=2, eps=eps)
    check("RMS groups are independent", np.allclose(got2[0, :2], got[0, :2], rtol=0, atol=1e-12))

    # a multi-token batch normalizes per row
    Y = rng.standard_normal((5, 8))
    Zb = rng.standard_normal((5, 8))
    Wb = rng.standard_normal(8)
    gotb = rmsnorm_gated(Y, Zb, Wb, group_size=4, eps=1e-5)
    row = rmsnorm_gated(Y[3], Zb[3], Wb, group_size=4, eps=1e-5)
    check("RMSNorm normalizes per row (batch)", np.allclose(gotb[3], row, rtol=1e-12, atol=1e-12))


def _bf16_and_capture_checks(rng, check):
    """The bf16 bit codec and a full mini capture write/read round trip."""
    exact = np.array([0.0, -0.0, 1.0, -1.0, 1.5, -2.25, 1.0078125, 1024.0, 0.3125,
                      float("inf"), float("-inf")], dtype=np.float32)
    back = unpack_bf16_bits(pack_bf16_bits(exact))
    check("bf16 round trip keeps bf16-representable values", np.array_equal(back, exact))

    # round to nearest even: the midpoint between 1.0 and 1 + 2^-7 (f32 0x3F808000) goes
    # down (ties to even), a hair above it goes up to 1 + 2^-7 (f32 0x3F810000)
    mid = np.uint32(0x3F808000).view(np.float32)
    above = np.uint32(0x3F808001).view(np.float32)
    m = unpack_bf16_bits(pack_bf16_bits(np.array([mid, above], dtype=np.float32)))
    one_up = np.uint32(0x3F810000).view(np.float32)
    check("bf16 packing rounds to nearest even",
          m[0] == np.float32(1.0) and m[1] == one_up)

    x = rng.standard_normal(1000).astype(np.float32)
    check("bf16 packing is idempotent",
          np.array_equal(pack_bf16_bits(unpack_bf16_bits(pack_bf16_bits(x))), pack_bf16_bits(x)))

    scratch = ROOT / ".scratch" / "cascade3-selftest"
    try:
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True)
        ids = np.array([7, 9, 2, 11], dtype=np.int64)
        logits = rng.standard_normal(5).astype(np.float32)
        hid = (rng.standard_normal((2, 6)) * 4.0).astype(np.float32)
        stored = unpack_bf16_bits(pack_bf16_bits(hid))   # what bf16 storage keeps
        payloads = [("hidden/layer_000.npy", pack_bf16_bits(hid), "bfloat16-bits", (2, 6)),
                    ("hidden/layer_001.npy", hid.copy(), "float32", (2, 6))]
        entries = save_capture_arrays(scratch, ids, logits, logits.copy(), payloads)
        manifest = {"kind": MANIFEST_KIND, "version": MANIFEST_VERSION,
                    "model": {"requested": "self-test", "dtype": "bfloat16"},
                    "eos": {"expected": EOS_IDS}, "prompt": "self test", "seq_len": 4,
                    "files": entries, "versions": {"numpy": np.__version__}}
        write_manifest(scratch, manifest)
        back = read_capture(scratch)
        ok = (np.array_equal(back["token_ids"], ids)
              and np.array_equal(back["logits_first"], logits)
              and np.array_equal(back["logits_last"], logits)
              and np.array_equal(back["hidden"][0], stored)
              and np.array_equal(back["hidden"][1], hid)
              and back["manifest"]["prompt"] == "self test")
        check("mini capture write/read round trip", ok,
              "%d hidden states read back" % len(back["hidden"]))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def self_test():
    print("cascade3_reference self-test (numpy %s, seed 1234)" % np.__version__)
    rng = np.random.default_rng(1234)
    failures = []

    def check(name, ok, detail=""):
        print("  %s %s%s" % ("PASS" if ok else "FAIL", name, (" — " + detail) if detail else ""))
        if not ok:
            failures.append(name)

    # 1) the Cascade-3 split arithmetic
    t = cascade3_split_table()
    ok = (t["d_z"] == 4096 and t["d_xBC"] == 6144 and t["d_dt"] == 64 and t["in_proj_out"] == 10304
          and t["norm_group_size"] == 512 and t["heads_per_group"] == 8)
    check("Cascade-3 splits: z 4096 | xBC 6144 | dt 64 = in_proj 10304, norm groups of 512", ok)

    # 2) decode (conv shift + selective_state_update) == sequential prefill, token for token
    ref = _tiny_mixer(rng)
    for seq in (17, 2):
        H = rng.standard_normal((seq, 7))
        outs_p, y_p, conv_p, ssm_p = ref.prefill(H)
        conv_d, ssm_d = ref.init_states()
        outs_d, y_d = [], []
        for tok in range(seq):
            o, y = ref.decode_step(H[tok], conv_d, ssm_d)
            outs_d.append(o)
            y_d.append(y)
        outs_d = np.asarray(outs_d)
        y_d = np.asarray(y_d)
        dy = float(np.max(np.abs(y_d - y_p)))
        do = float(np.max(np.abs(outs_d - outs_p)))
        check("decode == sequential prefill, seq %d (y_raw and out)" % seq,
              np.allclose(y_d, y_p, rtol=1e-9, atol=1e-9) and np.allclose(outs_d, outs_p, rtol=1e-9, atol=1e-9),
              "max|dy| %.2e, max|dout| %.2e" % (dy, do))
        ds = float(np.max(np.abs(ssm_d - ssm_p)))
        check("final SSM state matches, seq %d" % seq,
              np.allclose(ssm_d, ssm_p, rtol=1e-9, atol=1e-9), "max|dssm| %.2e" % ds)

        # the conv state must be exactly the last d_conv raw xBC columns (zero padded),
        # oldest first — the layout a decode resumes from
        P = H @ ref.in_proj_w.T + ref.in_proj_b
        xbc_raw = P[:, ref.d_z: ref.d_z + ref.d_xBC]
        exp = np.zeros((ref.d_xBC, ref.d_conv))
        for k in range(ref.d_conv):
            src = seq - ref.d_conv + k
            if src >= 0:
                exp[:, k] = xbc_raw[src]
        dc = float(np.max(np.abs(conv_d - exp)))
        dcp = float(np.max(np.abs(conv_p - exp)))
        check("final conv state = the last %d raw xBC columns, oldest first (seq %d)" % (ref.d_conv, seq),
              dc < 1e-12 and dcp < 1e-12, "decode %.2e, prefill %.2e" % (dc, dcp))

    # 3) the first scan step, hand-computed: from zero states, state = dt * x (x) B and
    #    y = dt * x * (B . C) + D * x
    H = rng.standard_normal((1, 7))
    conv0, ssm0 = ref.init_states()
    _, y0 = ref.decode_step(H[0], conv0, ssm0)
    P0 = H[0] @ ref.in_proj_w.T + ref.in_proj_b
    xbc0 = silu(ref.conv_w[:, -1] * P0[ref.d_z: ref.d_z + ref.d_xBC] + ref.conv_b)
    x0 = xbc0[:12].reshape(4, 3)
    B0 = xbc0[12:22].reshape(2, 5)
    C0 = xbc0[22:32].reshape(2, 5)
    dt0 = softplus(P0[44:] + ref.dt_bias)
    B_h, C_h = B0[ref.head_group], C0[ref.head_group]
    y_hand = (dt0[:, None] * x0 * np.einsum("hs,hs->h", B_h, C_h)[:, None]) + ref.D[:, None] * x0
    d0 = float(np.max(np.abs(y0 - y_hand.reshape(12))))
    check("first scan step matches the hand-computed value", d0 < 1e-12, "max|dy| %.2e" % d0)

    # 4) the gated RMSNorm math
    _rmsnorm_checks(rng, check)

    # 5) the bf16 codec and a mini capture round trip
    _bf16_and_capture_checks(rng, check)

    if failures:
        print("%d self-test check(s) FAILED: %s" % (len(failures), ", ".join(failures)))
        return 1
    print("all self-tests passed")
    return 0


# ---- CLI ----------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Cascade-3 reference capture and pure NumPy Mamba-2 harness "
                    "(--self-test runs on CPU with no weights; capture needs torch+transformers)")
    ap.add_argument("--self-test", action="store_true",
                    help="run the CPU self-test on tiny synthetic dims (no model, no download)")
    ap.add_argument("--model-path", default=MODEL_ID,
                    help="the model to capture (default: %s; NVIDIA weights only)" % MODEL_ID)
    ap.add_argument("--out-dir", help="where the capture goes (must be outside this checkout)")
    ap.add_argument("--prompt", help="the prompt text to capture with")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None,
                    help="cuda (default when torch sees a GPU) or cpu")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--max-prompt-tokens", type=int, default=8192,
                    help="refuse prompts longer than this (0 disables the limit)")
    ap.add_argument("--allow-eos-mismatch", action="store_true",
                    help="capture even when the EOS ids are not [2, 11]")
    ap.add_argument("--allow-in-repo", action="store_true",
                    help="allow --out-dir inside this checkout (captures belong outside)")
    args = ap.parse_args(argv)
    if args.self_test:
        if args.out_dir or args.prompt or args.device:
            ap.error("--self-test runs alone (no --out-dir, --prompt or --device)")
        return self_test()
    if not (args.out_dir and args.prompt):
        ap.error("capture needs --out-dir and --prompt (or run --self-test)")
    return capture(args)


if __name__ == "__main__":
    sys.exit(main())
