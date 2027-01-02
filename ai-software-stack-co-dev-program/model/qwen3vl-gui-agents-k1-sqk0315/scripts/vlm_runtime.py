#!/usr/bin/env python3
"""Minimal ONNX runtime for Qwen3-VL-2B GUI agents (UI-Venus / GUI-Owl) on K1.

The four exported graphs are:
  vision_encoder.onnx : fixed grid (pixel_values -> image_embeds + deepstack_*)
  llm_prefill_sN.onnx : prompt pass, writes the KV cache
  llm_decode_cM.onnx  : one token pass against a fixed-size KV cache
  lm_head.onnx        : hidden -> logits

The host side builds the chat template, tokenises, computes the interleaved
mRoPE cos/sin table, splices image features into the text embeddings and adds
the deepstack visual features at the image-token positions (first three decoder
layers).  No torch / transformers is needed at runtime.
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import jinja2
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_prompts import (  # noqa: E402
    UI_VENUS_WEB_PROMPT,
    UI_VENUS_MOBILE_PROMPT,
    GUI_OWL_SYSTEM_PROMPT,
    GUI_OWL_INSTRUCTION_PROMPT,
)

_EP_REGISTERED = False


# ---------------------------------------------------------------------------
# ONNX Runtime session
# ---------------------------------------------------------------------------

def make_session(path: str, backend: str = "cpu", threads: int = 4,
                 disable_fallback: bool = False, ep_options: Optional[Dict[str, str]] = None,
                 graph_opt: str = "all", mem_arena: bool = True):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    levels = {
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    }
    opts.graph_optimization_level = levels[graph_opt]
    opts.enable_cpu_mem_arena = mem_arena
    opts.intra_op_num_threads = threads if backend == "cpu" else 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.qdqisint8allowed", "1")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
    if disable_fallback:
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if backend == "ep":
        global _EP_REGISTERED
        import onnxruntime_ep_spacemit as ep

        if not _EP_REGISTERED:
            ort.register_execution_provider_library("spacemit_ep", ep.get_library_path())
            _EP_REGISTERED = True
        devices = [d for d in ort.get_ep_devices() if d.ep_name == ep.get_ep_name()]
        if not devices:
            raise RuntimeError("SpacemiT EP reported no usable device")
        provider_options = {
            "SPACEMIT_EP_IMPL_BACKEND": "default",
            "SPACEMIT_EP_INTRA_THREAD_NUM": str(threads),
            "SPACEMIT_EP_INTER_THREAD_NUM": "1",
            "SPACEMIT_EP_DENSE_ACCURACY_LEVEL": "0",
        }
        if ep_options:
            provider_options.update(ep_options)
        opts.add_provider_for_devices(devices[:1], provider_options)
        sess = ort.InferenceSession(path, sess_options=opts)
    else:
        sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
    print(f"[vlm_runtime] {os.path.basename(path)}: providers={sess.get_providers()}",
          file=sys.stderr, flush=True)
    return sess


# ---------------------------------------------------------------------------
# safetensors row reader (BF16/F16/F32 -> float16)
# ---------------------------------------------------------------------------

def _st_header(path: str):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n)), 8 + n


class EmbeddingReader:
    """Read embedding rows straight from model.safetensors (no torch)."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        npy = os.path.join(model_dir, "embed_tokens.npy")
        if os.path.exists(npy):
            self._npy = np.load(npy, mmap_mode="r")
            self.shape = list(self._npy.shape)
            self.dtype = str(self._npy.dtype)
            self._mm = None
            return
        self._npy = None
        shard = os.path.join(model_dir, "model.safetensors")
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as f:
                wmap = json.load(f)["weight_map"]
            cand = [k for k in wmap if k.endswith("embed_tokens.weight")]
            if not cand:
                raise RuntimeError("no embed_tokens.weight in index")
            self.key = cand[0]
            shard = os.path.join(model_dir, wmap[self.key])
        else:
            hdr, _ = _st_header(shard)
            cand = [k for k in hdr if k.endswith("embed_tokens.weight")]
            if not cand:
                raise RuntimeError("no embed_tokens.weight in safetensors")
            self.key = sorted(cand)[0]
        self.path = shard
        self._hdr, self._base = _st_header(shard)
        self._meta = self._hdr[self.key]
        self.shape = list(self._meta["shape"])
        self.dtype = self._meta["dtype"]
        self._start, self._end = self._meta["data_offsets"]
        self._row_bytes = (self._end - self._start) // self.shape[0]
        self._mm = np.memmap(shard, dtype=np.uint8, mode="r", offset=self._base + self._start,
                             shape=(self.shape[0], self._row_bytes))

    def rows(self, ids: Sequence[int]) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        if self._npy is not None:
            return np.array(self._npy[ids], dtype=np.float16)
        raw = np.array(self._mm[ids], copy=True)
        if self.dtype == "F16":
            return raw.view(np.float16).reshape(len(ids), self.shape[1]).copy()
        if self.dtype == "BF16":
            u16 = raw.view(np.uint16).astype(np.uint32) << 16
            return u16.view(np.float32).reshape(len(ids), self.shape[1]).astype(np.float16)
        if self.dtype == "F32":
            return raw.view(np.float32).reshape(len(ids), self.shape[1]).astype(np.float16)
        raise RuntimeError(f"unsupported embedding dtype {self.dtype}")


# ---------------------------------------------------------------------------
# prompt / tokenizer
# ---------------------------------------------------------------------------

def load_chat_template(model_dir: str) -> str:
    p = Path(model_dir)
    for name in ("chat_template.json", "tokenizer_config.json"):
        f = p / name
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        t = d.get("chat_template")
        if isinstance(t, str):
            return t
        if isinstance(t, list) and t:
            return t[0].get("template") if isinstance(t[0], dict) else str(t[0])
    raise RuntimeError("no chat template in model dir")


def make_jinja_env() -> jinja2.Environment:
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals.update({
        "raise_exception": lambda msg: (_ for _ in ()).throw(RuntimeError(msg)),
        "strftime_now": lambda fmt: "",
    })
    return env


def build_messages(agent: str, instruction: str, previous_actions: str = "") -> List[dict]:
    if agent.startswith("ui_venus"):
        tmpl = UI_VENUS_WEB_PROMPT if agent.endswith("web") else UI_VENUS_MOBILE_PROMPT
        text = tmpl.format(user_task=instruction, previous_actions=previous_actions)
        return [{"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": "data:image;base64,"}},
        ]}]
    if agent == "gui_owl":
        instr = GUI_OWL_INSTRUCTION_PROMPT.format(
            instruction=instruction, previous_actions=previous_actions or "None")
        return [
            {"role": "system", "content": [{"text": GUI_OWL_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"text": instr}, {"image": "file://screenshot.png"}]},
        ]
    raise ValueError(f"unknown agent {agent}")


# ---------------------------------------------------------------------------
# Qwen3-VL host-side math
# ---------------------------------------------------------------------------

def patchify_image(img: Image.Image, grid: Tuple[int, int, int], patch: int = 16,
                   temporal: int = 2, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                   merge: int = 2) -> np.ndarray:
    t, gh, gw = grid
    H, W = gh * patch, gw * patch
    img = img.convert("RGB").resize((W, H), Image.Resampling.BICUBIC)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    x = x.transpose(2, 0, 1)
    x = np.repeat(x[None], temporal, axis=0)
    C = x.shape[1]
    if gh % merge or gw % merge:
        raise ValueError(f"grid {(gh, gw)} not divisible by merge {merge}")
    # Same layout as Qwen2VLImageProcessor: time patches, then 2x2 merged
    # blocks, then channel, temporal, patch rows/cols.
    x = x.reshape(temporal, C, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.transpose(2, 5, 3, 6, 1, 0, 4, 7)
    return np.ascontiguousarray(x.reshape(t * gh * gw, -1), dtype=np.float16)


def rope_cos_sin(position_ids: np.ndarray, head_dim: int, theta: float,
                 mrope_section: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """position_ids [3, n] -> cos/sin [n, head_dim] (interleaved mRoPE, HF layout)."""
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    freqs = position_ids[:, :, None].astype(np.float64) * inv_freq[None, None, :]
    ft = freqs[0].copy()
    half = head_dim // 2
    for dim in (1, 2):
        length = mrope_section[dim] * 3
        idx = np.arange(dim, length, 3)
        idx = idx[idx < half]
        ft[:, idx] = freqs[dim][:, idx]
    emb = np.concatenate([ft, ft], axis=-1)
    return np.cos(emb), np.sin(emb)


def prompt_positions(ids: np.ndarray, image_token_id: int, grid: Tuple[int, int, int],
                     merge: int) -> Tuple[np.ndarray, int]:
    """Qwen3-VL get_rope_index for one image / one sequence. Returns [3,n], rope_delta."""
    t, gh, gw = grid
    n_img = t * gh * gw // (merge * merge)
    ed = int(np.where(ids == image_token_id)[0][0])
    n = len(ids)
    pos = np.zeros((3, n), dtype=np.int64)
    pos[:, :ed] = np.arange(ed)
    llm_gh, llm_gw = gh // merge, gw // merge
    h_idx = np.repeat(np.arange(llm_gh), llm_gw)
    w_idx = np.tile(np.arange(llm_gw), llm_gh)
    pos[0, ed:ed + n_img] = ed
    pos[1, ed:ed + n_img] = ed + h_idx
    pos[2, ed:ed + n_img] = ed + w_idx
    start = ed + max(llm_gh, llm_gw)
    after = n - (ed + n_img)
    if after > 0:
        pos[:, ed + n_img:] = start + np.arange(after)
    max_pos = int(pos[:, -1].max()) if n else 0
    return pos, max_pos + 1 - n


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------

class VlmRuntime:
    def __init__(self, model_dir: str, onnx_dir: str, backend: str = "cpu", threads: int = 4,
                 grid: Tuple[int, int, int] = (1, 28, 44), seq: int = 1024, ctx: int = 1024,
                 low_memory: bool = True, ep_options: Optional[Dict[str, str]] = None,
                 graph_opt: str = "all", mem_arena: bool = True):
        self.model_dir = model_dir
        self.onnx_dir = onnx_dir
        self.backend = backend
        self.threads = threads
        self.grid = grid
        self.seq = seq
        self.ctx = ctx
        self.low_memory = low_memory
        self.ep_options = ep_options or {}
        self.graph_opt = graph_opt
        self.mem_arena = mem_arena
        self.cfg = json.loads((Path(model_dir) / "config.json").read_text())
        self.text = self.cfg["text_config"]
        self.vision = self.cfg["vision_config"]
        self.image_token_id = int(self.cfg["image_token_id"])
        self.vision_start_id = int(self.cfg.get("vision_start_token_id", 151652))
        self.vision_end_id = int(self.cfg.get("vision_end_token_id", 151653))
        self.merge = int(self.vision.get("spatial_merge_size", 2))
        self.patch = int(self.vision.get("patch_size", 16))
        self.temporal = int(self.vision.get("temporal_patch_size", 2))
        self.hidden = int(self.text["hidden_size"])
        self.head_dim = int(self.text["head_dim"])
        self.n_layers = int(self.text["num_hidden_layers"])
        self.kv_heads = int(self.text["num_key_value_heads"])
        self.theta = float(self.text.get("rope_theta", 5000000.0))
        rs = self.text.get("rope_scaling") or {}
        self.mrope_section = list(rs.get("mrope_section", [24, 20, 20]))
        gc_cfg = Path(model_dir) / "generation_config.json"
        self.eos_ids = set()
        if gc_cfg.exists():
            gcj = json.loads(gc_cfg.read_text())
            e = gcj.get("eos_token_id", [])
            self.eos_ids = set(e if isinstance(e, list) else [e])
        if not self.eos_ids:
            self.eos_ids = {151645, 151643}
        tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        # tokenizers 1.0 splits the loading config and the runnable tokenizer:
        # from_file() returns a builder that must be compiled before encode/decode.
        if not hasattr(tok, "encode"):
            tok = tok.compile()
        self.tokenizer = tok
        self.template = make_jinja_env().from_string(load_chat_template(model_dir))
        self.embedder = EmbeddingReader(model_dir)
        self._image_token_count = self.grid[0] * self.grid[1] * self.grid[2] // (self.merge ** 2)

    # -- session helpers -------------------------------------------------
    def _path(self, prefix: str) -> str:
        hs = sorted(f for f in os.listdir(self.onnx_dir) if f.startswith(prefix) and f.endswith(".onnx"))
        if not hs:
            raise RuntimeError(f"no {prefix}*.onnx in {self.onnx_dir}")
        return os.path.join(self.onnx_dir, hs[0])

    def _session(self, prefix: str):
        return make_session(self._path(prefix), self.backend, self.threads,
                            ep_options=self.ep_options, graph_opt=self.graph_opt,
                            mem_arena=self.mem_arena)

    def _free(self, *objs):
        for o in objs:
            del o
        gc.collect()

    # -- prompt ----------------------------------------------------------
    def render(self, messages: List[dict]) -> str:
        return self.template.render(messages=messages, add_generation_prompt=True, tools=None)

    def build_inputs(self, image: Image.Image, messages: List[dict]):
        text = self.render(messages)
        ids = list(self.tokenizer.encode(text, add_special_tokens=False).ids)
        occ = [i for i, t in enumerate(ids) if t == self.image_token_id]
        if len(occ) != 1:
            raise RuntimeError(f"expected 1 image token, got {len(occ)}")
        ed = occ[0]
        ids[ed:ed + 1] = [self.image_token_id] * self._image_token_count
        ids = np.asarray(ids, dtype=np.int64)
        n = len(ids)
        if n > self.seq:
            raise RuntimeError(f"prompt ({n} tokens) exceeds static seq {self.seq}")
        pos, delta = prompt_positions(ids, self.image_token_id, self.grid, self.merge)
        cos, sin = rope_cos_sin(pos, self.head_dim, self.theta, self.mrope_section)
        return ids, ed, n, cos, sin, delta

    def causal_mask(self, S: int) -> np.ndarray:
        m = np.zeros((1, 1, S, S), dtype=np.float16)
        m[0, 0][np.triu_indices(S, 1)] = -1e4
        return m

    # -- one request -----------------------------------------------------
    def generate(self, image_path: str, messages: List[dict], max_new_tokens: int = 32,
                 temperature: float = 0.0, seed: int = 0) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        image = Image.open(image_path)
        if image.mode != "RGB":
            image = image.convert("RGB")
        ids, ed, n, cos, sin, delta = self.build_inputs(image, messages)
        S = self.seq
        E = self.hidden
        timings["prepare"] = time.perf_counter() - t0

        # 1) vision
        t = time.perf_counter()
        px = patchify_image(image, self.grid, self.patch, self.temporal)
        vis = self._session("vision")
        vout = vis.run(None, {"pixel_values": px})
        onames = [o.name for o in vis.get_outputs()]
        vmap = dict(zip(onames, vout))
        if self.low_memory:
            self._free(vis)
        image_embeds = vmap["image_embeds"].reshape(self._image_token_count, E).astype(np.float16)
        ds_names = sorted([k for k in vmap if k.startswith("deepstack_")])
        deepstacks = [vmap[k].reshape(self._image_token_count, E).astype(np.float16) for k in ds_names]
        timings["vision"] = time.perf_counter() - t

        # 2) embeddings / prefill inputs
        t = time.perf_counter()
        emb = self.embedder.rows(ids)
        emb[ed:ed + self._image_token_count] = image_embeds
        inputs = np.zeros((1, S, E), dtype=np.float16)
        inputs[0, :n] = emb
        cosp = np.zeros((1, S, self.head_dim), dtype=np.float16)
        sinp = np.zeros((1, S, self.head_dim), dtype=np.float16)
        cosp[0, :n] = cos.astype(np.float16)
        sinp[0, :n] = sin.astype(np.float16)
        ds_inputs = []
        for k in range(3):
            arr = np.zeros((1, S, E), dtype=np.float16)
            if k < len(deepstacks):
                arr[0, ed:ed + self._image_token_count] = deepstacks[k]
            ds_inputs.append(arr)
        mask = self.causal_mask(S)
        timings["embed"] = time.perf_counter() - t

        # 3) prefill
        t = time.perf_counter()
        pre = self._session("llm_prefill")
        pre_in = {i.name for i in pre.get_inputs()}
        feeds = {"inputs_embeds": inputs, "cos": cosp, "sin": sinp, "attn_mask": mask}
        for k in range(3):
            feeds[f"deepstack_{k}"] = ds_inputs[k]
        feeds = {k: v for k, v in feeds.items() if k in pre_in}
        pout = pre.run(None, feeds)
        ponames = [o.name for o in pre.get_outputs()]
        pmap = dict(zip(ponames, pout))
        hidden = pmap["hidden"]
        if self.low_memory:
            self._free(pre)
        timings["prefill"] = time.perf_counter() - t

        # 4) first token
        t = time.perf_counter()
        lm = self._session("lm_head")
        last = hidden[0, n - 1].astype(np.float16)[None, None, :]
        logits = lm.run(None, {"hidden": last})[0][0, 0].astype(np.float32)
        if temperature <= 0:
            tok = int(np.argmax(logits))
        else:
            p = np.exp((logits - logits.max()) / temperature)
            p /= p.sum()
            tok = int(rng.choice(len(p), p=p))
        timings["first_token"] = time.perf_counter() - t

        # 5) KV cache for decode (fixed ctx size)
        cache = {}
        for i in range(self.n_layers):
            cache[f"k{i}"] = pmap[f"present_k_{i}"]
            cache[f"v{i}"] = pmap[f"present_v_{i}"]
        C = self.ctx
        if C < n:
            raise RuntimeError(f"ctx {C} < prompt length {n}")
        if C != S:
            for i in range(self.n_layers):
                ark = np.zeros((1, self.kv_heads, C, self.head_dim), dtype=np.float16)
                arv = np.zeros((1, self.kv_heads, C, self.head_dim), dtype=np.float16)
                ark[:, :, :S] = cache[f"k{i}"]
                arv[:, :, :S] = cache[f"v{i}"]
                cache[f"k{i}"], cache[f"v{i}"] = ark, arv
        max_pos = n - 1 + delta  # last prompt position = max_pos; next token is max_pos+1

        gen: List[int] = []
        decode_s = time.perf_counter()
        dec = None
        if tok not in self.eos_ids and max_new_tokens > 1:
            dec = self._session("llm_decode")
        while True:
            gen.append(tok)
            if tok in self.eos_ids or len(gen) >= max_new_tokens:
                break
            if n + len(gen) - 1 >= C:
                break
            cache_pos = n + len(gen) - 1  # slot for gen[-1]
            tok_pos = max_pos + 1 + (len(gen) - 1)
            pos3 = np.full((3, 1), tok_pos, dtype=np.int64)
            c1, s1 = rope_cos_sin(pos3, self.head_dim, self.theta, self.mrope_section)
            c1 = c1.astype(np.float16)[None]
            s1 = s1.astype(np.float16)[None]
            m = np.full((1, 1, 1, C + 1), -1e4, dtype=np.float16)
            m[..., :cache_pos] = 0
            m[..., C] = 0
            e = self.embedder.rows([tok])[None]
            pk = np.stack([cache[f"k{i}"] for i in range(self.n_layers)], axis=0)
            pv = np.stack([cache[f"v{i}"] for i in range(self.n_layers)], axis=0)
            dout = dec.run(None, {
                "inputs_embeds": e, "cos": c1, "sin": s1, "attn_mask": m,
                "past_k": pk, "past_v": pv,
                "cache_pos": np.array([cache_pos], dtype=np.int64),
            })
            dmap = dict(zip([o.name for o in dec.get_outputs()], dout))
            h1 = dmap["hidden"]
            logits = lm.run(None, {"hidden": h1})[0][0, 0].astype(np.float32)
            if temperature <= 0:
                tok = int(np.argmax(logits))
            else:
                p = np.exp((logits - logits.max()) / temperature)
                p /= p.sum()
                tok = int(rng.choice(len(p), p=p))
            for i in range(self.n_layers):
                cache[f"k{i}"] = dmap[f"present_k_{i}"]
                cache[f"v{i}"] = dmap[f"present_v_{i}"]
        timings["decode"] = time.perf_counter() - decode_s
        timings["decode_tokens"] = len(gen) - 1
        if dec is not None and self.low_memory:
            self._free(dec)
        if self.low_memory:
            self._free(lm)
        text = self.tokenizer.decode(gen, skip_special_tokens=True)
        return {"text": text, "tokens": gen, "timings": timings, "prompt_tokens": n,
                "image_tokens": self._image_token_count, "rope_delta": int(delta),
                "top1_logit": float(logits.max()) if len(logits) else None}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse

    p = argparse.ArgumentParser(description="Run UI-Venus / GUI-Owl ONNX graphs")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--onnx-dir", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--instruction", default="Open the Settings app.")
    p.add_argument("--previous-actions", default="")
    p.add_argument("--agent", default="ui_venus_web",
                   choices=["ui_venus_web", "ui_venus_mobile", "gui_owl"])
    p.add_argument("--backend", default="cpu", choices=["cpu", "ep"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--grid", default="1,28,44")
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--low-memory", action="store_true")
    p.add_argument("--graph-opt", default="all",
                   choices=["all", "extended", "basic", "disable"],
                   help="ORT graph optimization level (CPU fp16 prefill needs 'disable' to fit in RAM)")
    p.add_argument("--no-mem-arena", action="store_true")
    p.add_argument("--json-out", default=None)
    a = p.parse_args()

    grid = tuple(int(x) for x in a.grid.split(","))
    rt = VlmRuntime(a.model_dir, a.onnx_dir, a.backend, a.threads, grid, a.seq, a.ctx,
                    low_memory=a.low_memory, graph_opt=a.graph_opt,
                    mem_arena=not a.no_mem_arena)
    msgs = build_messages(a.agent, a.instruction, a.previous_actions)
    out = rt.generate(a.image, msgs, max_new_tokens=a.max_new_tokens, temperature=a.temperature)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
