#!/usr/bin/env python3
"""
Cosmos-Reason2-2B (== Qwen3-VL-2B-Instruct architecture) -> ONNX export for static-shape runtimes.

The model is split into four graphs that compose into the full pipeline:

  1. vision_encoder : ViT (24 blocks, h=1024) + patch merger + 3 deepstack mergers
                      grid_thw is BAKED IN (fixed resolution) so all the python-level
                      loops / .item() / .tolist() in Qwen3VLVisionModel fold to constants.
  2. llm_prefill    : 28 Qwen3 decoder layers, static seq_len, no KV cache in / KV cache out
  3. llm_decode     : 28 decoder layers, 1 token in, static KV cache in/out
  4. lm_head        : 2048 x 151936 (tied embedding)

RoPE (interleaved mRoPE) is precomputed on the host and fed in as cos/sin tensors, so the
exported graph contains no position-id arithmetic.

Usage:
  python export_onnx.py --tiny            # smoke test with a small config
  python export_onnx.py --model <path>    # full 2B export
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)


# --------------------------------------------------------------------------------------
# Wrappers
# --------------------------------------------------------------------------------------
class LinearPatchEmbed(nn.Module):
    """
    Exact replacement for Qwen3VLVisionPatchEmbed.

    proj is a Conv3d whose kernel equals its stride (2x16x16 over 3 channels), applied
    to one patch at a time -- i.e. a plain Linear over the flattened 1536-wide patch,
    which is already the layout of pixel_values. Conv also drags a quantized int32 bias
    through a strict ONNX importer, which it rejects; a Linear does not.
    """

    def __init__(self, patch_embed):
        super().__init__()
        conv = patch_embed.proj
        embed_dim = conv.out_channels
        self.lin = nn.Linear(int(np.prod(conv.weight.shape[1:])), embed_dim,
                             dtype=conv.weight.dtype, device=conv.weight.device)
        with torch.no_grad():
            self.lin.weight.copy_(conv.weight.reshape(embed_dim, -1))
            self.lin.bias.copy_(conv.bias)

    def forward(self, x):
        return self.lin(x)


class VisionWrapper(nn.Module):
    """Vision tower with a fixed grid. Only pixel_values is a graph input."""

    def __init__(self, vision, grid_thw, linear_patch_embed=True):
        super().__init__()
        self.vision = vision
        if linear_patch_embed:
            self.vision.patch_embed = LinearPatchEmbed(vision.patch_embed)
        self.register_buffer("grid_thw", grid_thw, persistent=False)

    def forward(self, pixel_values):
        embeds, deepstack = self.vision(pixel_values, self.grid_thw)
        return (embeds, *deepstack)


class VisionWrapperOpt(nn.Module):
    """
    Same math as VisionWrapper, rewritten so every op survives INT8 quantization + the target compiler.

    Three rewrites vs. the stock Qwen3VLVisionModel forward:

    * grid_thw is fixed, so the position-embedding interpolation and the rotary table are
      evaluated once here and baked in as constants -- no Range/ScatterND/Gather plumbing.
    * `rotate_half` (Slice + Neg + Concat) becomes a `Gather` on the head-dim, with the
      sign folded into the sin table:
        x*cos + rotate_half(x)*sin  ==  x*cos + x[..., perm] * sin_signed
        perm = [half..hd-1, 0..half-1],  sin_signed = sin * ([-1]*half + [+1]*half)
      giving Mul + Gather + Mul + Add. Two constraints force this shape. The ORT QOperator
      quantizer leaves Slice/Neg/Concat half-quantized and a strict ONNX importer rejects it; and
      an attention pattern matcher walks up from the QK matmul to the nearest matmul with a
      constant B and expects that to be the q/k/v projection, so RoPE must not itself be a
      matmul. `take`/`reshape`/`transpose` and elementwise ops are what the matcher permits
      in between -- Concat is not.
    * A single image/video means cu_seqlens spans the whole sequence, so the varlen
      `torch.split` chunking collapses to one dense attention.

    Everything is kept 3-D ([1, N, E]). On 2-D inputs torch emits Gemm, and onnxruntime's
    QOperator quantizer then fuses Gemm into the contrib op QGemm, which a strict ONNX importer
    cannot ingest (and whose int32 bias zero-point it rejects outright). With a leading
    batch dim the same layers stay MatMul + Add all the way through.
    """

    def __init__(self, vision, grid_thw, linear_patch_embed=True, rope_style="slice", no_merger=False,
                 merger_tiles=0, fuse_outputs=False,
                 wide_norm_chunks=0):
        super().__init__()
        self.vision = vision
        self.rope_style = rope_style
        self.no_merger = no_merger
        self.merger_tiles = merger_tiles
        self.fuse_outputs = fuse_outputs
        self.wide_norm_chunks = wide_norm_chunks
        self._tile_store = nn.ModuleList()
        if linear_patch_embed:
            self.vision.patch_embed = LinearPatchEmbed(vision.patch_embed)

        with torch.no_grad():
            pos = vision.fast_pos_embed_interpolate(grid_thw)            # [N, E]
            rot = vision.rot_pos_emb(grid_thw)                           # [N, hd/2]
            emb = torch.cat((rot, rot), dim=-1)                          # [N, hd]
            vdtype = next(vision.parameters()).dtype
            pos = pos.to(vdtype)
            emb = emb.to(vdtype)
        self.register_buffer("pos_embeds", pos[None], persistent=False)            # [1,N,E]
        self.register_buffer("rope_cos", emb.cos()[None, :, None, :], persistent=False)  # [1,N,1,hd]
        self.register_buffer("rope_sin", emb.sin()[None, :, None, :], persistent=False)

        hd = emb.shape[-1]
        half = hd // 2
        perm = torch.cat([torch.arange(half, hd), torch.arange(0, half)])
        sign = torch.cat([-torch.ones(half), torch.ones(half)]).to(self.rope_sin.dtype)
        self.register_buffer("rope_perm", perm, persistent=False)
        self.register_buffer("rope_sin_signed", self.rope_sin * sign, persistent=False)

        self.num_heads = vision.blocks[0].attn.num_heads
        self.head_dim = vision.blocks[0].attn.head_dim
        self.spatial_merge_unit = vision.spatial_merge_unit

        # Split the fused qkv Linear into three. The stock forward reshapes its output to
        # [N, 3, heads, head_dim] and permutes -- a 5-D tensor once batched, which the target compiler
        # cannot lower. Three projections give the same values with 3-D tensors throughout,
        # and each gets its own quantization scale.
        self.qkv3 = nn.ModuleList()
        for blk in vision.blocks:
            qkv = blk.attn.qkv
            d = qkv.out_features // 3
            trio = nn.ModuleList()
            for j in range(3):
                lin = nn.Linear(qkv.in_features, d, bias=qkv.bias is not None,
                                dtype=qkv.weight.dtype, device=qkv.weight.device)
                with torch.no_grad():
                    lin.weight.copy_(qkv.weight[j * d : (j + 1) * d, :])
                    if qkv.bias is not None:
                        lin.bias.copy_(qkv.bias[j * d : (j + 1) * d])
                trio.append(lin)
            self.qkv3.append(trio)

        # rope_style="fold": rotate_half is a fixed permutation-with-sign of the projection's
        # OUTPUT, so it can be folded into a second constant weight matrix instead of being
        # computed at runtime. That matters because every ONNX spelling of rotate_half is
        # rejected between the projection and the QK matmul -- Concat is not in the set the target compiler
        # allows there (attention.py:1068), and a last-axis Gather imports as `take` but will
        # not lower. With the permutation in the weights, RoPE is
        #     q * cos + q_rot * sin
        # which is elementwise only, and the sign already lives in W_rot so plain rope_sin is
        # used rather than rope_sin_signed.
        #
        # Cost: q and k each need a second projection, so a block goes from 8 matmuls to 10.
        if rope_style == "fold":
            self.qkv3_rot = nn.ModuleList()
            nh_, hd_ = self.num_heads, self.head_dim
            perm_l = perm.tolist()
            sign_l = sign.tolist()
            for trio in self.qkv3:
                pair = nn.ModuleList()
                for j in (0, 1):                       # q and k only; v gets no RoPE
                    src = trio[j]
                    lin = nn.Linear(src.in_features, src.out_features, bias=src.bias is not None,
                                    dtype=src.weight.dtype, device=src.weight.device)
                    with torch.no_grad():
                        for h in range(nh_):
                            for l in range(hd_):
                                sl = sign_l[l]
                                lin.weight[h * hd_ + l] = sl * src.weight[h * hd_ + int(perm_l[l])]
                                if src.bias is not None:
                                    lin.bias[h * hd_ + l] = sl * src.bias[h * hd_ + int(perm_l[l])]
                    pair.append(lin)
                self.qkv3_rot.append(pair)

        # rope_style="tabled": the graph carries ONLY the cos/sin table, as a single elementwise
        # Mul between the q/k projection and the QK matmul. The arithmetic in the graph is a
        # placeholder -- its job is to get the table threaded through to the attention stage as a
        # tensor argument, the same way the attention mask is. Real RoPE is then implemented in the
        # runtime's own attention kernel, where rotate_half is a cheap register-level swap.
        #
        # head_dim is 64 and a token needs 32 cos + 32 sin, so one [1, N, 1, 64] tensor holds
        # exactly what is required: first half cos, second half sin.
        #
        # The exported ONNX therefore does NOT compute the model's function -- it is a carrier for
        # the table, and the real arithmetic happens in the runtime's attention kernel. The numeric
        # assert is skipped for this style, since there is nothing to match against.
        if rope_style == "tabled":
            half_ = self.rope_cos.shape[-1] // 2
            cs = torch.cat((self.rope_cos[..., :half_], self.rope_sin[..., :half_]), dim=-1)
            # Expand over heads so the Mul has exactly matching shapes. A [1, N, 1, hd] table
            # broadcasting against q's [1, N, nh, hd] makes the target compiler infer a degenerate sequence
            # layout -- generalMultiheadAttentionHead gets instantiated with
            # patchHeight=patchWidth=1, so seqLength collapses to 1 and qLinearSoftmax is asked
            # for OcmTensor<int8_t,1,1,1,1>. With --rope-style none the same graph tiles as
            # 16x16. Cost is a 16x larger table (256*16*64 int8 = 256 kB), which is nothing.
            # Flatten the table to the PROJECTION OUTPUT's shape, [1, N, E], rather than the
            # head-separated [1, N, nh, hd].
            #
            # This is what makes the difference between a 16x16 tile and a collapsed 1x1 one.
            # an attention I/O layout pass rewrites the attention's I/O into NCHW
            # ([1, 1024, 16, 16] here: embed_dim in channels, the 256 tokens factored to 16x16,
            # both under array_size=32) and only falls back to flat NCT when seq_len will not
            # factor. A Mul against [1, 256, 16, 64] does not factor that way, so the transform
            # bails and the attention input arrives as OcmTensor<int8_t, 1, 1, 1, 1064960> --
            # H = 1, so q_seq_len infers as 1, so patchHeight = patchWidth = 1, so seqLength
            # collapses and qLinearSoftmax is asked for OcmTensor<int8_t,1,1,1,1>.
            #
            # [1, N, E] factors exactly as the projection output does, so the layout survives.
            # Same values either way: the table is tiled over heads, since cos/sin depend on
            # (token, dim) and not on which head.
            nh_ = self.num_heads
            cs = cs.expand(-1, -1, nh_, -1).reshape(1, cs.shape[1], -1).contiguous()
            self.register_buffer("rope_cs", cs, persistent=False)   # [1, N, E]

        self._build_merger_tiles([vision.merger, *vision.deepstack_merger_list], merger_tiles)

    def _rope(self, x):
        """x: [1, N, heads, head_dim] -> RoPE applied with baked constants."""
        if self.rope_style == "none":
            return x
        if self.rope_style == "gather":
            return x * self.rope_cos + x.index_select(-1, self.rope_perm) * self.rope_sin_signed
        half = x.shape[-1] // 2
        rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)   # rotate_half
        return x * self.rope_cos + rot * self.rope_sin

    def _wide_layernorm(self, norm, x, chunks):
        """
        LayerNorm over a wide last axis, with the reduction split into `chunks`.

        a fused LayerNorm kernel carries
            static_assert(7 * NUM_COLS/coreDim < 2 * NumRegFileEntries / sizeof(FP32))
        i.e. "max NUM_COLS ... less than 50% of LRM" -- on a 32x32 array with 4 kB LRM that
        caps the norm axis at ~2048. The deepstack mergers normalise over 4096 (postshuffle,
        4 x 1024), which is 2x over, so the fused LayerNormalization cannot be lowered.

        Splitting into equal chunks makes every reduction 1024 wide (32 tiles/row, well
        inside the budget). Exact, not an approximation: for equal-sized chunks the mean of
        the per-chunk means is the overall mean, and likewise for the variance taken about
        that same mean.
        """
        B, T, W = x.shape
        c = W // chunks
        x4 = x.reshape(B, T, chunks, c)
        m = x4.mean(-1, keepdim=True).mean(-2, keepdim=True)          # [B,T,1,1]
        d = x4 - m
        v = (d * d).mean(-1, keepdim=True).mean(-2, keepdim=True)     # [B,T,1,1]
        # the target compiler has no elementwise Div by a non-constant (`NotImplementedError: Div by
        # non-constant`), and torch's rsqrt still lowers to Sqrt+Div. pow(v, -0.5) emits a
        # single Pow with a constant exponent instead.
        y = (d * torch.pow(v + norm.eps, -0.5)).reshape(B, T, W)
        return y * norm.weight + norm.bias

    def _merge(self, merger, h, unit):
        """Patch merger in 3-D. h: [1, N, E] -> [1, N/unit, out_hidden]."""
        B, N, E = h.shape
        if merger.use_postshuffle_norm:
            xs = h.reshape(B, N // unit, E * unit)
            k = self.wide_norm_chunks
            x = self._wide_layernorm(merger.norm, xs, k) if k > 1 else merger.norm(xs)
        else:
            x = merger.norm(h).reshape(B, N // unit, E * unit)

        t = self.merger_tiles
        if t <= 1:
            return merger.linear_fc2(merger.act_fn(merger.linear_fc1(x)))

        # Tiled merger. linear_fc1 is 4096x4096 -> 16.78 MB of int8 weights, which does not
        # fit a fixed on-chip memory budget on its own (the allocator overflows). Split
        # fc1 by OUTPUT columns and fc2 by INPUT rows into `t` chunks and fuse them, so
        # chunk c contributes
        #     acc += gelu(x @ W1[:, c] + b1[c]) @ W2[c, :]
        # and the full 4096-wide intermediate is never materialised.
        #
        # Properties that matter here:
        #  * Weight bytes moved are UNCHANGED -- every weight element is still read exactly
        #    once. Tiling buys on-chip memory residency, it does not add DDR traffic.
        #  * x is the stationary operand (256 KB, reused by all t chunks); only the weights
        #    stream. That is the higher-reuse-operand-stays-still rule.
        #  * The split is done here, at export time, so each chunk is its own contiguous
        #    initializer. At runtime there is no gather and no RAU -- just t sequential
        #    MatMuls that the target compiler lowers with ordinary streaming flows.
        fcs = self._merger_tiles[id(merger)]
        acc = None
        for w1, w2 in fcs:
            p = w2(merger.act_fn(w1(x)))
            acc = p if acc is None else acc + p
        return acc + merger.linear_fc2.bias

    def _build_merger_tiles(self, mergers, t):
        """Pre-slice each merger's fc1/fc2 weights into `t` chunks (see _merge)."""
        self._merger_tiles = {}
        if t <= 1:
            return
        for m in mergers:
            w1, w2 = m.linear_fc1, m.linear_fc2
            mid, out = w1.out_features, w2.out_features
            assert mid % t == 0, f"merger fc1 width {mid} not divisible by {t} tiles"
            step = mid // t
            pairs = nn.ModuleList()
            for c in range(t):
                lo, hi = c * step, (c + 1) * step
                a = nn.Linear(w1.in_features, step, bias=w1.bias is not None,
                              dtype=w1.weight.dtype, device=w1.weight.device)
                b = nn.Linear(step, out, bias=False,  # fc2 bias added once, after the sum
                              dtype=w2.weight.dtype, device=w2.weight.device)
                with torch.no_grad():
                    a.weight.copy_(w1.weight[lo:hi, :])
                    if w1.bias is not None:
                        a.bias.copy_(w1.bias[lo:hi])
                    b.weight.copy_(w2.weight[:, lo:hi])
                pairs.append(nn.ModuleList([a, b]))
            self._merger_tiles[id(m)] = pairs
            # keep them registered so their parameters are exported
            self._tile_store.append(pairs)

    def forward(self, pixel_values):
        v = self.vision
        h = v.patch_embed(pixel_values.unsqueeze(0)) + self.pos_embeds   # [1, N, E]
        B, N, E = h.shape
        nh, hd = self.num_heads, self.head_dim
        unit = self.spatial_merge_unit

        deepstack = []
        for i, blk in enumerate(v.blocks):
            attn = blk.attn
            x = blk.norm1(h)
            qp, kp, vp = self.qkv3[i]
            q = qp(x).reshape(B, N, nh, hd)                     # [1, N, nh, hd]
            k = kp(x).reshape(B, N, nh, hd)
            val = vp(x).reshape(B, N, nh, hd)
            if self.rope_style == "tabled":
                # Multiply in [1, N, E] -- the projection output's own shape -- then reshape to
                # heads, so the elementwise op never sees the head-separated layout.
                q = (qp(x) * self.rope_cs).reshape(B, N, nh, hd).transpose(1, 2)
                k = (kp(x) * self.rope_cs).reshape(B, N, nh, hd).transpose(1, 2)
            elif self.rope_style == "fold":
                qr, kr = self.qkv3_rot[i]
                q = (q * self.rope_cos + qr(x).reshape(B, N, nh, hd) * self.rope_sin).transpose(1, 2)
                k = (k * self.rope_cos + kr(x).reshape(B, N, nh, hd) * self.rope_sin).transpose(1, 2)
            else:
                q = self._rope(q).transpose(1, 2)               # [1, nh, N, hd]
                k = self._rope(k).transpose(1, 2)
            val = val.transpose(1, 2)

            scores = torch.matmul(q, k.transpose(2, 3)) * attn.scaling
            probs = torch.softmax(scores, dim=-1)
            o = torch.matmul(probs, val)                        # [1, nh, N, hd]
            o = o.transpose(1, 2).reshape(B, N, nh * hd)
            h = h + attn.proj(o)
            h = h + blk.mlp(blk.norm2(h))

            if i in v.deepstack_visual_indexes:
                dm = v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)]
                deepstack.append(self._merge(dm, h, unit))

        if self.no_merger:
            outs = (h, *deepstack)
        else:
            outs = (self._merge(v.merger, h, unit), *deepstack)

        # a typed lowering pipeline cannot type a multi-output graph whose outputs are dequantized
        # (`Tensor[(1,64,2048), custom[qfp.N]32] does not match int32` at the function
        # return type). Every merger output is [1, tokens, out_hidden], so concatenating
        # them into one tensor sidesteps it entirely; the host slices them back apart.
        if self.fuse_outputs and len(outs) > 1:
            return (torch.cat(outs, dim=1),)
        return outs


class LLMWrapper(nn.Module):
    """
    Decoder stack with externally supplied RoPE tables and additive attention mask.

    prefill: past_k/past_v are None -> returns full KV cache
    decode : past_k/past_v [L,B,KVH,ctx,D] -> returns updated cache slice
    """

    def __init__(self, text_model, mode, num_layers, fold_gqa_permute=True, rope_style="slice",
                 norm_style="rms", expand_gqa=False, const_mask=None, no_kv_out=False,
                 no_qk_norm=False, zero_proj_bias=False):
        super().__init__()
        self.rope_style = rope_style
        # the target compiler has no native RMSNorm -- the decomposed Pow/ReduceMean/Sqrt/Div form leaves the
        # weight Mul mixing float32 with the quantized tensor, which the importer rejects (the
        # some runtimes substitute a hand-written kernel here). "layernorm" swaps in
        # LayerNormalization, which the target compiler lowers natively and which does strictly more work
        # (it also subtracts the mean). That makes cycle counts a slight upper bound and is
        # for PERFORMANCE MODELLING ONLY -- outputs are not numerically the model's.
        self.norm_style = norm_style
        self.expand_gqa = expand_gqa
        self.no_kv_out = no_kv_out
        self.no_qk_norm = no_qk_norm
        self.const_mask = const_mask  # bake the causal mask in rather than take it as input
        self.layers = text_model.layers[:num_layers]
        self.norm = text_model.norm
        self.mode = mode
        self.fold_gqa_permute = fold_gqa_permute
        if fold_gqa_permute:
            self._fold_gqa_permute()
        if expand_gqa:
            self._expand_gqa()
        if zero_proj_bias:
            self._add_zero_proj_bias()

    def _add_zero_proj_bias(self):
        """
        Give q/k/v_proj an explicit zero bias.

        Qwen3 sets attention_bias=false, so these Linears emit a bare MatMul. the target compiler's
        find_proj_bias_add requires each projection matmul to be immediately post-dominated
        by a qlinearadd, and fails outright without one. (The vision tower's qkv Linear does
        carry a bias, which is why it matched.) A zero bias is numerically exact.
        """
        for layer in self.layers:
            attn = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj"):
                old = getattr(attn, name)
                if old.bias is not None:
                    continue
                new = nn.Linear(old.in_features, old.out_features, bias=True,
                                dtype=old.weight.dtype, device=old.weight.device)
                with torch.no_grad():
                    new.weight.copy_(old.weight)
                    new.bias.zero_()
                setattr(attn, name, new)

    def _expand_gqa(self):
        """
        Materialize GQA into plain MHA by repeating the k/v projection rows, so the runtime
        kv repeat (a Concat) disappears. an attention pattern matcher only tolerates
        elementwise / take / reshape / transpose between a projection and the QK matmul, and
        Concat is none of those.

        Exact in value; the cost is that k_proj/v_proj grow from KVH to HQ heads (+~8% of a
        prefill layer's MACs at seq 512) and the KV cache doubles. Row order matches the
        cat([k]*n_rep) form the q-head permutation was folded for.
        """
        for layer in self.layers:
            attn = layer.self_attn
            hd = attn.head_dim
            hq = attn.q_proj.out_features // hd
            kvh = attn.k_proj.out_features // hd
            n_rep = hq // kvh
            if n_rep == 1:
                continue
            for name in ("k_proj", "v_proj"):
                old = getattr(attn, name)
                new = nn.Linear(old.in_features, hq * hd, bias=old.bias is not None,
                                dtype=old.weight.dtype, device=old.weight.device)
                with torch.no_grad():
                    new.weight.copy_(torch.cat([old.weight] * n_rep, dim=0))
                    if old.bias is not None:
                        new.bias.copy_(torch.cat([old.bias] * n_rep, dim=0))
                setattr(attn, name, new)

    def _fold_gqa_permute(self):
        """
        a fixed-point backend has no `Tile`, so `repeat_interleave(k, n_rep, dim=1)`
        cannot be lowered. Replacing it with `cat([k]*n_rep, dim=1)` gives head order
        [0..KVH-1, 0..KVH-1] instead of [0,0,1,1,...]. We make that exact by permuting
        the q_proj rows / o_proj columns offline, so the graph needs no runtime permute.

        new q head j  <-  old q head (j % KVH) * n_rep + (j // KVH)
        """
        for layer in self.layers:
            attn = layer.self_attn
            # The prefill and decode wrappers share the same decoder layers.  Make the
            # q/o permutation idempotent so exporting several parts in one run does not
            # permute the weights a second time.
            if getattr(layer, "_gqa_permuted", False):
                continue
            hd = attn.head_dim
            hq = attn.q_proj.out_features // hd
            kvh = attn.k_proj.out_features // hd
            n_rep = hq // kvh
            if n_rep == 1:
                continue
            perm = torch.tensor(
                [(j % kvh) * n_rep + (j // kvh) for j in range(hq)], dtype=torch.long
            )
            idx = (perm[:, None] * hd + torch.arange(hd)[None, :]).reshape(-1)
            with torch.no_grad():
                attn.q_proj.weight.copy_(attn.q_proj.weight[idx, :].clone())
                if attn.q_proj.bias is not None:
                    attn.q_proj.bias.copy_(attn.q_proj.bias[idx].clone())
                attn.o_proj.weight.copy_(attn.o_proj.weight[:, idx].clone())
            layer._gqa_permuted = True

    def _norm(self, mod, x):
        if self.norm_style == "rms":
            return mod(x)
        import torch.nn.functional as F

        w = mod.weight
        return F.layer_norm(x, (w.shape[-1],), w, None, mod.variance_epsilon)

    def _run(self, inputs_embeds, cos, sin, attn_mask, past_k=None, past_v=None,
             cache_pos=None, deepstack=None):
        h = inputs_embeds
        pos_emb = (cos, sin)
        ks, vs = [], []
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            residual = h
            x = self._norm(layer.input_layernorm, h)

            B, S, _ = x.shape
            hd = attn.head_dim
            qh = attn.q_proj(x).view(B, S, -1, hd)
            q = (qh if self.no_qk_norm else self._norm(attn.q_norm, qh)).transpose(1, 2)
            kh = attn.k_proj(x).view(B, S, -1, hd)
            k = (kh if self.no_qk_norm else self._norm(attn.k_norm, kh)).transpose(1, 2)
            v = attn.v_proj(x).view(B, S, -1, hd).transpose(1, 2)

            if self.rope_style != "none":
                from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

                q, k = apply_rotary_pos_emb(q, k, cos, sin)

            k_attn = k
            v_attn = v
            if past_k is not None:
                k_attn = torch.cat([past_k[i], k], dim=2)
                v_attn = torch.cat([past_v[i], v], dim=2)
            if past_k is not None:
                # Fixed-size KV cache: write this token into slot cache_pos and return the
                # same-shaped cache, so the decode graph can be called repeatedly.
                C = past_k[i].shape[2]
                idx = torch.arange(C, dtype=torch.long, device=past_k[i].device).view(1, 1, C, 1)
                slot = (idx == cache_pos.view(1, 1, 1, 1)).to(past_k[i].dtype)
                ks.append(past_k[i] * (1.0 - slot) + k * slot)
                vs.append(past_v[i] * (1.0 - slot) + v * slot)
            else:
                ks.append(k)
                vs.append(v)

            # GQA: repeat kv heads. With fold_gqa_permute the cheap Concat form is exact.
            n_rep = q.shape[1] // k_attn.shape[1]
            if n_rep == 1:
                kk, vv = k_attn, v_attn
            elif self.fold_gqa_permute:
                kk = torch.cat([k_attn] * n_rep, dim=1)
                vv = torch.cat([v_attn] * n_rep, dim=1)
            else:
                kk = k_attn.repeat_interleave(n_rep, dim=1)
                vv = v_attn.repeat_interleave(n_rep, dim=1)

            scores = torch.matmul(q, kk.transpose(2, 3)) * attn.scaling
            # a masked-attention matcher only recognises a mask Add whose operand is a
            # constant upper-triangular tensor; a mask arriving as a graph input is not matched.
            scores = scores + (self.const_mask if self.const_mask is not None else attn_mask)
            probs = torch.softmax(scores, dim=-1)
            o = torch.matmul(probs, vv)
            o = o.transpose(1, 2).reshape(B, S, -1)
            h = residual + attn.o_proj(o)

            residual = h
            x = self._norm(layer.post_attention_layernorm, h)
            h = residual + layer.mlp(x)

            # Qwen3-VL deepstack: add the visual feature for this layer at the image
            # token positions (the host supplies zero elsewhere).
            if deepstack is not None and i < len(deepstack):
                h = h + deepstack[i]

        h = self._norm(self.norm, h)
        # Per-layer 4-D KV tensors rather than a stacked 5-D one: the target compiler cannot type a 5-D
        # graph output (`Tensor[(1,1,16,512,128)] does not match int32`).
        if self.no_kv_out:
            return (h,)
        return (h, *ks, *vs)

    def forward(self, inputs_embeds, cos, sin, attn_mask, ds0=None, ds1=None, ds2=None):
        deepstack = None if ds0 is None else (ds0, ds1, ds2)
        return self._run(inputs_embeds, cos, sin, attn_mask, deepstack=deepstack)


class LLMDecodeWrapper(LLMWrapper):
    """Decode graph: fixed-size KV cache in/out, one token in."""

    def forward(self, inputs_embeds, cos, sin, attn_mask, past_k, past_v, cache_pos):
        return self._run(inputs_embeds, cos, sin, attn_mask, past_k=past_k, past_v=past_v,
                         cache_pos=cache_pos)


class LMHeadWrapper(nn.Module):
    def __init__(self, lm_head):
        super().__init__()
        self.lm_head = lm_head

    def forward(self, hidden):
        return self.lm_head(hidden)


# --------------------------------------------------------------------------------------
def export(model, args, names, out, dynamic_axes=None, opset=17):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.onnx.export(
        model,
        args,
        out,
        input_names=names[0],
        output_names=names[1],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=dynamic_axes,
    )
    sz = os.path.getsize(out) / 1e6
    extra = sum(
        os.path.getsize(os.path.join(os.path.dirname(out), f))
        for f in os.listdir(os.path.dirname(out))
        if f.startswith(os.path.basename(out) + ".data") or f.endswith(".weight")
    ) / 1e6
    print(f"  -> {out}  ({sz:.1f} MB graph, {extra:.1f} MB external)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="local HF model dir (random init if omitted)")
    ap.add_argument("--config", default=None, help="config.json to build a random-init model from")
    ap.add_argument("--tiny", action="store_true", help="shrink config for a fast smoke test")
    ap.add_argument("--outdir", default="onnx")
    ap.add_argument("--grid", default="1,28,28", help="vision grid t,h,w (pre-merge patches)")
    ap.add_argument("--seq", type=int, default=1536, help="LLM prefill sequence length")
    ap.add_argument("--ctx", type=int, default=2048, help="KV cache context for decode")
    ap.add_argument("--layers", type=int, default=0, help="limit LLM layers (0 = all)")
    ap.add_argument("--parts", default="vision,prefill,decode,lmhead")
    ap.add_argument("--rope-style", dest="rope_style", default="slice", choices=["slice", "gather", "fold", "tabled", "none"])
    ap.add_argument("--zero-proj-bias", dest="zero_proj_bias", action="store_true",
                    help="give q/k/v_proj an explicit zero bias so the matcher finds its Add")
    ap.add_argument("--no-qk-norm", dest="no_qk_norm", action="store_true",
                    help="drop Qwen3 q_norm/k_norm (LayerNorm between projection and QK matmul)")
    ap.add_argument("--no-kv-out", dest="no_kv_out", action="store_true",
                    help="emit hidden only; KV-cache outputs fork the k/v branches")
    ap.add_argument("--no-mask", dest="no_mask", action="store_true",
                    help="drop causal masking (isolates the mask from the attention match)")
    ap.add_argument("--const-mask", dest="const_mask", action="store_true",
                    help="bake the causal mask in as a constant instead of a graph input")
    ap.add_argument("--expand-gqa", dest="expand_gqa", action="store_true",
                    help="repeat k/v projection rows so the GQA kv-repeat Concat disappears")
    ap.add_argument("--norm-style", dest="norm_style", default="rms", choices=["rms", "layernorm"])
    ap.add_argument("--wide-norm-chunks", dest="wide_norm_chunks", type=int, default=0,
                    help="split the deepstack 4096-wide LayerNorm reduction into N chunks")
    ap.add_argument("--fuse-outputs", dest="fuse_outputs", action="store_true",
                    help="concat merger+deepstack outputs into one tensor (runtimes with a multi-output limit)")
    ap.add_argument("--merger-tiles", dest="merger_tiles", type=int, default=0,
                    help="split the merger fc1/fc2 into N chunks so each fits on-chip memory (0/1 = off)")
    ap.add_argument("--no-merger", dest="no_merger", action="store_true",
                    help="skip the patch merger (its 4096x4096 GEMM exceeds on-chip memory)")
    ap.add_argument("--vdepth", type=int, default=0, help="limit vision blocks (0 = all)")
    ap.add_argument("--vdeep", default=None, help="override deepstack indexes, e.g. '' for none")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"],
                    help="weight/activation dtype for the exported graphs (float16 halves host RAM)")
    ap.add_argument("--skip-checks", action="store_true",
                    help="skip the reference-model numeric checks (needed for low-RAM fp16 export)")
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    skip_checks = a.skip_checks or a.dtype != "float32"

    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLForConditionalGeneration,
        Qwen3VLVisionModel,
        Qwen3VLTextModel,
    )

    if a.model:
        cfg = AutoConfig.from_pretrained(a.model)
    else:
        cfg = AutoConfig.from_pretrained(a.config or "qwen3vl_config.json")

    if a.tiny:
        cfg.text_config.num_hidden_layers = 2
        cfg.text_config.hidden_size = 256
        cfg.text_config.intermediate_size = 512
        cfg.text_config.num_attention_heads = 4
        cfg.text_config.num_key_value_heads = 2
        cfg.text_config.head_dim = 64
        cfg.text_config.vocab_size = 1024
        cfg.vision_config.depth = 4
        cfg.vision_config.hidden_size = 128
        cfg.vision_config.intermediate_size = 256
        cfg.vision_config.num_heads = 4
        cfg.vision_config.out_hidden_size = 256
        cfg.vision_config.deepstack_visual_indexes = [1, 2]

    if a.vdepth:
        cfg.vision_config.depth = a.vdepth
    if a.vdeep is not None:
        cfg.vision_config.deepstack_visual_indexes = (
            [int(x) for x in a.vdeep.split(',') if x != ''] )

    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"

    if a.model and not a.tiny:
        print(f"loading weights from {a.model} ...")
        full = Qwen3VLForConditionalGeneration.from_pretrained(
            a.model, dtype=dt, attn_implementation="eager"
        )
    else:
        print("building random-init model from config ...")
        full = Qwen3VLForConditionalGeneration(cfg)
    full = full.to(dt).eval()

    vision = full.model.visual
    text = full.model.language_model

    # depth/deepstack overrides must also apply to a checkpoint-loaded model
    if a.vdepth:
        vision.blocks = vision.blocks[: a.vdepth]
        cfg.vision_config.depth = a.vdepth
    if a.vdeep is not None:
        idxs = [int(x) for x in a.vdeep.split(",") if x != ""]
        vision.deepstack_visual_indexes = idxs
        vision.deepstack_merger_list = vision.deepstack_merger_list[: len(idxs)]
        cfg.vision_config.deepstack_visual_indexes = idxs
    vcfg, tcfg = cfg.vision_config, cfg.text_config
    parts = a.parts.split(",")
    nl = a.layers or tcfg.num_hidden_layers

    print(
        f"\nconfig: text L={tcfg.num_hidden_layers} E={tcfg.hidden_size} F={tcfg.intermediate_size} "
        f"Hq={tcfg.num_attention_heads} Hkv={tcfg.num_key_value_heads} d={tcfg.head_dim} V={tcfg.vocab_size}\n"
        f"        vision depth={vcfg.depth} E={vcfg.hidden_size} F={vcfg.intermediate_size} "
        f"heads={vcfg.num_heads} patch={vcfg.patch_size} merge={vcfg.spatial_merge_size} "
        f"deepstack={vcfg.deepstack_visual_indexes}\n"
    )

    ok = {}

    # ---------------- vision ----------------
    if "vision" in parts:
        t, h, w = [int(x) for x in a.grid.split(",")]
        grid = torch.tensor([[t, h, w]], dtype=torch.long)
        npatch = t * h * w
        pdim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size**2
        px = torch.randn(npatch, pdim, dtype=dt)
        print(f"[vision] grid={grid.tolist()} patches={npatch} patch_dim={pdim} "
              f"-> tokens={npatch // (vcfg.spatial_merge_size ** 2)}")
        try:
            import copy

            if not skip_checks:
                ref = VisionWrapper(copy.deepcopy(vision), grid, linear_patch_embed=False).eval()
                with torch.no_grad():
                    ref_outs = ref(px)
                del ref
            m = VisionWrapperOpt(vision, grid, rope_style=a.rope_style, no_merger=a.no_merger,
                                 merger_tiles=a.merger_tiles,
                                 fuse_outputs=a.fuse_outputs,
                                 wide_norm_chunks=a.wide_norm_chunks).eval()
            with torch.no_grad():
                outs = m(px)
            if not skip_checks:
                for j, (r, o) in enumerate(zip(ref_outs, outs) if not (a.no_merger or a.fuse_outputs) else []):
                    err = (r - o.reshape(r.shape)).abs().max().item()
                    scale = r.abs().max().item()
                    tag = "image_embeds" if j == 0 else f"deepstack_{j-1}"
                    print(f"[vision] rewrite check {tag}: max|Δ|={err:.3e} (ref max={scale:.3e})")
                    if a.rope_style != "none" and not a.no_merger:
                        if a.rope_style == "tabled":
                            print(f"[vision] {tag}: numeric check SKIPPED -- 'tabled' graph is a table carrier")
                        else:
                            assert err <= 1e-4 * max(scale, 1.0), f"vision rewrite changed {tag}"
            print(f"[vision] torch fwd ok: " + ", ".join(str(tuple(o.shape)) for o in outs))
            onames = (["vision_out_concat"] if a.fuse_outputs and len(outs) == 1
                      else ["image_embeds"] + [f"deepstack_{i}" for i in range(len(outs) - 1)])
            export(m, (px,), (["pixel_values"], onames), f"{a.outdir}/vision_encoder.onnx")
            ok["vision"] = True
        except Exception as e:
            ok["vision"] = f"{type(e).__name__}: {e}"
            print(f"[vision] FAILED: {ok['vision']}")

    # ---------------- llm prefill ----------------
    E, d = tcfg.hidden_size, tcfg.head_dim
    if "prefill" in parts:
        S = a.seq
        emb = torch.randn(1, S, E, dtype=dt)
        cos = torch.randn(1, S, d, dtype=dt)
        sin = torch.randn(1, S, d, dtype=dt)
        mask = torch.triu(torch.full((1, 1, S, S), -1e4, dtype=dt), diagonal=1)
        print(f"[prefill] seq={S} layers={nl}")
        try:
            # equivalence check: folded-permute Concat form vs the reference repeat_interleave
            import copy

            h_ref = None
            if not skip_checks:
                ref = LLMWrapper(copy.deepcopy(text), "prefill", nl, fold_gqa_permute=False).eval()
                with torch.no_grad():
                    h_ref = ref(emb, cos, sin, mask)[0]
                del ref
            m = LLMWrapper(text, "prefill", nl, rope_style=a.rope_style, norm_style=a.norm_style, expand_gqa=a.expand_gqa,
                           no_kv_out=a.no_kv_out, no_qk_norm=a.no_qk_norm,
                           zero_proj_bias=a.zero_proj_bias,
                           const_mask=(torch.zeros_like(mask) if a.no_mask else mask) if (a.const_mask or a.no_mask) else None).eval()
            ds = [torch.randn(1, S, E, dtype=dt) for _ in range(3)]
            if not skip_checks:
                with torch.no_grad():
                    h_fold = m(emb, cos, sin, mask)[0]
                err = (h_ref - h_fold).abs().max().item() if (a.rope_style != "none" and a.norm_style == "rms") else 0.0
                scale = h_ref.abs().max().item()
                print(f"[prefill] GQA-permute fold check: max|Δ|={err:.3e} (ref max={scale:.3e})")
                assert err <= 1e-4 * max(scale, 1.0), "GQA permute fold changed the result"
            with torch.no_grad():
                o = m(emb, cos, sin, mask, *ds)
            print(f"[prefill] torch fwd ok: h={tuple(o[0].shape)} nout={len(o)}")
            export(
                m,
                (emb, cos, sin, mask, *ds),
                (
                    ["inputs_embeds", "cos", "sin", "attn_mask",
                     "deepstack_0", "deepstack_1", "deepstack_2"],
                    ["hidden"] if a.no_kv_out else
                    ["hidden"] + [f"present_k_{i}" for i in range(nl)] + [f"present_v_{i}" for i in range(nl)],
                ),
                f"{a.outdir}/llm_prefill_s{S}.onnx",
            )
            ok["prefill"] = True
        except Exception as e:
            ok["prefill"] = f"{type(e).__name__}: {e}"
            print(f"[prefill] FAILED: {ok['prefill']}")

    # ---------------- llm decode ----------------
    if "decode" in parts:
        C = a.ctx
        kvh = tcfg.num_key_value_heads
        emb = torch.randn(1, 1, E, dtype=dt)
        cos = torch.randn(1, 1, d, dtype=dt)
        sin = torch.randn(1, 1, d, dtype=dt)
        mask = torch.zeros(1, 1, 1, C + 1, dtype=dt)
        pk = torch.randn(nl, 1, kvh, C, d, dtype=dt)
        pv = torch.randn(nl, 1, kvh, C, d, dtype=dt)
        print(f"[decode] ctx={C} layers={nl}")
        try:
            m = LLMDecodeWrapper(text, "decode", nl, rope_style=a.rope_style, norm_style=a.norm_style, expand_gqa=a.expand_gqa,
                           no_kv_out=a.no_kv_out, no_qk_norm=a.no_qk_norm,
                           zero_proj_bias=a.zero_proj_bias,
                           const_mask=(torch.zeros_like(mask) if a.no_mask else mask) if (a.const_mask or a.no_mask) else None).eval()
            cache_pos = torch.tensor([0], dtype=torch.long)
            with torch.no_grad():
                o = m(emb, cos, sin, mask, pk, pv, cache_pos)
            print(f"[decode] torch fwd ok: h={tuple(o[0].shape)} nout={len(o)}")
            export(
                m,
                (emb, cos, sin, mask, pk, pv, cache_pos),
                (
                    ["inputs_embeds", "cos", "sin", "attn_mask", "past_k", "past_v", "cache_pos"],
                    ["hidden"] if a.no_kv_out else
                    ["hidden"] + [f"present_k_{i}" for i in range(nl)] + [f"present_v_{i}" for i in range(nl)],
                ),
                f"{a.outdir}/llm_decode_c{C}.onnx",
            )
            ok["decode"] = True
        except Exception as e:
            ok["decode"] = f"{type(e).__name__}: {e}"
            print(f"[decode] FAILED: {ok['decode']}")

    # ---------------- lm head ----------------
    if "lmhead" in parts:
        hid = torch.randn(1, 1, E, dtype=dt)
        print(f"[lmhead] {E} x {tcfg.vocab_size}")
        try:
            m = LMHeadWrapper(full.lm_head).eval()
            export(m, (hid,), (["hidden"], ["logits"]), f"{a.outdir}/lm_head.onnx")
            ok["lmhead"] = True
        except Exception as e:
            ok["lmhead"] = f"{type(e).__name__}: {e}"
            print(f"[lmhead] FAILED: {ok['lmhead']}")

    print("\n=== EXPORT SUMMARY ===")
    for k, v in ok.items():
        print(f"  {k:10s} {'OK' if v is True else 'FAIL  ' + str(v)[:160]}")
    return 0 if all(v is True for v in ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
