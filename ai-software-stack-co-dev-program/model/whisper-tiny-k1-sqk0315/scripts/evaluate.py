#!/usr/bin/env python3
"""Evaluate CPU / EP / EP+Erf-filter against reference transcripts on K1."""
from __future__ import annotations
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_whisper import WhisperSessions, run_file  # noqa: E402

def edit_distance(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def cer(ref, hyp):
    ref = ref.strip(); hyp = hyp.strip()
    if not ref: return 0.0
    return edit_distance(ref, hyp) / max(1, len(ref))

def wer(ref, hyp):
    r = ref.strip().split(); h = hyp.strip().split()
    if not r: return 0.0
    return edit_distance(r, h) / max(1, len(r))

def compare_to_reference(result, ref_item):
    """Compare per-chunk tokens and overall text; return metrics."""
    ref_chunks = ref_item["chunks"]
    hyp_chunks = result["chunks"]
    chunk_cmp = []
    for i, rc in enumerate(ref_chunks):
        hc = hyp_chunks[i] if i < len(hyp_chunks) else None
        htokens = hc["tokens"] if hc else []
        chunk_cmp.append({
            "index": i,
            "ref_text": rc["text"], "hyp_text": hc["text"] if hc else None,
            "tokens_exact": htokens == rc["tokens"],
            "ref_num_tokens": len(rc["tokens"]), "hyp_num_tokens": len(htokens),
            "cer": cer(rc["text"], hc["text"]) if hc else 1.0,
            "wer": wer(rc["text"], hc["text"]) if hc else 1.0,
        })
    ref_text = ref_item["text"]; hyp_text = result["text"]
    return {
        "num_chunks_ref": len(ref_chunks), "num_chunks_hyp": len(hyp_chunks),
        "chunks": chunk_cmp,
        "text_exact": hyp_text.strip() == ref_text.strip(),
        "ref_text": ref_text, "hyp_text": hyp_text,
        "cer": cer(ref_text, hyp_text), "wer": wer(ref_text, hyp_text),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "audio" / "manifest.json"))
    ap.add_argument("--reference", default=str(ROOT / "results" / "reference.json"))
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "whisper-tiny"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "eval.json"))
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    manifest = json.loads(Path(args.manifest).read_text())
    reference = {x["id"]: x for x in json.loads(Path(args.reference).read_text())["items"]}
    configs = [
        ("cpu", None, "cpu"),
        ("ep", None, "ep"),
        ("ep_erf_filter", {"SPACEMIT_EP_DISABLE_OP_TYPE_FILTER": "Erf"}, "ep"),
    ]
    all_out = {
        "threads": args.threads,
        "model_dir": str(model_dir),
        "results": [],
    }
    for label, extra, backend in configs:
        sessions = WhisperSessions(model_dir, backend, args.threads, extra_ep_options=extra, dense_accuracy_level=0)
        for item in manifest["items"]:
            r = run_file(item["path"], item["lang"], backend, args.threads, model_dir,
                         sessions=sessions, extra_ep_options=extra, dense_accuracy_level=0)
            cmp_ = compare_to_reference(r, reference[item["id"]])
            rec = {
                "config": label, "backend": backend, "extra_ep_options": extra or {},
                "id": item["id"], "lang": item["lang"], "duration_s": r["audio_duration_s"],
                "text": r["text"], "comparison": cmp_,
                "timing_ms": {
                    "total": r["total_ms"],
                    "rtf": r["rtf"],
                    "chunks": [
                        {"encoder": c["encoder_ms"], "decoder_first": c["decoder_first_ms"],
                         "decoder_steps_sum": sum(c["decoder_steps_ms"]),
                         "decoder_total": c["decoder_total_ms"], "frontend": c["frontend_ms"],
                         "total": c["total_ms"], "num_tokens": c["num_tokens"],
                         "steps": c["decoder_steps_ms"]}
                        for c in r["chunks"]
                    ],
                },
                "raw": r,
            }
            all_out["results"].append(rec)
            print(f"{label:14s} {item['id']:8s} exact_text={cmp_['text_exact']} tokens={cmp_['chunks'][0]['tokens_exact']} "
                  f"cer={cmp_['cer']:.4f} total_ms={r['total_ms']:.1f} rtf={r['rtf']:.3f}", flush=True)
        del sessions
        gc.collect()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(all_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)

if __name__ == "__main__":
    main()
