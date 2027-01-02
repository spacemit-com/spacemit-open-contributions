#!/usr/bin/env python3
"""Download the two fixed model revisions into models/."""
import os
import time

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

JOBS = [
    ("inclusionAI/UI-Venus-1.5-2B", "bc4c6e62a1c545e043761439be95646d801853a4",
     os.path.join(ROOT, "models", "UI-Venus-1.5-2B"),
     ["config.json", "generation_config.json", "preprocessor_config.json",
      "tokenizer.json", "tokenizer_config.json", "chat_template.json",
      "model.safetensors"]),
    ("mPLUG/GUI-Owl-1.5-2B-Instruct", "528ceaec795bbfbe6103bd79e03db849feadfb24",
     os.path.join(ROOT, "models", "GUI-Owl-1.5-2B-Instruct"),
     ["config.json", "generation_config.json", "preprocessor_config.json",
      "video_preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
      "chat_template.json", "model.safetensors", "vocab.json", "merges.txt"]),
]

for repo, revision, dest, patterns in JOBS:
    t = time.time()
    print("START", repo, revision, flush=True)
    snapshot_download(repo_id=repo, revision=revision, local_dir=dest,
                      allow_patterns=patterns, max_workers=4)
    print("DONE", repo, "%.1fs" % (time.time() - t), flush=True)
