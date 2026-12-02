# -*- coding: utf-8 -*-
"""通过 huggingface_hub + hf-mirror 下载 Qwen2.5-1.5B-Instruct 权重。"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import snapshot_download

REPO = "Qwen/Qwen2.5-1.5B-Instruct"
DEST = r"C:\deep seek\qwen2.5-1.5b\models\Qwen2.5-1.5B-Instruct"

path = snapshot_download(
    repo_id=REPO,
    local_dir=DEST,
    allow_patterns=[
        "*.json", "*.safetensors", "*.txt", "*.md",
        "tokenizer*", "vocab*", "merges*", "LICENSE",
    ],
    max_workers=8,
)
print("DOWNLOAD_OK:", path)
