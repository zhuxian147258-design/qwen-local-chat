# -*- coding: utf-8 -*-
"""Qwen2.5-1.5B-Instruct 本地对话脚本 (GPU / bf16 / 流式)。

用法:
    python chat.py                    # 交互式多轮对话
    python chat.py -p "你好"          # 单轮提问后退出
    python chat.py --cpu              # 没有显卡时用 CPU (会慢一些)
"""
import argparse
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models", "Qwen2.5-1.5B-Instruct")


def load_model(use_cuda=True):
    print("加载模型...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    if use_cuda and torch.cuda.is_available():
        model = model.to("cuda")
        dev = torch.cuda.get_device_name(0)
    else:
        model = model.to("cpu")
        dev = "CPU"
    model.eval()
    print(f"就绪 ({dev})。输入 exit 退出，/clear 清空上下文。\n", flush=True)
    return tokenizer, model


def generate(tokenizer, model, messages, max_new_tokens=512, temperature=0.7, stream=True):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True) if stream else None
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=0.8,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return reply


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--prompt", default=None, help="单轮提问；不给则进入交互模式")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = ap.parse_args()

    tokenizer, model = load_model(use_cuda=not args.cpu)
    messages = [{"role": "system", "content": "You are a helpful assistant."}]

    if args.prompt:
        messages.append({"role": "user", "content": args.prompt})
        reply = generate(tokenizer, model, messages, args.max_new_tokens, args.temperature, stream=True)
        return

    while True:
        try:
            q = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "q"):
            break
        if q == "/clear":
            messages = [{"role": "system", "content": "You are a helpful assistant."}]
            print("[上下文已清空]\n")
            continue
        messages.append({"role": "user", "content": q})
        print("Qwen: ", end="", flush=True)
        reply = generate(tokenizer, model, messages, args.max_new_tokens, args.temperature, stream=True)
        messages.append({"role": "assistant", "content": reply})
        print("\n")


if __name__ == "__main__":
    main()
