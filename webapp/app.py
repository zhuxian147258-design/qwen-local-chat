# -*- coding: utf-8 -*-
"""Qwen2.5-1.5B-Instruct 极简 Web 后端（FastAPI）。

启动:
    cd C:\\deep seek\\qwen2.5-1.5b\\webapp
    python -m uvicorn app:app --host 127.0.0.1 --port 7860
然后浏览器打开 http://127.0.0.1:7860
"""
import asyncio
import json
import os
import queue
import threading
import time

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "Qwen2.5-1.5B-Instruct")

print("加载模型 ...", flush=True)
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).to("cuda" if torch.cuda.is_available() else "cpu")
model.eval()
DEVICE = model.device
MODEL_LOCK = threading.Lock()   # 同一时刻只允许一个生成任务
print(f"模型就绪，耗时 {time.time() - t0:.1f}s，设备 {DEVICE}", flush=True)

app = FastAPI(title="Qwen2.5-1.5B 极简前端")

SYSTEM_PROMPT = "You are a helpful assistant."
PROMPT_TEMPLATE = (
    "请判断以下影评的情感类别，只能从 正面、负面、中立 中选一个。\n"
    "判断标准：\n"
    "- 正面：明确表达喜欢、推荐、赞美；\n"
    "- 负面：明确表达不喜欢、失望、批评；\n"
    "- 中立：褒贬都有但整体平淡，或没有明显情感倾向（如「一般」「还行」「中规中矩」「没感觉」）。\n"
    "影评：{text}\n"
    "只输出一个词：正面 或 负面 或 中立"
)
LABELS = ["正面", "负面", "中立"]
SYNONYMS = {"中性": "中立", "中评": "中立", "好评": "正面", "差评": "负面"}


class ChatReq(BaseModel):
    messages: list[dict]
    max_new_tokens: int = 512
    temperature: float = 0.7


class ClassifyReq(BaseModel):
    text: str


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}


def _chat_worker(q: "queue.Queue", messages, max_new_tokens: int, temperature: float):
    """后台线程：独占模型生成文本，把增量放入队列。结束/异常都放 None 收尾。"""
    try:
        with MODEL_LOCK:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=4096
            ).to(DEVICE)
            streamer = TextIteratorStreamer(
                tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120
            )
            kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=max(max_new_tokens, 1),
                do_sample=temperature > 0,
                temperature=max(temperature, 0.01),
                top_p=0.8,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.eos_token_id,
            )
            thread = threading.Thread(target=model.generate, kwargs=kwargs, daemon=True)
            thread.start()
            try:
                for chunk in streamer:
                    if chunk:
                        q.put(chunk)
            finally:
                thread.join(timeout=2)
    except Exception as e:  # 生成失败也要通知前端，并释放锁
        q.put(f"\n[生成出错] {e}")
    finally:
        q.put(None)


@app.post("/api/chat")
async def chat(req: ChatReq):
    """流式对话（SSE）。客户端中途断开也不影响锁释放。"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [
        {"role": m["role"], "content": str(m["content"])}
        for m in req.messages
        if m.get("role") in ("user", "assistant")
    ]

    q: "queue.Queue" = queue.Queue()
    threading.Thread(
        target=_chat_worker,
        args=(q, messages, req.max_new_tokens, req.temperature),
        daemon=True,
    ).start()

    async def gen():
        while True:
            chunk = await asyncio.to_thread(q.get)
            if chunk is None:
                break
            yield "data: " + json.dumps({"t": chunk}, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/classify")
def classify(req: ClassifyReq):
    """情感分类：返回类别与模型原始输出。"""
    text = req.text.strip()
    if not text:
        return {"label": "空输入", "raw": ""}
    prompt = PROMPT_TEMPLATE.format(text=text)
    messages = [{"role": "user", "content": prompt}]
    with MODEL_LOCK:
        chat_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(chat_text, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    label = "未识别"
    for lb in LABELS:
        if lb in reply:
            label = lb
            break
    else:
        for word, lb in SYNONYMS.items():
            if word in reply:
                label = lb
                break
    return {"label": label, "raw": reply}
