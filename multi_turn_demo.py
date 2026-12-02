# -*- coding: utf-8 -*-
"""Qwen2.5-1.5B-Instruct 多轮对话示例（历史 + 当前问题）。

对照截图里“字符串拼接历史”的写法，这里改成模型官方的 Chat 模板。
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = r"C:\deep seek\qwen2.5-1.5b\models\Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).to("cuda" if torch.cuda.is_available() else "cpu")
model.eval()

# 1. 多轮历史用 messages 表示：user=用户说的，assistant=模型(系统)回的Qwen2.5-1.5B-Instruct
messages = [
    {"role": "system", "content": "请根据下面的对话历史回答用户的问题。"},
    {"role": "user", "content": "你好，请问今天天气怎么样？"},
    {"role": "assistant", "content": "今天是晴天，气温20到25度。"},
    {"role": "user", "content": "那明天呢？"},
    {"role": "assistant", "content": "明天是晴天，气温22到25度。"},
]

# 2. 当前这一轮的问题
current_input = "那后天的天气呢？"
messages.append({"role": "user", "content": current_input})

# 3. 用 Chat 模板编码：把 messages 变成模型认识的对话格式
prompt_input = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(prompt_input, return_tensors="pt").to(model.device)
input_len = inputs["input_ids"].shape[1]

# 4. 生成回复：只统计新 token，max_length 就别混用了
output_sequences = model.generate(
    **inputs,
    max_new_tokens=100,     # 新生成的 token 上限（不含输入）
    do_sample=True,
    temperature=0.7,        # 0.1→稳定但死板；0.7→自然对话
    top_p=0.9,
    repetition_penalty=1.05,
    pad_token_id=tokenizer.eos_token_id,
)

# 5. 解码时切掉 prompt，只打印模型新生成的回复
reply = tokenizer.decode(
    output_sequences[0][input_len:], skip_special_tokens=True
).strip()

print("=== 对话历史 ===")
role_cn = {"system": "系统", "user": "用户", "assistant": "助手"}
for m in messages:
    print(f"{role_cn[m['role']]}: {m['content']}")
print("\n=== 模型回复 ===")
print(reply)
