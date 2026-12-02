# -*- coding: utf-8 -*-
"""电影评价三分类（正面 / 负面 / 中立）—— Qwen2.5-1.5B-Instruct 完整示例。

启动后输入一句影评回车，输出类别；直接回车退出。
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 模型路径：指向本机已下载好的目录
MODEL_PATH = r"C:\deep seek\qwen2.5-1.5b\models\Qwen2.5-1.5B-Instruct"

# 1. 加载模型与分词器（bf16 + 显卡，显存约 3.2G）
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).to("cuda" if torch.cuda.is_available() else "cpu")
model.eval()

# 2. Prompt 模板：给出明确判断标准 + 要求只输出一个类别词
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
# 模型偶尔会输出近义词，统一归一化
SYNONYMS = {"中性": "中立", "中评": "中立", "好评": "正面", "正评": "正面", "差评": "负面", "负评": "负面"}


def build_prompt(text: str) -> str:
    """把用户输入套进模板（提示词工程）。"""
    return PROMPT_TEMPLATE.format(text=text)


@torch.inference_mode()
def classify(text: str):
    """返回 (类别, 模型原始输出)。"""
    prompt = build_prompt(text)

    # 3. 用 Chat 模板包装成消息格式，模型才知道自己是助手
    messages = [{"role": "user", "content": prompt}]
    prompt_input = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # 4. 编码：input_ids 是词表 id 张量，attention_mask 标记有效 token
    inputs = tokenizer(prompt_input, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    # 5. 推理：分类任务用贪心解码（do_sample=False）最稳定
    output_sequences = model.generate(
        **inputs,
        max_new_tokens=8,          # 只要一个词，8 个 token 足够
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

    # 6. 解码：按 token 长度切掉 prompt，再转成文本
    reply = tokenizer.decode(
        output_sequences[0][input_len:], skip_special_tokens=True
    ).strip()

    print(f"模型原始输出：{reply!r}")

    for label in LABELS:           # 从回答里提取类别
        if label in reply:
            return label, reply
    for word, label in SYNONYMS.items():
        if word in reply:
            return label, reply
    return "未识别", reply


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print("模型已就绪，输入电影评价开始分类（直接回车退出）\n")
    while True:
        try:
            text = input("请输入电影评价：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        label, _ = classify(text)
        print(f"分类结果：{label}\n")


if __name__ == "__main__":
    main()
