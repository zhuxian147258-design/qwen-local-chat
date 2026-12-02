# Qwen2.5-1.5B-Instruct 本地部署

## 目录

```
C:\deep seek\qwen2.5-1.5b\
├── chat.py                 # 对话脚本（GPU / bf16 / 流式）
├── download.py             # 备用：HF 镜像下载脚本
├── download_ms.ps1         # 本次使用的魔搭分段下载脚本
└── models\Qwen2.5-1.5B-Instruct\   # 模型权重（3.09 GB，SHA256 已校验）
```

## 用法

```powershell
cd "C:\deep seek\qwen2.5-1.5b"

# 交互式多轮对话（流式输出）
python chat.py

# 电影评价情感分类（正面/负面/中立）
python classify.py

# 单次提问
python chat.py -p "把下面这段润色一下：..."
python chat.py -p "用 JSON 提取：张三，28岁，北京" --max-new-tokens 200

# 没有显卡时（CPU，慢）
python chat.py --cpu -p "你好"
```

交互中：`/clear` 清空上下文，`exit` 退出。

## 网页版（极简前端）

```powershell
cd "C:\deep seek\qwen2.5-1.5b\webapp"
python -m uvicorn app:app --host 127.0.0.1 --port 7860
```

浏览器打开 <http://127.0.0.1:7860>：

- **对话**标签：流式多轮聊天，Enter 发送、Shift+Enter 换行、清空对话
- **情感分类**标签：粘贴影评点「判断情感」，也可直接访问 `http://127.0.0.1:7860/#cls`

接口：`POST /api/chat`（SSE 流式）、`POST /api/classify`、`GET /api/health`。

## 代码里调用

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

d = r"C:\deep seek\qwen2.5-1.5b\models\Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(d)
model = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.bfloat16).to("cuda")
msgs = [{"role": "user", "content": "你好"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda")
out = model.generate(ids, max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.8)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

## 实测数据（RTX 4060 Laptop 8GB）

- 加载：约 3 秒
- 生成：约 24.6 tokens/s
- 模型体积：3.09 GB（bf16），显存占用约 3.2 GB
- 权重校验：SHA256 = dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee（与魔搭官方一致）

## 提示

- 128K 长上下文会吃显存，8GB 卡建议常规长度（≤8K tokens）使用。
- 想更快 / 更省显存：可换 GGUF 量化版（llama.cpp / Ollama），或改用 vLLM 部署成 HTTP 服务。
- 协议 Apache-2.0，可商用。
