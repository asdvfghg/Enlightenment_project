"""Enlightenment Demo — Qwen2-VL-7B on MMBench.

Usage:
    python demo/demo.py
"""
import base64
import io
import os
import sys

import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from enlightenment import apply_enlightenment

DATA_DIR = os.path.join(os.environ.get("LMUData", "/home/jinliao/LMUData"))
MMBENCH_PATH = os.path.join(DATA_DIR, "MMBench_DEV_EN_V11.tsv")
NUM_SAMPLES = 5

print("Loading Qwen2-VL-7B-Instruct ...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-7B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="cuda:5",
    attn_implementation="eager",
    trust_remote_code=True,
)
model.eval()
processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct", trust_remote_code=True)

print("Applying Enlightenment (gamma=0.5) ...")
apply_enlightenment(model, gamma=0.5)

print(f"Running {NUM_SAMPLES} MMBench samples ...")
df = pd.read_csv(MMBENCH_PATH, sep="\t").head(NUM_SAMPLES)

correct = 0
for i, row in df.iterrows():
    q = str(row.get("question", ""))
    hint = str(row.get("hint", "")) if pd.notna(row.get("hint")) else ""
    choices = []
    for ch in ["A", "B", "C", "D"]:
        v = row.get(ch, "")
        if pd.notna(v) and str(v).strip():
            choices.append(f"{ch}. {v}")
    full_q = f"{q}\n{hint}\n" + "\n".join(choices) if hint else f"{q}\n" + "\n".join(choices)

    image = Image.open(io.BytesIO(base64.b64decode(str(row.get("image", "")))))
    ans = str(row.get("answer", "")).strip()
    prompt = f"{full_q}\n请直接回答选项字母（A/B/C/D）："

    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=image, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=10, do_sample=False)
    resp = processor.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    pc = ""
    for ch in ["A", "B", "C", "D"]:
        if ch in resp.upper():
            pc = ch
            break

    ok = "✓" if pc == ans else "✗"
    if pc == ans:
        correct += 1
    print(f"  [{i+1}] resp={resp.strip():20s} | ans={ans} got={pc} {ok}")

print(f"\nResult: {correct}/{NUM_SAMPLES} = {correct/NUM_SAMPLES:.0%}")

del model
torch.cuda.empty_cache()
print("Done.")
