import json
import re
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supportdesk.engine import SupportDeskEnv
from supportdesk.scenarios import generate_tasks
from supportdesk.schema import Action
from run_eval import TOOL_SPEC, system_prompt

MODEL_ID = "Qwen/Qwen3-1.7B"
SEED = 42

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto", use_kernels=False,
)

tasks = generate_tasks(SEED, difficulty="standard")
env_init = SupportDeskEnv(seed=SEED, max_steps=5)
train_rows = []
for task in tasks:
    obs = env_init.reset(task.task_id)
    msgs = [
        {"role": "system", "content": system_prompt()},
        {
            "role": "user",
            "content": json.dumps({
                "task_id": obs.task_id,
                "ticket_id": obs.ticket_id,
                "customer_id": obs.customer_id,
                "ticket_body": obs.ticket_body,
            }),
        },
    ]
    p_str = tokenizer.apply_chat_template(
        msgs, tools=TOOL_SPEC, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    train_rows.append({"prompt": p_str, "task_id": task.task_id, "raw_messages": msgs})
env_init.close()

dataset = Dataset.from_list(train_rows)

def parse_qwen_tool_call(text: str) -> Action:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", clean, flags=re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(1))
            return Action(tool=str(d.get("name", "")), args=dict(d.get("arguments") or {}))
        except Exception:
            pass
    return Action(tool="invalid_text_response", args={"content": clean[:150]})

def cadelyt_reward_fn(completions, task_id, raw_messages, **kwargs):
    model.eval()
    n = len(completions)
    envs = [SupportDeskEnv(seed=SEED, max_steps=5) for _ in range(n)]
    histories = [list(m) for m in raw_messages]
    active = [True] * n
    replies = [str(c) for c in completions]

    for i in range(n):
        envs[i].reset(task_id[i])

    for _ in range(4):
        prompts_next, idxs = [], []
        for i in range(n):
            if not active[i]:
                continue
            res = envs[i].step(parse_qwen_tool_call(replies[i]))
            if res.terminated or res.truncated:
                active[i] = False
                continue
            histories[i].append({"role": "assistant", "content": replies[i]})
            histories[i].append({"role": "tool", "content": json.dumps(res.observation.last_result or {})})
            prompts_next.append(
                tokenizer.apply_chat_template(
                    histories[i], tools=TOOL_SPEC, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
            idxs.append(i)
        if not idxs:
            break
        inp = tokenizer(prompts_next, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            outs = model.generate(
                **inp, max_new_tokens=96, do_sample=True, temperature=0.7, pad_token_id=tokenizer.pad_token_id
            )
        plen = inp["input_ids"].shape[1]
        for idx, seq in zip(idxs, outs):
            replies[idx] = tokenizer.decode(seq[plen:], skip_special_tokens=True)

    rewards = [float(e.trajectory().reward) for e in envs]
    for e in envs:
        e.close()
    model.train()
    return rewards

peft_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")

args = GRPOConfig(
    output_dir="./qwen3-1.7b-local-rlvr",
    learning_rate=4e-5,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    num_generations=2,
    max_completion_length=128,
    num_train_epochs=1,
    logging_steps=1,
    fp16=True,
    report_to="none",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=cadelyt_reward_fn,
    args=args,
    train_dataset=dataset,
    peft_config=peft_config,
)

print("Bat dau train QLoRA 4-bit truc tiep tren RTX 3050 4GB...")
trainer.train()
trainer.save_model("./qwen3-1.7b-local-trained")
print("HOAN THANH! Da luu model tai ./qwen3-1.7b-local-trained")
