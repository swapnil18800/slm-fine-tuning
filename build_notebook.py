"""Builds fft_lora_takehome.ipynb (the reference notebook for the FFT vs LoRA take-home).

Run:  python3 build_notebook.py
Cells tagged "pure" need no GPU / torch and are exercised by test_pure_cells.py.
"""
import json
from pathlib import Path

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")})


def code(src, pure=False):
    meta = {"tags": ["pure"]} if pure else {}
    cells.append({"cell_type": "code", "metadata": meta, "execution_count": None,
                  "outputs": [], "source": src.strip("\n")})


# --------------------------------------------------------------------------- 0
md(r"""
# FFT vs LoRA take-home: order extraction with Qwen2.5-0.5B-Instruct

**AI assistance declaration (required by the brief, section 8).** Parts of this notebook's code
were drafted with an AI assistant (Claude) and then reviewed, run and checked by me. All numbers
come from my own runs with my own seed. The written answers W1 to W8 are my own words.
*(Edit this cell so it is accurate about where you used AI help.)*

**How to run.** Colab → Runtime → Change runtime type → **T4 GPU**. Set `STUDENT_ID` in the
second code cell, then Runtime → Run all. Total time is roughly 45 to 75 minutes on a T4
(the DPO bonus adds about 15 minutes; set `RUN_DPO_BONUS = False` to skip it).

Order of work: data (Part 1) → base model eval (Part 3) → FFT → LoRA (Parts 2 to 4) →
hyperparameter experiment (Part 2) → comparison, figures, written answers (Parts 3 to 5) → optional DPO.
""")

code(r"""
# Install trl and peft before importing transformers. If Colab asks to restart, do it and continue below.
# `datasets` is not upgraded on purpose: Colab's version is new enough, and upgrading it pulls a pyarrow
# that conflicts with Colab's preinstalled cudf (unused here). A pip "dependency conflicts" note about
# cudf/pyarrow is harmless if you still see one.
!pip install -q -U trl peft accelerate
""")

# --------------------------------------------------------------------------- setup
md("## 0. Setup: student id, seed, versions, results file")

code(r"""
import hashlib

STUDENT_ID = "REPLACE_WITH_YOUR_STUDENT_ID"   # <-- your student id, exactly as registered

# Seed derived exactly as the brief specifies; used for data generation and training.
seed = int(hashlib.sha256(STUDENT_ID.encode()).hexdigest(), 16) % 2**31
print("seed =", seed)
""", pure=True)

code(r"""
import os, re, gc, json, time, math, random, inspect
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, transformers, trl, peft, datasets
from packaging import version
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import Dataset

assert torch.cuda.is_available(), "Switch the runtime to a T4 GPU."
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# Where everything is written. Set USE_DRIVE = True to survive Colab disconnects.
USE_DRIVE = False
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/fft_lora"
else:
    OUT = "/content/fft_lora"
os.makedirs(OUT, exist_ok=True)
RESULTS_PATH = f"{OUT}/{STUDENT_ID}_results.json"

env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
       "transformers": transformers.__version__, "trl": trl.__version__, "peft": peft.__version__}
print(env)

transformers.set_seed(seed)


def to_py(o):
    # Recursively convert NumPy / torch scalars to plain Python so json.dump works.
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, torch.Tensor):
        return o.item() if o.numel() == 1 else o.tolist()
    return o


# Resume from an earlier partial run if the file exists (useful with USE_DRIVE).
if os.path.exists(RESULTS_PATH):
    with open(RESULTS_PATH) as f:
        results = json.load(f)
    print("Loaded existing results with keys:", list(results))
else:
    results = {}
results.update({"student_id": STUDENT_ID, "seed": seed, "env": env})


def save_results():
    # Called after every part, because Colab can disconnect without warning.
    with open(RESULTS_PATH, "w") as f:
        json.dump(to_py(results), f, indent=2)
    print("saved", RESULTS_PATH)


save_results()
""")

# --------------------------------------------------------------------------- Part 1 data
md(r"""
## Part 1. The task and the data

The model gets one sentence about an order and must answer with **only** a JSON object with six keys
in a fixed order. Train / val / test_id use templates T1 to T4; test_ood uses unseen templates T5 and T6.
""")

code(r"""
import json, random

KEYS = ["order_id", "quantity", "item", "customer", "city", "date"]

ITEMS = ["blue mug", "steel bottle", "wooden spoon", "red notebook", "cotton towel", "glass jar",
         "desk lamp", "yoga mat", "leather wallet", "ceramic bowl", "phone charger", "wool scarf",
         "garden hose", "bamboo tray", "travel pillow", "copper kettle", "canvas bag", "silver ring"]
NAMES = ["Priya", "Rahul", "Ananya", "Vikram", "Meera", "Arjun", "Kavya", "Rohan", "Isha", "Aditya",
         "Neha", "Karan", "Sneha", "Dev", "Pooja", "Nikhil", "Tara", "Sameer", "Riya", "Kabir",
         "Leela", "Omar"]
CITIES = ["Pune", "Mumbai", "Delhi", "Chennai", "Kolkata", "Jaipur", "Lucknow", "Indore", "Surat",
          "Nagpur", "Bhopal", "Kochi", "Mysore", "Goa", "Patna", "Ranchi", "Vadodara"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
assert len(ITEMS) >= 15 and len(NAMES) >= 20 and len(CITIES) >= 15

TEMPLATES = {
    "T1": "Order #{order_id}: {quantity} x {item} shipped to {customer} in {city} on {date}.",
    "T2": "{customer} from {city} ordered {quantity} {item} (order {order_id}) on {date}.",
    "T3": "On {date}, {customer} ({city}) bought {quantity} units of {item}. Reference: #{order_id}.",
    "T4": "Shipment note - ref {order_id}; item: {item}; quantity: {quantity}; recipient: {customer}, {city}; date: {date}.",
    # unseen templates, test_ood only
    "T5": "Hi team, please note that {customer} in {city} placed order {order_id} for {quantity} x {item} on {date}.",
    "T6": "{date} | {city} | {customer} | {item} x{quantity} | #{order_id}",
}
ID_TEMPLATES = ["T1", "T2", "T3", "T4"]

# The prompt, exactly as given in the brief (sent as one user message via the chat template).
PROMPT = ("Extract the order details from the text below as JSON with the keys order_id, quantity, "
          "item, customer, city, date. Return only the JSON.\nText: {text}")


def make_example(rng, template_id):
    # One (text, gold) pair. Gold keys are inserted in the required order, so json.dumps keeps it.
    fields = {
        "order_id": str(rng.randint(1000, 9999)),
        "quantity": rng.randint(1, 9),
        "item": rng.choice(ITEMS),
        "customer": rng.choice(NAMES),
        "city": rng.choice(CITIES),
        "date": f"{rng.randint(1, 28)} {rng.choice(MONTHS)}",
    }
    text = TEMPLATES[template_id].format(**fields)
    gold = {k: fields[k] for k in KEYS}
    return {"text": text, "gold": gold, "template": template_id}


def make_split(rng, n, template_ids, exclude_texts=(), shuffle=True):
    # Cycles through the templates so they are balanced, and regenerates any text already used.
    seen, out = set(exclude_texts), []
    while len(out) < n:
        ex = make_example(rng, template_ids[len(out) % len(template_ids)])
        if ex["text"] in seen:
            continue
        seen.add(ex["text"])
        out.append(ex)
    if shuffle:
        rng.shuffle(out)
    return out


# One Random object per split, so changing one split's size never changes another split.
train = make_split(random.Random(seed + 1), 1000, ID_TEMPLATES)
train_texts = {e["text"] for e in train}
val = make_split(random.Random(seed + 2), 100, ID_TEMPLATES, train_texts)
val_texts = {e["text"] for e in val}
test_id = make_split(random.Random(seed + 3), 200, ID_TEMPLATES, train_texts | val_texts)
# test_ood: 50 T5 examples first, then 50 T6 examples, NOT shuffled.
test_ood = (make_split(random.Random(seed + 4), 50, ["T5"], train_texts, shuffle=False)
            + make_split(random.Random(seed + 5), 50, ["T6"], train_texts, shuffle=False))

test_id_texts = {e["text"] for e in test_id}
test_ood_texts = {e["text"] for e in test_ood}
overlap_id = len(train_texts & test_id_texts)
overlap_ood = len(train_texts & test_ood_texts)
leakage_overlap = overlap_id + overlap_ood
print(f"overlap train/test_id = {overlap_id}, train/test_ood = {overlap_ood}")
assert leakage_overlap == 0

from collections import Counter
print("sizes:", len(train), len(val), len(test_id), len(test_ood))
print("train template counts:", dict(sorted(Counter(e["template"] for e in train).items())))
print("test_ood order check:", [e["template"] for e in test_ood[48:52]])
""", pure=True)

code(r"""
# One printed example per template (all six, so the OOD templates are visible too).
for tid in TEMPLATES:
    pool = test_ood if tid in ("T5", "T6") else train
    ex = next(e for e in pool if e["template"] == tid)
    print(f"[{tid}] {ex['text']}\n      gold: {json.dumps(ex['gold'])}\n")
""", pure=True)

md("### 1.3 General probe (forgetting check): 20 arithmetic questions, then 10 capitals, fixed order")

code(r"""
import re

CAPITALS = [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Egypt", "Cairo"),
            ("Canada", "Ottawa"), ("Kenya", "Nairobi"), ("Spain", "Madrid"), ("Germany", "Berlin"),
            ("Australia", "Canberra"), ("India", "Delhi")]
GENERAL_PROMPT = "Answer briefly. {question}"

prng = random.Random(seed + 6)
general = []
for _ in range(20):
    op = prng.choice(["+", "-"])
    a, b = prng.randint(10, 99), prng.randint(10, 99)
    while op == "-" and a <= b:                    # subtraction needs a > b
        a, b = prng.randint(10, 99), prng.randint(10, 99)
    ans = a + b if op == "+" else a - b
    general.append({"question": f"What is {a} {op} {b}?", "answer": str(ans), "kind": "math"})
for country, capital in CAPITALS:
    general.append({"question": f"What is the capital of {country}?", "answer": capital, "kind": "capital"})
assert len(general) == 30 and general[0]["kind"] == "math" and general[20]["kind"] == "capital"
print(general[0], general[20], sep="\n")
""", pure=True)

code(r"""
results["data"] = {"train": len(train), "val": len(val), "test_id": len(test_id),
                   "test_ood": len(test_ood), "general": len(general), "leakage_overlap": leakage_overlap}
save_results()
""")

# --------------------------------------------------------------------------- metrics (pure)
md(r"""
### Metrics and error labels

* `strict_valid`: the *whole* output parses as a JSON object (catches any extra text or code fences).
* `field_acc`: first `{...}` block parsed, share of the 6 fields correct (partial credit).
* `exact_match`: same parsing, all 6 fields correct.
* `general_acc`: share of the 30 probe questions passed.
""")

code(r"""
LABELS = ["not_json", "truncated", "code_fence", "extra_text", "wrong_key", "missing_field", "wrong_value", "ok"]
GENERAL_LABELS = ["ok", "extra_text", "wrong_answer"]


def first_json_block(output):
    # The first {...} block (non-greedy), parsed; None if absent, unparsable, or not a dict.
    m = re.search(r"\{.*?\}", output, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def is_strict_valid(output):
    try:
        return isinstance(json.loads(output.strip()), dict)
    except json.JSONDecodeError:
        return False


def field_correct(pred, gold, k):
    return k in pred and str(pred[k]).strip() == str(gold[k])


def score_extraction(output, gold):
    pred = first_json_block(output)
    n_correct = 0 if pred is None else sum(field_correct(pred, gold, k) for k in KEYS)
    return {"strict_valid": float(is_strict_valid(output)),
            "field_acc": n_correct / 6,
            "exact_match": float(n_correct == 6)}


def general_pass(output, item):
    if item["kind"] == "math":   # whole-number match: 85 must not match 185 or 850
        return re.search(rf"(?<!\d){re.escape(item['answer'])}(?!\d)", output) is not None
    return item["answer"].lower() in output.lower()


def label_extraction(output, gold, truncated):
    # First label in LABELS that applies. `truncated` = generation hit max_new_tokens without EOS.
    pred = first_json_block(output)
    if "{" not in output:
        return "not_json"
    if truncated:
        return "truncated"
    if pred is None:
        return "not_json"
    if "```" in output:
        return "code_fence"
    if not is_strict_valid(output):
        return "extra_text"
    if set(pred) - set(KEYS):
        return "wrong_key"
    if set(KEYS) - set(pred):
        return "missing_field"
    if not all(field_correct(pred, gold, k) for k in KEYS):
        return "wrong_value"
    return "ok"


def label_general(output, item):
    # Auto-suggestion only: review these by eye (print with repr) before submitting.
    if not general_pass(output, item):
        return "wrong_answer"
    short = len(output.split()) <= 8 and "\n" not in output.strip()
    return "ok" if short else "extra_text"
""", pure=True)

code(r"""
# Sanity checks on hand-made bad outputs (also useful for thinking about W1).
g = {"order_id": "4821", "quantity": 3, "item": "blue mug", "customer": "Priya", "city": "Pune", "date": "14 March"}
cases = {
    "perfect": json.dumps(g),
    "chatter": "Sure! Here is the JSON: " + json.dumps(g),
    "fenced": "```json\n" + json.dumps(g) + "\n```",
    "wrong city": json.dumps({**g, "city": "Mumbai"}),
    "renamed key": json.dumps({("name" if k == "customer" else k): v for k, v in g.items()}),
    "quantity as str": json.dumps({**g, "quantity": "3"}),
    "cut off": '{"order_id": "4821", "quantity": 3, "item": "blue',
    "prose": "The order was placed by Priya.",
}
for name, out in cases.items():
    print(f"{name:16s} {score_extraction(out, g)}  label={label_extraction(out, g, truncated=(name == 'cut off'))}")
""", pure=True)

# --------------------------------------------------------------------------- model helpers
md("### Model loading, generation and evaluation helpers (reused for every model)")

code(r"""
# transformers >= 4.56 calls the argument `dtype`; older versions use `torch_dtype`.
DTYPE_KW = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model():
    # fp32 on purpose: a T4 has no bf16 support, and no quantization keeps the memory comparison fair.
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **{DTYPE_KW: torch.float32}).to("cuda")
    assert next(model.parameters()).dtype == torch.float32
    return model


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


tok = load_tokenizer()
EOS_IDS = set()
for t in (tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
    if t is not None:
        EOS_IDS.add(t)


@torch.inference_mode()
def generate(model, prompts, batch_size=32, max_new_tokens=100):
    # Greedy decoding of single-turn chat prompts. Returns (texts, truncated_flags).
    tok.padding_side = "left"                     # right padding breaks batched generation
    model.eval()
    texts, truncated = [], []
    for i in range(0, len(prompts), batch_size):
        chat = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                        add_generation_prompt=True) for p in prompts[i:i + batch_size]]
        enc = tok(chat, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             repetition_penalty=1.0,       # Qwen's default config sets 1.05; plain greedy here
                             pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]  # only the newly generated tokens
        for row in new:
            ids = row.tolist()
            texts.append(tok.decode(ids, skip_special_tokens=True))
            truncated.append(not any(t in EOS_IDS for t in ids))
    tok.padding_side = "right"
    return texts, truncated


def evaluate_extraction(model, examples):
    outs, trunc = generate(model, [PROMPT.format(text=e["text"]) for e in examples])
    records = []
    for e, o, t in zip(examples, outs, trunc):
        s = score_extraction(o, e["gold"])
        records.append({**s, "output": o, "truncated": t, "label": label_extraction(o, e["gold"], t)})
    metrics = {k: float(np.mean([r[k] for r in records])) for k in ("strict_valid", "field_acc", "exact_match")}
    return metrics, records


def evaluate_general(model):
    outs, _ = generate(model, [GENERAL_PROMPT.format(question=g["question"]) for g in general])
    records = [{"pass": general_pass(o, g), "output": o, "label": label_general(o, g)} for g, o in zip(general, outs)]
    return float(np.mean([r["pass"] for r in records])), records


def evaluate_all(model, sets=("test_id", "test_ood", "general")):
    # Returns (metrics dict in results.json shape, raw records for side-by-side / failure analysis).
    metrics, raw = {}, {}
    if "test_id" in sets:
        metrics["test_id"], raw["test_id"] = evaluate_extraction(model, test_id)
    if "test_ood" in sets:
        metrics["test_ood"], raw["test_ood"] = evaluate_extraction(model, test_ood)
    if "general" in sets:
        metrics["general_acc"], raw["general"] = evaluate_general(model)
    return metrics, raw
""")

# --------------------------------------------------------------------------- base eval
md("## Part 3 (first step). Evaluate the original model before any tuning")

code(r"""
RAW = {}   # raw outputs of every model, kept for the comparison and failure analysis

base_model = load_model()
t0 = time.time()
base_metrics, RAW["base"] = evaluate_all(base_model)
print(f"base eval took {time.time() - t0:.0f}s")
print(json.dumps(base_metrics, indent=2))
results["baseline"] = base_metrics
save_results()

# A few raw base outputs, with repr so fences/newlines are visible.
for r in RAW["base"]["test_id"][:3]:
    print(repr(r["output"]), "->", r["label"])
del base_model
free_gpu()
""")

# --------------------------------------------------------------------------- training
md(r"""
## Part 2. Training (FFT and LoRA share one function)

Data is in TRL's *conversational prompt-completion* format, so the loss is computed on the completion
(the JSON plus the end-of-turn token) only. The mask is checked on a real batch for every run.
""")

code(r"""
from trl import SFTConfig, SFTTrainer
from peft import LoraConfig


def to_conversational(ex):
    return {"prompt": [{"role": "user", "content": PROMPT.format(text=ex["text"])}],
            "completion": [{"role": "assistant", "content": json.dumps(ex["gold"])}]}


train_ds = Dataset.from_list([to_conversational(e) for e in train])
val_ds = Dataset.from_list([to_conversational(e) for e in val])

PER_DEVICE_BATCH, GRAD_ACCUM = 8, 2            # effective batch = 16
EFFECTIVE_BATCH = PER_DEVICE_BATCH * GRAD_ACCUM
MAX_LENGTH = 512
FFT_LR, LORA_LR, EPOCHS = 1e-5, 2e-4, 2
LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS = 16, 32, 0.05, "all-linear"


def filtered_kwargs(cls, kw):
    # TRL renames arguments between releases; drop (and report) any this version does not know.
    params = inspect.signature(cls.__init__).parameters
    unknown = [k for k in kw if k not in params]
    if unknown:
        print(f"[warn] {cls.__name__} does not accept {unknown}; dropped")
    return {k: v for k, v in kw.items() if k in params}


def make_sft_config(run_name, lr, epochs):
    steps_per_epoch = math.ceil(len(train_ds) / EFFECTIVE_BATCH)
    warmup = max(1, round(0.05 * steps_per_epoch * epochs))      # 5% warmup
    kw = dict(output_dir=f"{OUT}/{run_name}", num_train_epochs=epochs,
              per_device_train_batch_size=PER_DEVICE_BATCH, gradient_accumulation_steps=GRAD_ACCUM,
              per_device_eval_batch_size=16, learning_rate=lr, lr_scheduler_type="cosine",
              warmup_steps=warmup, logging_steps=10, eval_strategy="epoch", save_strategy="no",
              report_to="none", seed=seed, data_seed=seed, optim="adamw_torch",
              fp16=False, bf16=False,                      # fp32 throughout
              gradient_checkpointing=False,                # no memory tricks (fair comparison)
              max_length=MAX_LENGTH, completion_only_loss=True, packing=False)
    return SFTConfig(**filtered_kwargs(SFTConfig, kw))


def check_loss_mask(trainer, verbose=True):
    # Decode only the graded positions (label != -100) of the first example of a real batch.
    batch = next(iter(trainer.get_train_dataloader()))
    labels, ids = batch["labels"][0], batch["input_ids"][0]
    graded_text = tok.decode(labels[labels != -100])
    full_text = tok.decode(ids[batch["attention_mask"][0].bool()] if "attention_mask" in batch else ids)
    ok = (graded_text.lstrip().startswith("{") and "<|im_end|>" in graded_text
          and "Extract the order" not in graded_text)
    if verbose:
        print("FULL INPUT:\n" + full_text + "\n")
        print("GRADED TOKENS:\n" + repr(graded_text))
        print("loss mask verified:", ok)
    return ok, graded_text, full_text


def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def dir_size_mb(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e6


def run_sft(run_name, method, lr, epochs=EPOCHS, r=LORA_R, alpha=LORA_ALPHA,
            eval_sets=("test_id", "test_ood", "general"), save=True):
    # Train one model (method = "full" or "lora"), evaluate it, measure resources, free the GPU.
    # Everything heavy stays local, so it is released when the function returns.
    model = load_model()
    peft_config = None
    if method == "lora":
        peft_config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=LORA_DROPOUT,
                                 target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    tok.padding_side = "right"
    trainer = SFTTrainer(model=model, args=make_sft_config(run_name, lr, epochs),
                         train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tok, peft_config=peft_config)
    mask_ok, graded_text, full_text = check_loss_mask(trainer, verbose=save)
    assert mask_ok, "Loss mask is wrong: look for the completion-only option for your TRL version."

    model = trainer.model                         # PeftModel for LoRA (adapters included)
    trainable, total = count_params(model)

    torch.cuda.reset_peak_memory_stats()          # model already loaded, so the peak includes weights
    t0 = time.time()
    trainer.train()
    train_seconds = time.time() - t0
    peak_gpu_gb = torch.cuda.max_memory_allocated() / 1e9

    logs = trainer.state.log_history
    loss_history = [[int(l["step"]), float(l["loss"])] for l in logs if "loss" in l]
    val_history = [[float(l["epoch"]), float(l["eval_loss"])] for l in logs if "eval_loss" in l]

    if method == "full":
        predicted_gb = 16 * total / 1e9
    else:
        predicted_gb = (4 * (total - trainable) + 16 * trainable) / 1e9

    metrics, raw = evaluate_all(model, eval_sets)

    saved_mb = None
    if save:
        save_dir = f"{OUT}/{run_name}_saved"
        if method == "full":
            trainer.save_model(save_dir)          # full weights (+ tokenizer files)
        else:
            model.save_pretrained(save_dir)       # adapter only
        saved_mb = dir_size_mb(save_dir)

    out = {"metrics": metrics, "raw": raw, "loss_history": loss_history, "val_history": val_history,
           "mask_ok": mask_ok, "graded_text": graded_text, "full_text": full_text,
           "resources": {"trainable_params": trainable, "total_params": total,
                         "predicted_gb": predicted_gb, "peak_gpu_gb": peak_gpu_gb,
                         "train_seconds": train_seconds, "saved_mb": saved_mb}}
    del trainer, model
    free_gpu()
    return out
""")

md("### Full fine-tuning (every weight trainable, lr 1e-5)")

code(r"""
full_run = run_sft("full", "full", FFT_LR)
RAW["full"] = full_run["raw"]
results["full"] = {
    "config": {"learning_rate": FFT_LR, "epochs": EPOCHS, "effective_batch": EFFECTIVE_BATCH,
               "loss_mask_verified": full_run["mask_ok"]},
    **full_run["metrics"],
    "resources": full_run["resources"],
    "loss_history": full_run["loss_history"],
}
print(json.dumps({k: v for k, v in results["full"].items() if k != "loss_history"}, indent=2))
print("val loss per epoch:", full_run["val_history"])
save_results()
""")

md("### LoRA (r=16, alpha=32, dropout 0.05, all linear layers, lr 2e-4)")

code(r"""
lora_run = run_sft("lora", "lora", LORA_LR)
RAW["lora"] = lora_run["raw"]
results["lora"] = {
    "config": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "target_modules": LORA_TARGETS,
               "learning_rate": LORA_LR, "epochs": EPOCHS, "effective_batch": EFFECTIVE_BATCH,
               "loss_mask_verified": lora_run["mask_ok"]},
    **lora_run["metrics"],
    "resources": lora_run["resources"],
    "loss_history": lora_run["loss_history"],
}
print(json.dumps({k: v for k, v in results["lora"].items() if k != "loss_history"}, indent=2))
print("val loss per epoch:", lora_run["val_history"])
save_results()
""")

code(r"""
# 2.3 check: training loss goes down in both runs (first logged vs last logged value).
for m in ("full", "lora"):
    h = results[m]["loss_history"]
    print(f"{m}: first loss {h[0][1]:.4f} at step {h[0][0]}, last {h[-1][1]:.4f} at step {h[-1][0]}, "
          f"went down: {h[-1][1] < h[0][1]}")
""")

# --------------------------------------------------------------------------- HP experiment
md(r"""
## Part 2.2. One controlled experiment: LoRA learning rate

Only the learning rate changes (2e-5, 2e-4, 2e-3). r, alpha, epochs, data and seed stay fixed.
The 2e-4 run is the main LoRA run, so only two new runs are trained.

**Hypothesis (written before running, W5):** edit the string in the next cell *before* you run the experiment.
""")

code(r"""
HP_PARAM = "learning_rate"
HP_VALUES = [2e-5, LORA_LR, 2e-3]          # middle value = main LoRA run
HP_HYPOTHESIS = (
    "TODO: write your own hypothesis BEFORE running the next cell. "
    "Give a direction for final loss, test_id exact_match and general_acc at each learning rate, and a reason."
)
results["hp_experiment"] = {"parameter": HP_PARAM, "hypothesis": HP_HYPOTHESIS, "runs": []}
save_results()
""")

code(r"""
hp_runs = []
for v in HP_VALUES:
    if v == LORA_LR:   # reuse the main run instead of retraining
        run = {"loss_history": results["lora"]["loss_history"],
               "metrics": {"test_id": results["lora"]["test_id"], "general_acc": results["lora"]["general_acc"]}}
    else:
        run = run_sft(f"lora_lr{v:g}", "lora", v, eval_sets=("test_id", "general"), save=False)
    hp_runs.append({"value": v, "final_train_loss": run["loss_history"][-1][1],
                    "test_id_exact_match": run["metrics"]["test_id"]["exact_match"],
                    "general_acc": run["metrics"]["general_acc"]})
    print(hp_runs[-1])
results["hp_experiment"]["runs"] = hp_runs
save_results()
pd.DataFrame(hp_runs)
""")

# --------------------------------------------------------------------------- Part 3 comparison
md("## Part 3. Original vs tuned models")

code(r"""
# 3.1 Metrics table, built from the results dictionary (no hand-typed numbers).
rows = []
for name, key in (("Base", "baseline"), ("FFT", "full"), ("LoRA", "lora")):
    r = results[key]
    rows.append({"model": name,
                 **{f"test_id {m}": r["test_id"][m] for m in ("strict_valid", "field_acc", "exact_match")},
                 **{f"test_ood {m}": r["test_ood"][m] for m in ("strict_valid", "field_acc", "exact_match")},
                 "general_acc": r["general_acc"]})
metrics_df = pd.DataFrame(rows).set_index("model")
for m in ("full", "lora"):
    print(f"{m} beats base on test_id exact_match:",
          results[m]["test_id"]["exact_match"] > results["baseline"]["test_id"]["exact_match"])
metrics_df.round(3)
""")

code(r"""
# 3.2 Side-by-side on the fixed comparison set (section 3.7). Labels are auto-suggested:
# REVIEW EVERY ONE by eye below and override in LABEL_OVERRIDES if you disagree.
FIXED = [("test_id[0]", "test_id", 0), ("test_id[1]", "test_id", 1), ("test_id[2]", "test_id", 2),
         ("test_ood[0]", "test_ood", 0), ("test_ood[50]", "test_ood", 50),
         ("general[0]", "general", 0), ("general[20]", "general", 20)]
LABEL_OVERRIDES = {}   # e.g. {("test_ood[50]", "lora"): "wrong_value"}

side_by_side = []
for sid, split, i in FIXED:
    if split == "general":
        prompt, gold = GENERAL_PROMPT.format(question=general[i]["question"]), general[i]["answer"]
    else:
        ex = (test_id if split == "test_id" else test_ood)[i]
        prompt, gold = PROMPT.format(text=ex["text"]), ex["gold"]
    entry = {"id": sid, "prompt": prompt, "gold": gold}
    labels = {}
    for m in ("base", "full", "lora"):
        rec = RAW[m][split][i]
        entry[m] = rec["output"]
        labels[m] = LABEL_OVERRIDES.get((sid, m), rec["label"])
    entry["labels"] = labels
    side_by_side.append(entry)

for e in side_by_side:
    print("=" * 100, f"\n{e['id']}   gold: {e['gold'] if isinstance(e['gold'], str) else json.dumps(e['gold'])}")
    for m in ("base", "full", "lora"):
        print(f"  {m:5s} [{e['labels'][m]:13s}] {e[m]!r}")
results["side_by_side"] = side_by_side
save_results()
""")

code(r"""
# Label counts over the whole test sets: which error types disappear after tuning? (supports W6/W7)
label_counts = {}
for m in ("base", "full", "lora"):
    for split in ("test_id", "test_ood"):
        label_counts[(m, split)] = Counter(r["label"] for r in RAW[m][split])
pd.DataFrame(label_counts).fillna(0).astype(int).reindex(LABELS).dropna(how="all")
""")

code(r"""
# 3.3 (a) training-loss curves, FFT and LoRA on one plot
fig, ax = plt.subplots(figsize=(8, 4.5))
for key, name in (("full", "FFT (lr 1e-5)"), ("lora", "LoRA r=16 (lr 2e-4)")):
    steps, losses = zip(*results[key]["loss_history"])
    ax.plot(steps, losses, marker="o", label=name)
ax.set_xlabel("optimizer step")
ax.set_ylabel("training loss (completion tokens only)")
ax.set_title("Training loss: full fine-tuning vs LoRA")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_loss_curves.png", dpi=150)
plt.show()

# 3.3 (b) grouped bars: exact_match on test_id and test_ood, and general_acc, for Base / FFT / LoRA
groups = ["Base", "FFT", "LoRA"]
series = {"test_id exact_match": metrics_df["test_id exact_match"],
          "test_ood exact_match": metrics_df["test_ood exact_match"],
          "general_acc": metrics_df["general_acc"]}
x = np.arange(len(groups))
width = 0.26
fig, ax = plt.subplots(figsize=(8, 4.5))
for j, (name, vals) in enumerate(series.items()):
    bars = ax.bar(x + (j - 1) * width, vals.values, width, label=name)
    ax.bar_label(bars, fmt="%.2f", fontsize=8)
ax.set_xticks(x, groups)
ax.set_ylim(0, 1.15)
ax.set_xlabel("model")
ax.set_ylabel("score (fraction)")
ax.set_title("Exact match (in-distribution vs unseen templates) and general accuracy")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_metrics_bars.png", dpi=150)
plt.show()
""")

code(r"""
# 3.4 Where the tuned models still fail: wrong outputs on test_ood (falls back to test_id).
for m in ("full", "lora"):
    print("=" * 100, f"\n{m.upper()}  test_id EM={results[m]['test_id']['exact_match']:.3f}  "
          f"test_ood EM={results[m]['test_ood']['exact_match']:.3f}  "
          f"gap={results[m]['test_id']['exact_match'] - results[m]['test_ood']['exact_match']:+.3f}")
    for split, exs in (("test_ood", test_ood), ("test_id", test_id)):
        fails = [(i, r) for i, r in enumerate(RAW[m][split]) if r["exact_match"] == 0]
        print(f"  {split}: {len(fails)} failures")
        for i, r in fails[:5]:
            ex = exs[i]
            pred = first_json_block(r["output"]) or {}
            wrong = {k: (pred.get(k), ex["gold"][k]) for k in KEYS if not field_correct(pred, ex["gold"], k)}
            print(f"   [{split}[{i}] {ex['template']}] label={r['label']}\n     text: {ex['text']}\n"
                  f"     out:  {r['output']!r}\n     wrong (pred, gold): {wrong}")

print("\ngeneral_acc  base={:.3f}  full={:.3f}  lora={:.3f}".format(
    results["baseline"]["general_acc"], results["full"]["general_acc"], results["lora"]["general_acc"]))
for i, g in enumerate(general):
    outs = {m: RAW[m]["general"][i] for m in ("base", "full", "lora")}
    if len({o["pass"] for o in outs.values()}) > 1:   # questions where the models disagree
        print(f"  {g['question']} (gold {g['answer']}): " +
              " | ".join(f"{m}: {o['output']!r}" for m, o in outs.items()))
""")

# --------------------------------------------------------------------------- Part 4
md("## Part 4. Cost and trade-offs")

code(r"""
res_df = pd.DataFrame({"FFT": results["full"]["resources"], "LoRA": results["lora"]["resources"]}).T
res_df["peak / predicted"] = res_df["peak_gpu_gb"] / res_df["predicted_gb"]
res_df["trainable %"] = 100 * res_df["trainable_params"] / res_df["total_params"]
# What the 16-bytes/param prediction leaves out: activations, and above all the logits.
# The final layer produces one score per vocabulary entry for every token in the micro-batch.
def n_tokens(e):
    c = to_conversational(e)
    text = tok.apply_chat_template(c["prompt"] + c["completion"], tokenize=False)
    return len(tok(text, add_special_tokens=False)["input_ids"])


seq_lens = [n_tokens(e) for e in train[:200]]
max_len_seen = max(seq_lens)
logits_gb = PER_DEVICE_BATCH * max_len_seen * len(tok) * 4 / 1e9
print(f"vocab size {len(tok)}, longest train sequence ~{max_len_seen} tokens (mean {np.mean(seq_lens):.0f})")
print(f"fp32 logits for one micro-batch of {PER_DEVICE_BATCH}: ~{logits_gb:.2f} GB, "
      f"and their gradient plus the softmax buffers roughly double or triple that")
res_df
""")

code(r"""
# Back-of-envelope numbers for W8 (7B model on one 24 GB GPU), computed rather than typed.
P7 = 7e9
seven_b = {
    "FFT fp32 (16 B/param)": 16 * P7 / 1e9,
    "LoRA, fp32 base (4 B/param)": 4 * P7 / 1e9,
    "LoRA, bf16 base (2 B/param)": 2 * P7 / 1e9,
    "QLoRA, 4-bit base (0.5 B/param)": 0.5 * P7 / 1e9,
}
# Adapter cost scales with the share of trainable params seen here.
lora_frac = results["lora"]["resources"]["trainable_params"] / (
    results["lora"]["resources"]["total_params"] - results["lora"]["resources"]["trainable_params"])
adapter_gb = 16 * lora_frac * P7 / 1e9
for k, v in seven_b.items():
    print(f"{k:34s} {v:7.1f} GB  {'fits' if v < 24 else 'does NOT fit'} in 24 GB (weights/states only)")
print(f"adapter (+grads+Adam) at the same r: ~{lora_frac * P7 / 1e6:.0f}M params -> ~{adapter_gb:.2f} GB")
""")

# --------------------------------------------------------------------------- written
md(r"""
## Written answers W1 to W8

Write each answer in **your own words** using **your own numbers** (the cells above print every number
you need). Put the same text in a markdown cell next to the code it refers to, and here for results.json.
Word limits: W1, W2, W5, W6, W7, W8 ≤ 150 words; W3 ≤ 120 words.
""")

code(r"""
written = {
    "w1_task": "TODO",
    "w2_splits": "TODO",
    "w3_loss_mask": "TODO",
    "w4_hp_table": [],          # filled in the next cell
    "w5_hp_experiment": "TODO",
    "w6_comparison": "TODO",
    "w7_failures": "TODO",
    "w8_resources": "TODO",
}
""")

code(r"""
# W4: names and values come from the config variables; you write controls / too_high / too_low,
# and back at least two rows with evidence from your own runs.
W4_VALUES = {
    "learning_rate": f"FFT {FFT_LR:g}, LoRA {LORA_LR:g}",
    "epochs": str(EPOCHS),
    "effective_batch": f"{EFFECTIVE_BATCH} ({PER_DEVICE_BATCH} per device x {GRAD_ACCUM} accumulation)",
    "lr_schedule_and_warmup": "cosine, 5% warmup",
    "max_length": str(MAX_LENGTH),
    "lora_r": str(LORA_R),
    "lora_alpha": str(LORA_ALPHA),
    "lora_dropout": str(LORA_DROPOUT),
    "lora_target_modules": LORA_TARGETS,
}
W4_TEXT = {   # name: (controls, too_high, too_low)
    "learning_rate": ("TODO", "TODO", "TODO"),
    "epochs": ("TODO", "TODO", "TODO"),
    "effective_batch": ("TODO", "TODO", "TODO"),
    "lr_schedule_and_warmup": ("TODO", "TODO", "TODO"),
    "max_length": ("TODO", "TODO", "TODO"),
    "lora_r": ("TODO", "TODO", "TODO"),
    "lora_alpha": ("TODO", "TODO", "TODO"),
    "lora_dropout": ("TODO", "TODO", "TODO"),
    "lora_target_modules": ("TODO", "TODO", "TODO"),
}
written["w4_hp_table"] = [{"name": n, "value": W4_VALUES[n], "controls": c, "too_high": hi, "too_low": lo}
                          for n, (c, hi, lo) in W4_TEXT.items()]
results["written"] = written
results["hp_experiment"]["hypothesis"] = HP_HYPOTHESIS
save_results()
pd.DataFrame(written["w4_hp_table"])
""")

# --------------------------------------------------------------------------- DPO
md(r"""
## Optional bonus: DPO (up to +10)

600 train / 100 test preference pairs from new T1 to T4 examples. `chosen` = gold JSON only.
`rejected` = for half the pairs the correct JSON wrapped in chatter and a code fence, for the other half a
valid JSON with two fields corrupted. LoRA on the base model, 1 epoch, lr 5e-5, β = 0.1 and β = 0.5.
""")

code(r"""
RUN_DPO_BONUS = True

PRE = ["Sure! Here are the order details:", "Of course, here is the extracted JSON:",
       "Happy to help. The order details are below.", "Here you go:"]
POST = ["Let me know if you need anything else!", "Hope this helps.",
        "Feel free to ask if something looks off.", "I extracted all six fields."]


def corrupt_two_fields(rng, gold):
    bad = dict(gold)
    for k in rng.sample(KEYS, 2):
        while bad[k] == gold[k]:
            if k == "order_id":
                bad[k] = str(rng.randint(1000, 9999))
            elif k == "quantity":
                bad[k] = rng.randint(1, 9)
            elif k == "item":
                bad[k] = rng.choice(ITEMS)
            elif k == "customer":
                bad[k] = rng.choice(NAMES)
            elif k == "city":
                bad[k] = rng.choice(CITIES)
            else:
                bad[k] = f"{rng.randint(1, 28)} {rng.choice(MONTHS)}"
    return bad


def make_pairs(rng, examples):
    pairs = []
    for i, ex in enumerate(examples):
        gold_s = json.dumps(ex["gold"])
        if i % 2 == 0:   # format-wrong: right content, wrapped in chatter and a code fence
            rejected = f"{rng.choice(PRE)}\n```json\n{gold_s}\n```\n{rng.choice(POST)}"
        else:            # content-wrong: valid JSON, two fields changed
            rejected = json.dumps(corrupt_two_fields(rng, ex["gold"]))
        pairs.append({"prompt": [{"role": "user", "content": PROMPT.format(text=ex["text"])}],
                      "chosen": [{"role": "assistant", "content": gold_s}],
                      "rejected": [{"role": "assistant", "content": rejected}],
                      "kind": "format" if i % 2 == 0 else "content"})
    return pairs


used = train_texts | val_texts | test_id_texts | test_ood_texts
pref_train_ex = make_split(random.Random(seed + 7), 600, ID_TEMPLATES, used)
pref_test_ex = make_split(random.Random(seed + 8), 100, ID_TEMPLATES, used | {e["text"] for e in pref_train_ex})
pref_train = make_pairs(random.Random(seed + 9), pref_train_ex)
pref_test = make_pairs(random.Random(seed + 10), pref_test_ex)
print(len(pref_train), len(pref_test), Counter(p["kind"] for p in pref_train))
print(pref_train[0]["rejected"][0]["content"], "\n---\n", pref_train[1]["rejected"][0]["content"])
""", pure=True)

code(r"""
if RUN_DPO_BONUS:
    from trl import DPOConfig, DPOTrainer

    pref_train_ds = Dataset.from_list([{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in pref_train])
    pref_test_ds = Dataset.from_list([{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in pref_test])

    def run_dpo(beta):
        model = load_model()                      # fresh base model for each beta
        lcfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                          target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        kw = dict(output_dir=f"{OUT}/dpo_beta{beta}", beta=beta, learning_rate=5e-5, num_train_epochs=1,
                  per_device_train_batch_size=4, gradient_accumulation_steps=4, per_device_eval_batch_size=8,
                  lr_scheduler_type="cosine", warmup_steps=2, logging_steps=10, save_strategy="no",
                  eval_strategy="no", report_to="none", seed=seed, fp16=False, bf16=False,
                  gradient_checkpointing=False, max_length=MAX_LENGTH)
        tok.padding_side = "right"
        # No ref_model: with a PEFT adapter, the reference is the same base with the adapter disabled.
        trainer = DPOTrainer(model=model, args=DPOConfig(**filtered_kwargs(DPOConfig, kw)),
                             train_dataset=pref_train_ds, processing_class=tok, peft_config=lcfg)
        trainer.train()
        ev = trainer.evaluate(eval_dataset=pref_test_ds)
        acc_key = next(k for k in ev if "rewards" in k and "accurac" in k)
        metrics, _ = evaluate_all(trainer.model, ("test_id", "general"))
        out = {"pref_accuracy": float(ev[acc_key]), "strict_valid": metrics["test_id"]["strict_valid"],
               "exact_match": metrics["test_id"]["exact_match"], "general_acc": metrics["general_acc"]}
        print(f"beta={beta}: {out}   (all eval keys: {sorted(ev)})")
        del trainer, model
        free_gpu()
        return out

    results["bonus_dpo"] = {"beta_0.1": run_dpo(0.1), "beta_0.5": run_dpo(0.5),
                            "interpretation": "TODO: at most 5 sentences, cite your numbers (B3)."}
    save_results()
    display(pd.DataFrame({k: v for k, v in results["bonus_dpo"].items() if k.startswith("beta")}).T)
""")

# --------------------------------------------------------------------------- Part 5
md("## Part 5. Final checks on results.json")

code(r"""
with open(RESULTS_PATH) as f:
    R = json.load(f)

problems = []
for k in ("student_id", "seed", "env", "data", "baseline", "full", "lora", "hp_experiment", "side_by_side", "written"):
    if k not in R:
        problems.append(f"missing top-level key {k}")
if R["data"] != {"train": 1000, "val": 100, "test_id": 200, "test_ood": 100, "general": 30, "leakage_overlap": 0}:
    problems.append(f"data block wrong: {R['data']}")
for m in ("baseline", "full", "lora"):
    for split in ("test_id", "test_ood"):
        for metric, v in R[m][split].items():
            if not 0 <= v <= 1:
                problems.append(f"{m}.{split}.{metric} out of range")
if len(R["side_by_side"]) != 7:
    problems.append("side_by_side must have 7 entries")
for e in R["side_by_side"]:
    allowed = GENERAL_LABELS if e["id"].startswith("general") else LABELS
    for m, lab in e["labels"].items():
        if lab not in allowed:
            problems.append(f"bad label {lab} for {e['id']}/{m}")
if len(R["written"]["w4_hp_table"]) != 9:
    problems.append("w4_hp_table must have 9 rows")
if len(R["hp_experiment"]["runs"]) != 3 or R["hp_experiment"]["runs"][1]["value"] != LORA_LR:
    problems.append("hp_experiment must have 3 runs with the main LoRA value in the middle")
if "TODO" in json.dumps(R):
    problems.append("some written text still says TODO")
for m in ("full", "lora"):
    h = R[m]["loss_history"]
    if not h or h[-1][1] >= h[0][1]:
        problems.append(f"{m} training loss did not go down")
    if any(v is None for v in R[m]["resources"].values()):
        problems.append(f"{m} resources incomplete")

print("\n".join(problems) if problems else "results.json looks complete.")
print("Submit:", RESULTS_PATH, "and this notebook (with outputs) renamed to", f"{STUDENT_ID}_notebook.ipynb")
""")

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"

out = Path(__file__).with_name("fft_lora_takehome.ipynb")
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out} with {len(cells)} cells")
