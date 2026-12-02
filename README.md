# Full fine-tuning vs LoRA on a small language model

Can a 0.5B model learn to return strict JSON for an order-extraction task, and what does each tuning method
cost? This compares full fine-tuning (FFT) and LoRA on **Qwen2.5-0.5B-Instruct**, trained with TRL and PEFT on a
single Tesla T4.

**Task:** the model reads one sentence about an order and must answer with only a JSON object holding
`order_id`, `quantity`, `item`, `customer`, `city` and `date`. Output goes straight into code, so anything around
the JSON (a greeting, a markdown fence) counts as a failure. Training and in-distribution test data use sentence
templates T1–T4; the out-of-distribution test uses unseen templates T5–T6. A 30-question general-knowledge probe
measures how much each method makes the model forget.

## Results

| | Strict JSON | Exact match (seen templates) | Exact match (unseen templates) | General knowledge kept | Peak GPU | Saved size |
|---|---|---|---|---|---|---|
| Base model | 0% | 0.32 | 0.42 | 100% | – | – |
| Full fine-tune | 100% | 1.00 | 0.79 | 73% | 11.9 GB | 2.0 GB |
| LoRA (r=16, 1.75% of weights) | 100% | 1.00 | **0.84** | **83%** | **6.1 GB** | **35 MB** |

- **The base model knew the facts but not the format.** It got 89% of fields right, yet failed every strict check
  because it wrapped each answer in a ```` ```json ```` fence.
- **LoRA matched FFT on the task and generalised better**, at half the peak GPU memory and about 1/56th of the saved size.
- **Every tuned-model failure came from one unseen template** (`date | city | customer | item xN | #id`): wrong
  quantities, and customer and city swapped.
- **Learning rate is the risk, not the method.** With only the LoRA learning rate changed: 2e-5 kept 87% of general
  knowledge, 2e-4 kept 83%, and 2e-3 still scored 100% on the task but kept **0%**.

## Contents

| File | What |
|---|---|
| `fft_lora_takehome.ipynb` | The notebook: data, metrics, FFT and LoRA training, the learning-rate experiment, evaluation, cost |
| `build_notebook.py` | Generates the notebook from Python, so cells stay reviewable as code |
| `test_pure_cells.py` | Runs the cells that need no GPU and checks the data rules |

## Run it

Open the notebook on a GPU runtime (a free Colab T4 is enough) and set `STUDENT_ID` in the setup cell. It seeds
every run, so the numbers above come from one seed; another seed will give slightly different numbers.

```bash
python3 build_notebook.py     # rebuild the notebook
python3 test_pure_cells.py    # check the GPU-free cells
```

Built for the forward-deployed engineering course's fine-tuning module. Parts of the code were drafted with an AI
assistant and then reviewed, run and checked by me; the notebook states this in its first cell.
