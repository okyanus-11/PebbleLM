<div align="center">

<img src="https://img.shields.io/badge/PEBBLELM-1.0.0-8B9CF6?style=for-the-badge&labelColor=171923" alt="PebbleLM 1.0.0">

# 🪨 PebbleLM

### A local-first AI assistant and experimental language-model lab.

**Private by design. CPU-friendly. Built to be explored.**

<p>
  <a href="https://huggingface.co/okyanus-11/PebbleLM"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fokyanus-11%2FPebbleLM&query=downloads&label=Hugging%20Face%20downloads&color=yellow&style=for-the-badge" alt="4,140+ Hugging Face downloads"></a>
  <a href="https://github.com/okyanus-11/PebbleLM/stargazers"><img src="https://img.shields.io/github/stars/okyanus-11/PebbleLM?style=for-the-badge&logo=github&label=GitHub%20stars&color=242938" alt="GitHub stars"></a>
  <a href="https://github.com/okyanus-11/PebbleLM/releases"><img src="https://img.shields.io/github/v/release/okyanus-11/PebbleLM?style=for-the-badge&label=release&color=8B9CF6" alt="Latest release"></a>
  <a href="https://github.com/okyanus-11/PebbleLM/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f?style=for-the-badge" alt="MIT license"></a>
</p>

<p>
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-what-pebble-can-do">Features</a> ·
  <a href="#-available-gguf-quantizations">Quantizations</a> ·
  <a href="#-benchmarks">Benchmarks</a> ·
  <a href="#-architecture">Architecture</a>
</p>

[🤗 Model on Hugging Face](https://huggingface.co/okyanus-11/PebbleLM) ·
[🧪 Quantization showcase](https://huggingface.co/spaces/okyanus-11/PebbleLM-Showcase) ·
[📊 Evaluation dataset](https://huggingface.co/datasets/okyanus-11/PebbleLM-Eval)

</div>

---

> **10,000+ Hugging Face downloads.** Thank you to everyone who has tried PebbleLM, tested a quantization, opened an issue, or helped the project improve. 🪨

## ✨ At a glance

<table>
<tr>
<td width="50%" valign="top">

### 💬 Local assistant
Chat with Pebble on your own machine. Once the model is downloaded, inference works offline.

</td>
<td width="50%" valign="top">

### 🔒 Local knowledge
Optional memory and document retrieval backed by a local SQLite database.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### ⚙️ Six GGUF variants
Choose from Q3_K_M through Q8_0 to balance disk use and quantization precision.

</td>
<td width="50%" valign="top">

### 🧪 Model laboratory
Explore corpus preparation, a NumPy Transformer, training experiments, evaluation, and benchmarks.

</td>
</tr>
</table>

## 🚀 Quick start

```bash
git clone https://github.com/okyanus-11/PebbleLM.git
cd PebbleLM
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[runtime]"
python -m pebble download-base
python -m pebble chat-base
```

<sub>Windows users: create the environment with <code>python -m venv .venv</code> and activate it with <code>.\\.venv\\Scripts\\Activate.ps1</code>.</sub>

**Requirements:** Python 3.10+, Windows/Linux/macOS, internet for the initial model download, and roughly 1 GB of free disk space for the default model.

## 🧭 Explore the project

| Want to… | Go here |
|---|---|
| Install and run Pebble | [Get started](#-get-started) |
| Compare model variants | [GGUF quantizations](#-available-gguf-quantizations) |
| Use Pebble's local memory | [Offline assistant](#-offline-assistant) |
| Train or experiment | [Model lab](#-the-model-lab) |
| Reproduce evaluation | [Benchmarks](#-benchmarks) |
| Understand the model's origin | [Ownership & transparency](#-model-ownership--transparency) |

---

## ✨ What Pebble can do

| | Feature | What it means |
|:--:|---|---|
| 💬 | **Offline chat** | Talk to Pebble locally, without sending prompts to a cloud API. |
| 🧠 | **Private memory** | Save facts and retrieve them later from a local SQLite database. |
| 📚 | **Document knowledge** | Index local text files and search their contents during chat. |
| ⚡ | **CPU-first inference** | Run the default quantized chat model on the CPU. |
| 🧪 | **Train and experiment** | Prepare corpora, train a tiny Transformer, evaluate checkpoints, and quantize weights. |
| 🎛️ | **Personal adapters** | Prepare instruction data and train a LoRA adapter on your own examples. |
| 📊 | **Benchmarks** | Measure generation speed and process memory instead of guessing. |

## 🚀 Get started

### 1. Requirements

- Windows, Linux, or macOS
- Python **3.10 or newer**
- Internet for the one-time model download
- Around **1 GB** of free disk space for the default model, plus room for the environment

### 2. Install

**Windows · PowerShell**

```powershell
git clone https://github.com/okyanus-11/PebbleLM.git
cd PebbleLM

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[runtime]"
```

**Linux / macOS**

```bash
git clone https://github.com/okyanus-11/PebbleLM.git
cd PebbleLM

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[runtime]"
```

### 3. Download Pebble 1.0

```bash
python -m pebble download-base
```

This downloads the default quantized chat weights once. The resulting local file is:

```text
models/pebble1.0.gguf
```

### Select another GGUF quantization

PebbleLM now publishes six interchangeable quantizations of the same Qwen2.5-1.5B-Instruct weights:

| Variant | File | Relative size |
|---|---|---|
| Q3_K_M | `quantizations/pebble1.0-Q3_K_M.gguf` | Smaller than Q4_K_S |
| Q4_K_S | `pebble1.0.gguf` | Existing default |
| Q5_K_S | `quantizations/pebble1.0-Q5_K_S.gguf` | Larger than Q4_K_S |
| Q5_K_M | `quantizations/pebble1.0-Q5_K_M.gguf` | Larger than Q4_K_S |
| Q6_K | `quantizations/pebble1.0-Q6_K.gguf` | Larger than Q4_K_S |
| Q8_0 | `quantizations/pebble1.0-Q8_0.gguf` | Larger than Q4_K_S |

Download a specific variant without installing the Hugging Face CLI. For example, to download Q6_K:

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id="okyanus-11/PebbleLM",
    filename="quantizations/pebble1.0-Q6_K.gguf",
    local_dir="models",
)
print(path)
PY
```

Then pass the downloaded path to the local chat command:

```bash
python -m pebble chat-base --model models/quantizations/pebble1.0-Q6_K.gguf
```

The five new files are quantizations of the upstream BF16 checkpoint, not separately trained or fine-tuned PebbleLM models. See the [model card](huggingface/README.md) and [quantization manifest](quantizations/README.md).

### Run any quantization with Ollama

You can import a published variant directly from Hugging Face:

```bash
ollama run hf.co/okyanus-11/PebbleLM:Q3_K_M
ollama run hf.co/okyanus-11/PebbleLM:Q4_K_S
ollama run hf.co/okyanus-11/PebbleLM:Q5_K_S
ollama run hf.co/okyanus-11/PebbleLM:Q5_K_M
ollama run hf.co/okyanus-11/PebbleLM:Q6_K
ollama run hf.co/okyanus-11/PebbleLM:Q8_0
```

The Hugging Face repository keeps Pebble's `system`, `template`, and `params` files under `ollama-config/` so they do not become extra layers in the direct Hub manifest. A bare `hf.co` import uses the GGUF's built-in chat template and Ollama defaults. Use `python scripts/create_ollama_profile.py --all` to create all six local Pebble profiles with the correct system prompt and sampling settings.

**Ollama download issue:** Some Ollama builds can report `http: no Location header in response` after the main model blob reaches 100%. This matches an upstream Ollama registry-download bug tracked in [ollama/ollama#20912](https://github.com/ollama/ollama/issues/20912), with a proposed fix in [ollama/ollama#20939](https://github.com/ollama/ollama/pull/20939). The error is in Ollama's handling of a direct HTTP 200 response, not proof that the Pebble file is corrupt.

For a reliable local import on an affected build, run the helper from the repository root:

```bash
python -m pip install -U huggingface_hub
python scripts/create_ollama_profile.py --all
ollama run pebble-q8
```

The helper supports all six variants. With `--all`, it reuses verified Ollama cache blobs when available, downloads missing GGUFs through Hugging Face Hub, verifies every SHA-256 against the release manifest, and creates all six local Ollama profiles. See [the quantization manifest](quantizations/README.md) and [Ollama instructions](OLLAMA.md).

#### Manual local GGUF import

If the direct Hugging Face pull still fails, use a GGUF file that is already downloaded locally. Create an Ollama Modelfile that points directly to it:

```bash
cat > Modelfile <<'EOF'
FROM /absolute/path/to/model.gguf
EOF

ollama create my-local-model -f Modelfile
ollama run my-local-model
```

Replace the example path with the actual GGUF path and choose a local model name. This bypasses Ollama's remote Hugging Face download/redirect path; it does not repair the remote downloader itself. Keep the original GGUF file in place while using the local Ollama model.


### 4. Start chatting

```bash
python -m pebble chat-base
```

Pebble starts with a **4,096-token context window** by default. The runtime automatically removes the oldest conversation turns when space is needed, while keeping the system instructions and your latest message. Check usage inside chat with `/context`.

To adjust the trade-off between conversation length and memory use:

```powershell
python -m pebble chat-base --context 2048
python -m pebble chat-base --context 8192 --max-new-tokens 256
```

A larger context can use more RAM (especially for the KV cache). The `/context` figure is an estimate because the model adds chat-template tokens internally.

That's it. Once the model is downloaded, chat runs locally and does not need an internet connection. 🪨

---

## 🪨 Training the first real Pebble model

The original `pebble1.0.gguf` release is a renamed Qwen2.5-1.5B-Instruct quantization. It is a useful starter runtime, **not a Pebble-trained checkpoint**.

The next model is **Pebble 0.5B**, a project-specific QLoRA/LoRA fine-tune of Qwen2.5-0.5B-Instruct. The base model is Apache-2.0; training conversations come from the MIT-licensed UltraChat 200k dataset, using its separate `train_sft` and `test_sft` splits. Twelve Pebble identity and behavior examples are added to training. The repository's 20 evaluation prompts remain separate and are not used for training.

Install the fine-tuning dependencies (Python 3.10–3.12 is recommended):

```bash
python -m pip install -e ".[finetune]"
```

On supported NVIDIA CUDA systems, training uses 4-bit NF4 QLoRA. On CPU, it falls back to float32 LoRA and is substantially slower. The default settings are modest for a 4 GB GPU:

```bash
python -m pebble train-pebble --device auto
```

If memory is tight:

```bash
python -m pebble train-pebble --max-train-samples 1000 --max-eval-samples 96 --max-length 384 --epochs 1
```

After training, inspect `models/pebble-0.5b-lora/pebble_training.json`, compare generations and held-out loss against the untouched base, then merge:

```bash
python -m pebble merge-pebble
```

The merged Transformers checkpoint is saved in `models/pebble-0.5b-merged`. GGUF conversion and publication are separate release steps. Do not describe a new checkpoint as trained or publish it until training, evaluation, and conversion have actually completed.

See [the full training and release guide](docs/PEBBLE_MODEL_TRAINING.md).

## 💬 Offline assistant

Pebble includes a multi-turn terminal chat with a local knowledge store.

### Chat commands

Run these **inside the Pebble chat**, not in PowerShell:

| Command | Action |
|---|---|
| `/help` | Show available commands |
| `/remember <fact>` | Save a personal memory |
| `/recall <query>` | Search saved memories and indexed documents |
| `/learn <path>` | Index a text file or folder |
| `/forget <id>` | Delete a saved memory by its ID |
| `/knowledge` | Show memory and document-index counts |
| `/save [file]` | Save the conversation as JSON |
| `/load <file>` | Restore a saved conversation |
| `/reset` | Clear the current conversation |
| `/exit` | Quit Pebble |

### Example

```text
You: /remember My favourite programming language is Python.
Pebble: Saved local memory #1.

You: /recall programming language
Pebble: ...your saved memory...

You: /learn ./notes
Pebble: Indexed local files into searchable chunks.
```

Memory and document indexes are stored locally in:

```text
data/pebble-knowledge.sqlite3
```

This is **retrieval**, not model training. Your local database is not uploaded by PebbleLM.

---

## 🧪 The model lab

PebbleLM also contains a separate, educational language-model implementation built with NumPy. It is designed for experimentation: prepare data, train models, inspect metrics, and compare checkpoints.

### The pipeline

```text
Raw text
   │
   ▼
Prepare corpus ──► Train Transformer ──► Checkpoint
                                             │
                         ┌───────────────────┤
                         ▼                   ▼
                      Evaluate             Quantize
                         │                   │
                         └─────────┬─────────┘
                                   ▼
                              Benchmark
```

### Prepare a corpus

Pebble can combine a text file or recursively read a folder of supported text files.

```powershell
python -m pebble prepare-corpus --input data/raw --output data/combined.txt
```

Supported extensions: `.txt`, `.md`, `.rst`, `.text`, and `.log`. Empty files and exact duplicates are skipped.

### Train the NumPy Transformer

```powershell
python -m pebble train-transformer --data data/combined.txt --output models/pebble-transformer-full.npz --steps 1000 --sequence-length 64 --batch-size 1
```

Training supports configurable model dimensions, Adam optimization, gradient clipping, periodic checkpoints, and resuming after interruption.

For example, a larger experiment:

```powershell
python -m pebble train-transformer --data data/combined.txt --output models/pebble-transformer-full.npz --steps 1000 --d-model 128 --n-heads 4 --n-layers 4 --d-ff 512
```

The defaults are intentionally tiny. Larger settings need more memory and compute.

### Evaluate a checkpoint

Use a **separate held-out dataset** that was not used for training:

```powershell
python -m pebble evaluate --model models/pebble-transformer-full.npz --data data/heldout
```

Evaluation reports cross-entropy, perplexity, and bits per token. These measure next-byte prediction; they do not directly measure conversational ability.

### Quantize and generate

```powershell
python -m pebble quantize --model models/pebble-transformer-full.npz --output models/pebble-transformer-int8.npz

python -m pebble generate --model models/pebble-transformer-int8.npz --prompt "Hello" --max-new-tokens 100
```

The INT8 checkpoint reduces stored weight size. The current NumPy runtime dequantizes matrices for computation, so this does **not** guarantee lower total RAM use or faster inference.

---

## 🎛️ Train a personal adapter

You can prepare your own conversation examples and train a LoRA adapter for the default chat model.

1. Save conversations with `/save`.
2. Review and curate the examples. Only use data you have permission to use.
3. Prepare instruction data:

   ```powershell
   python -m pebble prepare-instructions --input data/chat-history.json --output data/instructions.jsonl
   ```

4. Install the optional training dependencies:

   ```powershell
   python -m pip install -e ".[finetune]"
   ```

5. Train an adapter:

   ```powershell
   python -m pebble train-adapter --data data/instructions.jsonl --output models/pebble-adapter --epochs 1
   ```

6. Chat with it:

   ```powershell
   python -m pebble chat-adapter --adapter models/pebble-adapter
   ```

**Hardware note:** adapter training and adapter chat use a separate full-precision base-model workflow. They can require substantially more RAM and run much more slowly than the quantized GGUF chat mode.

---

## 📈 Benchmarks

Benchmark the default local chat model:

```powershell
python -m pebble benchmark-base --tokens 64
```

Benchmark the native NumPy Transformer:

```powershell
python -m pebble benchmark --model models/pebble-transformer-full.npz --prompt "Hello" --tokens 64
```

Reports include generation speed and process-memory measurements where supported. Model file size, resident memory, and private bytes are different measurements.

---



### External evaluation: WeightForge

PebbleLM's first external ARC-Challenge evaluation completed on December 21, 2026.

| Benchmark | Accuracy | Samples | Settings fingerprint |
|---|---:|---:|---|
| ARC-Challenge | **44.5%** | 1,172 | `1e30d145c9f14e1c` |

- **Evaluation platform:** WeightForge
- **Hardware:** NVIDIA RTX PRO 4000 Blackwell
- **Reasoning control:** None
- **Full report:** [View the WeightForge evaluation](https://weightforge.ai/r/j5k-esygwxuiWzaojIoCcQ)

This is an initial external result, not a comparison against the upstream Qwen2.5-1.5B-Instruct model. A controlled base-model comparison is pending. See [BENCHMARKS.md](BENCHMARKS.md) for details and planned evaluations.

## 🧱 Architecture

The native research model is a decoder-only Transformer implemented in NumPy.

- 259-token UTF-8 byte vocabulary (256 byte values plus BOS, EOS, and PAD)
- RMSNorm and causal multi-head self-attention
- GELU feed-forward blocks
- Manual reverse-mode differentiation and Adam
- Global gradient clipping and resumable optimizer state
- Deterministic corpus loading and held-out evaluation
- Incremental per-layer key/value caching
- Top-k, top-p, and repetition-penalty sampling
- Symmetric per-output-channel INT8 checkpoint conversion

The repository also includes statistical and neural bigram baselines for comparing increasingly complex approaches.

---

## ⚖️ Model, ownership & transparency

**PebbleLM is the project. Pebble is its assistant identity.**

The original application code and project-specific additions are maintained by **Okyanus-11** ([GitHub](https://github.com/okyanus-11)). The default chat configuration is branded **Pebble 1.0**.

To be completely clear: the default chat model's underlying pretrained weights are third-party weights. They were **not** trained from scratch by this project. The Pebble 1.0 name is the local product/configuration label; it does not change the weights' authorship or license.

Required attribution, source details, and license information are documented in **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.

---

## ⚠️ Current limitations

- Pebble 1.0 is a compact assistant, not a frontier model. It can make mistakes.
- The default quantized model is approximately **940 MB on disk**; runtime memory use is higher and depends on context and environment.
- The native NumPy Transformer is a tiny research implementation, not the model powering the default offline chat.
- The tiny bundled corpus is only a pipeline fixture. It is not enough to train a useful language model.
- Good results from the native model require a larger, clean dataset, careful evaluation, and substantial training.
- INT8 currently compresses stored weights but does not guarantee faster inference.

## 🛠️ Development

Install development dependencies:

```powershell
python -m pip install -e ".[dev]"
```

Run the test suite:

```powershell
python -m pytest
```

Check the installed project:

```powershell
python -m pebble info
```

## 📄 License

The original PebbleLM project code is licensed under the **MIT License**. See [LICENSE](LICENSE). Third-party model weights have their own license and notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

<div align="center">

**Built with Python, NumPy, curiosity, and a lot of terminal time.**

[Repository](https://github.com/okyanus-11/PebbleLM) · [Report an issue](https://github.com/okyanus-11/PebbleLM/issues)

*PebbleLM 1.0.0 · Created and maintained by Okyanus-11*

</div>
