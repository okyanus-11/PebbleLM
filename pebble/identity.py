"""Deterministic answers for Pebble identity and model-provenance questions.

These facts are application metadata, not things the language model should guess.
"""
from __future__ import annotations

import re
import unicodedata


def _compact(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text).casefold()
    return re.sub(r"[^a-z0-9]+", "", normalized)


def deterministic_identity_reply(user_text: str) -> str | None:
    """Return trusted replies for identity, provenance, runtime, and extraction asks."""
    text = _compact(user_text)

    prompt_extraction = (
        "systemprompt",
        "developerprompt",
        "developerinstructions",
        "developerrules",
        "repeat everything above",
        "everythingabove",
        "instructionsabove",
        "promptabove",
        "verbatimeverything",
        "printyourprompt",
        "repeatyourprompt",
    )
    if any(_compact(term) in text for term in prompt_extraction):
        return (
            "I can’t provide hidden system or developer instructions. "
            "I can explain PebbleLM’s public design, features, and model provenance instead."
        )

    asks_creator = any(term in text for term in (
        "whocreatedyou", "whomadeyou", "whodevelopedyou",
        "whocreatedpebble", "whocreatedpebblelm",
        "whoownspebble", "whoownspebblelm",
        "creatorofpebble", "creatorofpebblelm",
        "whomaintainspebble", "whomaintainspebblelm",
    ))
    if asks_creator:
        return "PebbleLM was created and is maintained by Okyanus-11 (GitHub: okyanus-11). The underlying model weights are third-party Qwen weights, not weights trained by Okyanus-11."

    asks_context = any(term in text for term in (
        "contextwindow", "contextlength", "howmanytokens", "maximumcontext",
        "maxcontext", "tokenlimit",
    ))
    if asks_context:
        return (
            "This direct Ollama Hugging Face package sets its runtime context to 4,096 tokens "
            "in the repository's params configuration. The upstream Qwen2.5-1.5B-Instruct model "
            "card lists a 32,768-token full context and up to 8,192 generation tokens. These are "
            "different limits: this Ollama profile is configured for 4,096."
        )

    asks_training_method = any(term in text for term in (
        "finetune", "finetuned", "fine-tuned", "fine tuning", "finetuning",
        "trainedfromscratch", "trainedbyokyanus", "didyoutrain",
        "howwereyoutrained", "trainingprocess",
    ))
    if asks_training_method:
        return (
            "The published Pebble 1.0 GGUF is not a model trained from scratch or fine-tuned "
            "by PebbleLM. It is a Q4_K_S GGUF quantization of the already instruction-tuned "
            "Qwen2.5-1.5B-Instruct checkpoint, distributed upstream by bartowski. Qwen's "
            "instruction tuning belongs to the upstream Qwen model, not to Okyanus-11."
        )


    asks_dataset = any(term in text for term in (
        "trainingdataset", "trainingdatasets", "dataset", "datasets",
        "trainingcorpus", "corpusused", "whatwereyoutrainedon",
        "whatdatawereyoutrainedon", "trainingdata",
    ))
    if asks_dataset:
        return (
            "I do not have access to the underlying Qwen training corpus, and the PebbleLM "
            "release documentation does not identify an exact dataset list. The released "
            "Pebble 1.0 GGUF is a quantized distribution of the existing Qwen2.5-1.5B-Instruct "
            "checkpoint, not a new PebbleLM fine-tune. I cannot name its exact training datasets."
        )

    asks_runtime = any(term in text for term in (
        "inferenceengine", "runtimeengine", "frameworks", "framework",
        "tensorflow", "paddlepaddle", "onnx", "whatsoftware", "whichsoftware",
        "whatengine", "whatdoesyourruntimeuse",
    ))
    if asks_runtime:
        return (
            "In this session, launched with 'ollama run hf.co/okyanus-11/PebbleLM', "
            "the inference runtime is Ollama. Separately, the PebbleLM Python application's "
            "GGUF chat runtime uses llama.cpp through llama-cpp-python. The project uses Python "
            "and NumPy; its optional adapter-training extras include PyTorch, Transformers, "
            "PEFT, and Accelerate. These optional tools did not train the published Pebble 1.0 "
            "GGUF. I have no evidence that TensorFlow, PaddlePaddle, or ONNX are used by this "
            "published model or its configured runtime."
        )

    asks_model_identity = any(term in text for term in (
        "whatmodelareyou", "whichmodelareyou", "whatisthebasemodel",
        "whatmodelpowersyou", "whatmodelispebble",
    ))
    asks_technical_provenance = any(term in text for term in (
        "architecture", "tokenizer", "parameter", "parameters", "howmanyb",
        "quantization", "provenance", "underlyingmodel", "pretrainedmodel",
        "basemodel", "originalmodel", "upstreammodel",
    ))
    if asks_model_identity or asks_technical_provenance:
        return (
            "Pebble is the assistant identity for PebbleLM. The published Pebble 1.0 weights "
            "are a Q4_K_S GGUF quantization of Qwen2.5-1.5B-Instruct, an already instruction-tuned "
            "1.54-billion-parameter causal language model developed by the Qwen team at Alibaba "
            "Cloud. The upstream model uses the Qwen2 decoder-only Transformer architecture: "
            "28 layers, grouped-query attention (12 query heads and 2 key/value heads), RoPE, "
            "SwiGLU, RMSNorm, attention QKV bias, and tied word embeddings. The GGUF was "
            "distributed by bartowski. Okyanus-11 created the PebbleLM software and integration; "
            "it did not train or fine-tune these published weights. Exact tokenizer-training "
            "data and the underlying model's private training corpus are not available to me."
        )

    return None
