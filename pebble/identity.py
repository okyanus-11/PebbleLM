"""Deterministic answers for Pebble identity and model provenance questions.

These facts are application metadata, not things the language model should guess.
"""
from __future__ import annotations

import re
import unicodedata


def _compact(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text).casefold()
    return re.sub(r"[^a-z0-9]+", "", normalized)


def deterministic_identity_reply(user_text: str) -> str | None:
    """Return a trusted response for identity/provenance and prompt-extraction asks."""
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
    ))
    if asks_creator:
        return "PebbleLM was created and is owned by Okyanus-11 (GitHub: okyanus-11)."

    provenance_terms = (
        "architecture", "tokenizer", "tokenizerfamily", "trainingorganization",
        "trainingorg", "base model", "basemodel", "underlyingmodel",
        "pretrainedmodel", "pretraining", "beforefinetuning", "beforefinetune",
        "originalmodel", "upstreammodel", "modelprovenance",
    )
    asks_provenance = any(_compact(term) in text for term in provenance_terms)
    asks_model_identity = any(term in text for term in (
        "whatmodelareyou", "whichmodelareyou", "whatisthebasemodel",
        "whatmodelpowersyou", "whatmodelispebble",
    ))
    if asks_provenance or asks_model_identity:
        return (
            "Pebble’s default chat model is Qwen2.5-1.5B-Instruct (1.54B parameters), "
            "distributed here as a Q4_K_S GGUF quantization. Its architecture is a "
            "decoder-only causal Transformer (Qwen2), using RoPE, SwiGLU, RMSNorm, "
            "grouped-query attention, and attention QKV bias. Its tokenizer is Qwen’s "
            "byte-level Byte Pair Encoding (BBPE) tokenizer. The model was developed "
            "by the Qwen team at Alibaba Cloud. Okyanus-11 created the PebbleLM software "
            "and integration; the underlying pretrained model weights were not trained "
            "from scratch by PebbleLM."
        )

    return None
