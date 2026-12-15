"""EOS stop-token resolution helper for vLLM and PyTorch rollouts."""
from __future__ import annotations

from pathlib import Path


def resolve_stop_token_ids(model_path_or_id: str, tokenizer, revision: str | None = None) -> list[int]:
    """Return full deduplicated EOS stop token IDs from generation config and tokenizer."""
    eos_list: list[int] = []
    try:
        from transformers import GenerationConfig

        rev = None if Path(model_path_or_id).exists() else revision
        gc = GenerationConfig.from_pretrained(model_path_or_id, revision=rev)
        raw = getattr(gc, "eos_token_id", None)
        if isinstance(raw, int):
            eos_list.append(int(raw))
        elif isinstance(raw, (list, tuple)):
            eos_list.extend(int(x) for x in raw if x is not None)
    except Exception:
        pass
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if tok_eos is not None:
        if isinstance(tok_eos, int):
            eos_list.append(int(tok_eos))
        elif isinstance(tok_eos, (list, tuple)):
            eos_list.extend(int(x) for x in tok_eos if x is not None)
    deduped = list(dict.fromkeys(eos_list))
    if not deduped:
        raise ValueError(f"could not resolve any EOS stop token IDs for {model_path_or_id!r}")
    return deduped
