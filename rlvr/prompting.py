"""DeepSeek-R1-Distill chat template rendering and token-level prefix verification.

Verifies at the exact token-ID level:
- Native chat template is used with ``system_prompt=None`` (or explicit if configured).
- Exactly one BOS token (no duplicate ``<｜begin▁of▁sentence｜>`` from ``add_special_tokens=True``).
- Exactly one ``<｜User｜>`` turn and one trailing ``<｜Assistant｜>`` turn.
- Exactly one trailing ``<think>\\n`` thinking prefix (never duplicated).
- Prompt length strictly ``<= max_prompt_tokens`` (never silently truncated).
"""
from __future__ import annotations

from dataclasses import dataclass

from rlvr._utils.models import resolve_stop_token_ids


@dataclass(frozen=True)
class RenderedPrompt:
    text: str
    token_ids: list[int]
    audit: dict


def build_user_message(problem: str, answer_format: str = "boxed") -> str:
    clean = problem.strip()
    if answer_format == "boxed":
        return f"{clean}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    raise ValueError(f"Unsupported answer_format: {answer_format!r}")


def render_and_verify_prompt(
    tokenizer,
    problem: str,
    *,
    use_native_chat_template: bool = True,
    system_prompt: str | None = None,
    enforce_thinking_prefix: bool = True,
    answer_format: str = "boxed",
    max_prompt_tokens: int = 4096,
) -> RenderedPrompt:
    if not use_native_chat_template:
        raise ValueError("E0-A requires use_native_chat_template=True")

    messages: list[dict[str, str]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": build_user_message(problem, answer_format=answer_format)})

    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    think_prefix_source = "native_chat_template"
    if enforce_thinking_prefix:
        if rendered.endswith("<think>\n"):
            think_prefix_source = "native_chat_template"
        elif rendered.endswith("<think>"):
            rendered = rendered + "\n"
            think_prefix_source = "appended_newline_after_native_think"
        else:
            rendered = rendered + "<think>\n"
            think_prefix_source = "appended_think_prefix"

    # CRITICAL: add_special_tokens=False prevents double BOS since chat_template already emits {{bos_token}}.
    ids = tokenizer(rendered, add_special_tokens=False).input_ids

    if len(ids) > max_prompt_tokens:
        raise ValueError(
            f"Prompt exceeds max_prompt_tokens={max_prompt_tokens} (got {len(ids)} tokens); "
            "refusing to silently truncate question."
        )

    bos_id = getattr(tokenizer, "bos_token_id", None)
    bos_count = ids.count(bos_id) if bos_id is not None else 0
    user_marker = "<｜User｜>"
    asst_marker = "<｜Assistant｜>"
    think_open = "<think>"
    think_close = "</think>"

    user_count = rendered.count(user_marker)
    asst_count = rendered.count(asst_marker)
    think_open_count = rendered.count(think_open)
    think_close_count = rendered.count(think_close)

    # Exact token-ID checks on special control tokens.
    user_ids = tokenizer(user_marker, add_special_tokens=False).input_ids
    asst_ids = tokenizer(asst_marker, add_special_tokens=False).input_ids
    think_open_ids = tokenizer(think_open, add_special_tokens=False).input_ids
    think_close_ids = tokenizer(think_close, add_special_tokens=False).input_ids

    user_tok_count = ids.count(user_ids[0]) if len(user_ids) == 1 else user_count
    asst_tok_count = ids.count(asst_ids[0]) if len(asst_ids) == 1 else asst_count
    think_open_tok_count = ids.count(think_open_ids[0]) if len(think_open_ids) == 1 else think_open_count
    think_close_tok_count = ids.count(think_close_ids[0]) if len(think_close_ids) == 1 else think_close_count

    # Token-level checks on trailing tokens
    tail_ids = ids[-4:]
    tail_decoded = [tokenizer.decode([t], skip_special_tokens=False) for t in tail_ids]

    if bos_id is not None and (ids[0] != bos_id or bos_count != 1):
        raise ValueError(
            f"BOS token verification failed: ids[0]={ids[0]}, bos_id={bos_id}, bos_count={bos_count}"
        )
    if user_count != 1 or asst_count != 1 or user_tok_count != 1 or asst_tok_count != 1:
        raise ValueError(
            f"Turn marker verification failed: str=({user_count}, {asst_count}), "
            f"tok=({user_tok_count}, {asst_tok_count})"
        )
    if enforce_thinking_prefix:
        if not rendered.endswith("<think>\n"):
            raise ValueError(f"Rendered prompt does not end with '<think>\\n': tail={rendered[-40:]!r}")
        if (
            think_open_count != 1
            or think_close_count != 0
            or think_open_tok_count != 1
            or think_close_tok_count != 0
        ):
            raise ValueError(
                f"Thinking prefix verification failed: str=({think_open_count}, {think_close_count}), "
                f"tok=({think_open_tok_count}, {think_close_tok_count})"
            )
        if len(think_open_ids) == 1 and (len(ids) < 2 or ids[-2] != think_open_ids[0]):
            raise ValueError(
                f"Expected trailing <think> token id {think_open_ids[0]} at ids[-2], got tail_ids={tail_ids}"
            )

    audit = {
        "prompt_tokens": len(ids),
        "bos_token_id": bos_id,
        "bos_count": bos_count,
        "user_marker_count": user_count,
        "user_token_id_count": user_tok_count,
        "user_token_ids": user_ids,
        "assistant_marker_count": asst_count,
        "assistant_token_id_count": asst_tok_count,
        "assistant_token_ids": asst_ids,
        "think_open_count": think_open_count,
        "think_open_token_id_count": think_open_tok_count,
        "think_close_count": think_close_count,
        "think_close_token_id_count": think_close_tok_count,
        "think_prefix_source": think_prefix_source,
        "think_open_token_ids": think_open_ids,
        "think_close_token_ids": think_close_ids,
        "tail_token_ids": tail_ids,
        "tail_tokens_decoded": tail_decoded,
    }
    return RenderedPrompt(text=rendered, token_ids=ids, audit=audit)


def resolve_e0a_stop_tokens(model_dir: str, tokenizer) -> list[int]:
    """Resolve full deduplicated EOS stop token IDs from generation_config + tokenizer."""
    return resolve_stop_token_ids(model_dir, tokenizer)
