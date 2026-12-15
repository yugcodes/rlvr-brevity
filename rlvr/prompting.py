"""Model-family chat template rendering, token-level prefix verification, and mode-aware think/answer accounting.

Supports explicit ``prompt_family`` values:
- ``"deepseek_r1"``: Native DeepSeek-R1-Distill chat template with exact BOS (``151646``),
  ``<｜User｜>``, ``<｜Assistant｜>``, and trailing ``<think>\\n`` (``151648``); stop ``[151643]``.
- ``"qwen3_thinking"``: Native Qwen3 chat template with ``enable_thinking=True``,
  ``bos_token_id is None``, exact ``<|im_start|>user\\n`` and ``<|im_start|>assistant\\n``
  (``151644`` count==2, ``151645`` count==1), NO ``<think>``/``</think>`` in prompt
  (``151667`` count==0, ``151668`` count==0); stop ``[151645, 151643]``.
- ``"qwen3_nonthinking"``: Native Qwen3 chat template with ``enable_thinking=False``,
  ``bos_token_id is None``, exact ``<|im_start|>user\\n`` and ``<|im_start|>assistant\\n``,
  trailing ``<think>\\n\\n</think>\\n\\n`` (exact ``151667`` count==1 and ``151668`` count==1
  with ``151667`` before ``151668``); stop ``[151645, 151643]``.
"""
from __future__ import annotations

from dataclasses import dataclass

from rlvr._utils.models import resolve_stop_token_ids

SUPPORTED_PROMPT_FAMILIES = ("deepseek_r1", "qwen3_thinking", "qwen3_nonthinking")

EXPECTED_STOP_TOKEN_IDS: dict[str, list[int]] = {
    "deepseek_r1": [151643],
    "qwen3_thinking": [151645, 151643],
    "qwen3_nonthinking": [151645, 151643],
}


@dataclass(frozen=True)
class RenderedPrompt:
    text: str
    token_ids: list[int]
    audit: dict


def build_user_message(problem: str, answer_format: str = "boxed") -> str:
    clean = problem.strip()
    if answer_format == "boxed":
        return f"{clean}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    if answer_format == "raw":
        return clean
    raise ValueError(f"Unsupported answer_format: {answer_format!r}")


def resolve_think_token_ids(tokenizer) -> tuple[int | None, int | None]:
    """Return single-token ``(think_open_id, think_close_id)`` for ``<think>`` / ``</think>``.

    DeepSeek-R1-Distill: ``(151648, 151649)``.
    Qwen3: ``(151667, 151668)``.
    """
    open_ids = tokenizer("<think>", add_special_tokens=False).input_ids
    close_ids = tokenizer("</think>", add_special_tokens=False).input_ids
    open_id = int(open_ids[0]) if len(open_ids) == 1 else None
    close_id = int(close_ids[0]) if len(close_ids) == 1 else None
    return open_id, close_id


def verify_stop_token_ids(stop_ids: list[int], prompt_family: str = "deepseek_r1") -> list[int]:
    """Strictly verify resolved stop token IDs match the expected model family contract."""
    if prompt_family not in EXPECTED_STOP_TOKEN_IDS:
        raise ValueError(
            f"Unsupported prompt_family: {prompt_family!r}. Expected one of {SUPPORTED_PROMPT_FAMILIES}"
        )
    expected = EXPECTED_STOP_TOKEN_IDS[prompt_family]
    if list(stop_ids) != expected:
        raise ValueError(
            f"Stop token ID mismatch for prompt_family={prompt_family!r}: "
            f"got {list(stop_ids)}, expected {expected}"
        )
    return list(stop_ids)


def compute_mode_think_answer_tokens(
    resp_ids: list[int],
    raw_text: str,
    *,
    prompt_family: str = "deepseek_r1",
    think_open_tok_id: int | None = None,
    think_close_tok_id: int | None = None,
    tokenizer=None,
) -> dict:
    """Compute mode-aware thinking vs. final-answer token counts without misclassifying non-thinking responses.

    Semantics by ``prompt_family``:
    - ``"qwen3_nonthinking"``: empty ``<think>\\n\\n</think>\\n\\n`` is already closed inside the prompt,
      so ``has_think_open=False, has_end_think=False, omitted_think_in_thinking_mode=False,
      think_tokens=0, answer_tokens=len(resp_ids)`` (NEVER assigns ``think_tokens=len(resp_ids)``).
    - ``"qwen3_thinking"``: model emits ``<think>`` natively inside the response.
      - If both ``<think>`` and ``</think>`` are absent: records
        ``has_think_open=False, has_end_think=False, omitted_think_in_thinking_mode=True,
        think_tokens=0, answer_tokens=len(resp_ids)``.
      - If ``</think>`` is present (using last occurrence): ``answer_tokens = max(0, len(resp_ids) - et_idx - 1)``,
        and ``think_tokens`` counts tokens strictly inside ``<think>...</think>`` when ``<think>`` precedes
        last ``</think>`` (otherwise up to last ``</think>``).
      - If ``<think>`` is present and ``</think>`` is absent (truncated mid-think):
        ``think_tokens = len(resp_ids), answer_tokens = 0``.
    - ``"deepseek_r1"``: ``<think>\\n`` is prefilled in the prompt; preserves exact E0-A/E0-B semantics
      (if last ``</think>`` at ``et_idx``: ``think_tokens=et_idx, answer_tokens=len(resp_ids)-et_idx-1``;
      else ``think_tokens=len(resp_ids), answer_tokens=0``).
    """
    n_resp = len(resp_ids)
    if prompt_family not in SUPPORTED_PROMPT_FAMILIES:
        raise ValueError(
            f"Unsupported prompt_family: {prompt_family!r}. Expected one of {SUPPORTED_PROMPT_FAMILIES}"
        )

    if prompt_family == "qwen3_nonthinking":
        return {
            "has_think_open": False,
            "has_end_think": False,
            "omitted_think_in_thinking_mode": False,
            "think_tokens": 0,
            "answer_tokens": int(n_resp),
        }

    if prompt_family == "deepseek_r1":
        if think_close_tok_id is not None and think_close_tok_id in resp_ids:
            et_idx = n_resp - 1 - resp_ids[::-1].index(think_close_tok_id)
            return {
                "has_think_open": True,
                "has_end_think": True,
                "omitted_think_in_thinking_mode": False,
                "think_tokens": int(et_idx),
                "answer_tokens": max(0, int(n_resp - et_idx - 1)),
            }
        end_think_pos = raw_text.rfind("</think>")
        if end_think_pos != -1:
            think_part = raw_text[:end_think_pos]
            if tokenizer is not None:
                think_toks = len(tokenizer(think_part, add_special_tokens=False).input_ids)
            else:
                # Proportional fallback only if tokenizer is not passed in synthetic tests
                think_toks = int(round(n_resp * (end_think_pos / max(len(raw_text), 1))))
            return {
                "has_think_open": True,
                "has_end_think": True,
                "omitted_think_in_thinking_mode": False,
                "think_tokens": int(think_toks),
                "answer_tokens": max(0, int(n_resp - think_toks)),
            }
        return {
            "has_think_open": True,
            "has_end_think": False,
            "omitted_think_in_thinking_mode": False,
            "think_tokens": int(n_resp),
            "answer_tokens": 0,
        }

    # prompt_family == "qwen3_thinking"
    open_in_ids = think_open_tok_id is not None and think_open_tok_id in resp_ids
    close_in_ids = think_close_tok_id is not None and think_close_tok_id in resp_ids
    has_think_open = open_in_ids or ("<think>" in raw_text)
    has_end_think = close_in_ids or ("</think>" in raw_text)

    if not has_think_open and not has_end_think:
        return {
            "has_think_open": False,
            "has_end_think": False,
            "omitted_think_in_thinking_mode": True,
            "think_tokens": 0,
            "answer_tokens": int(n_resp),
        }

    if has_end_think:
        if close_in_ids:
            et_idx = n_resp - 1 - resp_ids[::-1].index(think_close_tok_id)
            if open_in_ids:
                st_idx = resp_ids.index(think_open_tok_id)
                think_toks = max(0, et_idx - st_idx - 1) if st_idx < et_idx else int(et_idx)
            else:
                think_toks = int(et_idx)
            answer_toks = max(0, int(n_resp - et_idx - 1))
        else:
            end_think_pos = raw_text.rfind("</think>")
            start_think_pos = raw_text.find("<think>")
            if start_think_pos != -1 and start_think_pos < end_think_pos:
                think_part = raw_text[start_think_pos + len("<think>") : end_think_pos]
            else:
                think_part = raw_text[:end_think_pos]
            answer_part = raw_text[end_think_pos + len("</think>") :]
            if tokenizer is not None:
                think_toks = len(tokenizer(think_part, add_special_tokens=False).input_ids)
                answer_toks = len(tokenizer(answer_part, add_special_tokens=False).input_ids)
            else:
                think_toks = int(round(n_resp * (len(think_part) / max(len(raw_text), 1))))
                answer_toks = max(0, int(n_resp - think_toks))
        return {
            "has_think_open": bool(has_think_open),
            "has_end_think": True,
            "omitted_think_in_thinking_mode": not bool(has_think_open),
            "think_tokens": int(think_toks),
            "answer_tokens": int(answer_toks),
        }

    # has_think_open is True and has_end_think is False -> truncated mid-think
    return {
        "has_think_open": True,
        "has_end_think": False,
        "omitted_think_in_thinking_mode": False,
        "think_tokens": int(n_resp),
        "answer_tokens": 0,
    }


def _render_and_verify_deepseek_r1(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    enforce_thinking_prefix: bool,
    max_prompt_tokens: int,
) -> RenderedPrompt:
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

    tail_ids = ids[-4:]
    tail_decoded = [tokenizer.decode([t], skip_special_tokens=False) for t in tail_ids]

    if bos_id is None or bos_id != 151646 or ids[0] != bos_id or bos_count != 1:
        raise ValueError(
            f"DeepSeek BOS token verification failed: ids[0]={ids[0] if ids else None}, "
            f"bos_id={bos_id}, bos_count={bos_count}"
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
        if think_open_ids != [151648]:
            raise ValueError(f"Expected DeepSeek <think> token ID [151648], got {think_open_ids}")
        if len(ids) < 2 or ids[-2] != think_open_ids[0]:
            raise ValueError(
                f"Expected trailing <think> token id {think_open_ids[0]} at ids[-2], got tail_ids={tail_ids}"
            )

    audit = {
        "prompt_family": "deepseek_r1",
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
        "expected_stop_token_ids": list(EXPECTED_STOP_TOKEN_IDS["deepseek_r1"]),
        "tail_token_ids": tail_ids,
        "tail_tokens_decoded": tail_decoded,
    }
    return RenderedPrompt(text=rendered, token_ids=ids, audit=audit)


def _render_and_verify_qwen3(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    prompt_family: str,
    system_prompt: str | None,
    max_prompt_tokens: int,
) -> RenderedPrompt:
    enable_thinking = prompt_family == "qwen3_thinking"
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    ids = tokenizer(rendered, add_special_tokens=False).input_ids

    if len(ids) > max_prompt_tokens:
        raise ValueError(
            f"Prompt exceeds max_prompt_tokens={max_prompt_tokens} (got {len(ids)} tokens); "
            "refusing to silently truncate question."
        )

    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None:
        raise ValueError(f"Qwen3 tokenizer expected bos_token_id=None, got {bos_id!r}")

    im_start_ids = tokenizer("<|im_start|>", add_special_tokens=False).input_ids
    im_end_ids = tokenizer("<|im_end|>", add_special_tokens=False).input_ids
    think_open_ids = tokenizer("<think>", add_special_tokens=False).input_ids
    think_close_ids = tokenizer("</think>", add_special_tokens=False).input_ids

    if im_start_ids != [151644] or im_end_ids != [151645]:
        raise ValueError(
            f"Qwen3 special token mismatch: <|im_start|>={im_start_ids}, <|im_end|>={im_end_ids}"
        )
    if think_open_ids != [151667] or think_close_ids != [151668]:
        raise ValueError(
            f"Qwen3 think token mismatch: <think>={think_open_ids}, </think>={think_close_ids}"
        )

    user_turn_str = "<|im_start|>user\n"
    asst_turn_str = "<|im_start|>assistant\n"
    user_count = rendered.count(user_turn_str)
    asst_count = rendered.count(asst_turn_str)
    im_start_tok_count = ids.count(151644)
    im_end_tok_count = ids.count(151645)
    think_open_count = rendered.count("<think>")
    think_close_count = rendered.count("</think>")
    think_open_tok_count = ids.count(151667)
    think_close_tok_count = ids.count(151668)

    expected_im_start = 2 + (1 if system_prompt is not None else 0)
    expected_im_end = 1 + (1 if system_prompt is not None else 0)

    if user_count != 1 or asst_count != 1:
        raise ValueError(
            f"Qwen3 turn verification failed: user_count={user_count}, asst_count={asst_count}"
        )
    if im_start_tok_count != expected_im_start or im_end_tok_count != expected_im_end:
        raise ValueError(
            f"Qwen3 delimiter token count verification failed: "
            f"151644={im_start_tok_count} (expected {expected_im_start}), "
            f"151645={im_end_tok_count} (expected {expected_im_end})"
        )

    if enable_thinking:
        if not rendered.endswith("<|im_start|>assistant\n"):
            raise ValueError(
                f"Qwen3 thinking prompt must end with '<|im_start|>assistant\\n', got tail={rendered[-50:]!r}"
            )
        if (
            think_open_count != 0
            or think_close_count != 0
            or think_open_tok_count != 0
            or think_close_tok_count != 0
        ):
            raise ValueError(
                f"Qwen3 thinking prompt must not pre-append <think>/</think>: "
                f"str=({think_open_count}, {think_close_count}), "
                f"tok=({think_open_tok_count}, {think_close_tok_count})"
            )
        think_prefix_source = "qwen3_native_response_open"
    else:
        if not rendered.endswith("<think>\n\n</think>\n\n"):
            raise ValueError(
                f"Qwen3 non-thinking prompt must end with '<think>\\n\\n</think>\\n\\n', "
                f"got tail={rendered[-50:]!r}"
            )
        if (
            think_open_count != 1
            or think_close_count != 1
            or think_open_tok_count != 1
            or think_close_tok_count != 1
        ):
            raise ValueError(
                f"Qwen3 non-thinking empty-think verification failed: "
                f"str=({think_open_count}, {think_close_count}), "
                f"tok=({think_open_tok_count}, {think_close_tok_count})"
            )
        if ids.index(151667) >= ids.index(151668):
            raise ValueError(
                f"Qwen3 non-thinking <think> (151667) must precede </think> (151668): "
                f"idx=({ids.index(151667)}, {ids.index(151668)})"
            )
        think_prefix_source = "qwen3_empty_think_disabled"

    tail_ids = ids[-6:]
    tail_decoded = [tokenizer.decode([t], skip_special_tokens=False) for t in tail_ids]

    audit = {
        "prompt_family": prompt_family,
        "enable_thinking": enable_thinking,
        "prompt_tokens": len(ids),
        "bos_token_id": bos_id,
        "bos_count": 0,
        "user_marker_count": user_count,
        "assistant_marker_count": asst_count,
        "im_start_token_id_count": im_start_tok_count,
        "im_end_token_id_count": im_end_tok_count,
        "im_start_token_ids": im_start_ids,
        "im_end_token_ids": im_end_ids,
        "think_open_count": think_open_count,
        "think_open_token_id_count": think_open_tok_count,
        "think_close_count": think_close_count,
        "think_close_token_id_count": think_close_tok_count,
        "think_prefix_source": think_prefix_source,
        "think_open_token_ids": think_open_ids,
        "think_close_token_ids": think_close_ids,
        "expected_stop_token_ids": list(EXPECTED_STOP_TOKEN_IDS[prompt_family]),
        "tail_token_ids": tail_ids,
        "tail_tokens_decoded": tail_decoded,
    }
    return RenderedPrompt(text=rendered, token_ids=ids, audit=audit)


def render_and_verify_prompt(
    tokenizer,
    problem: str,
    *,
    prompt_family: str = "deepseek_r1",
    use_native_chat_template: bool = True,
    system_prompt: str | None = None,
    enforce_thinking_prefix: bool = True,
    answer_format: str = "boxed",
    max_prompt_tokens: int = 4096,
) -> RenderedPrompt:
    if not use_native_chat_template:
        raise ValueError("RLVR prompt rendering requires use_native_chat_template=True")
    if prompt_family not in SUPPORTED_PROMPT_FAMILIES:
        raise ValueError(
            f"Unsupported prompt_family: {prompt_family!r}. Expected one of {SUPPORTED_PROMPT_FAMILIES}"
        )

    messages: list[dict[str, str]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": build_user_message(problem, answer_format=answer_format)})

    if prompt_family == "deepseek_r1":
        return _render_and_verify_deepseek_r1(
            tokenizer,
            messages,
            enforce_thinking_prefix=enforce_thinking_prefix,
            max_prompt_tokens=max_prompt_tokens,
        )
    return _render_and_verify_qwen3(
        tokenizer,
        messages,
        prompt_family=prompt_family,
        system_prompt=system_prompt,
        max_prompt_tokens=max_prompt_tokens,
    )


def resolve_e0a_stop_tokens(model_dir: str, tokenizer) -> list[int]:
    """Resolve full deduplicated EOS stop token IDs from generation_config + tokenizer."""
    return resolve_stop_token_ids(model_dir, tokenizer)
