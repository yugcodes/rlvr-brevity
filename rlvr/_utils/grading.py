"""Balanced LaTeX ``\boxed{...}`` extraction helper."""
from __future__ import annotations

import re


def _is_escaped(text: str, index: int) -> bool:
    """Return True iff the character at ``index`` is preceded by an odd number of backslashes."""
    backslashes = 0
    pos = index - 1
    while pos >= 0 and text[pos] == "\\":
        backslashes += 1
        pos -= 1
    return (backslashes % 2) == 1


def last_boxed(response: str) -> str | None:
    """Extract the content of the last balanced ``\boxed{...}`` expression."""
    matches = list(re.finditer(r"\\boxed\s*\{", response))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for i in range(start, len(response)):
        if _is_escaped(response, i):
            continue
        if response[i] == "{":
            depth += 1
        elif response[i] == "}":
            depth -= 1
            if depth == 0:
                return response[start:i].strip() or None
    return None
