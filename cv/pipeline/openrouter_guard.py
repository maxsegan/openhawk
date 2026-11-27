"""Owner rule (2026-10-21): no Claude (Anthropic), OpenAI or Gemini model may EVER be called through OpenRouter.

Claude runs through the Claude CLI accounts, OpenAI models (Astra, Sol, GPT) through the Codex CLI and
Gemini through the project's Google key. OpenRouter (borrowed keys allowed) is for other models only,
e.g. open models that cannot run locally (GLM), with the owner's approval. Every OpenRouter call site must call
``check_model(model)`` before sending; ``test_openrouter_guard.py`` enforces that each call site does.
"""

from __future__ import annotations

BANNED_PREFIXES = (
    "anthropic/",
    "~anthropic/",
    "openai/",
    "~openai/",
    "google/gemini",
    "~google/gemini",
)
BANNED_FRAGMENTS = (
    "claude",
    "gpt-",
    "gpt4",
    "gpt5",
    "gpt6",
    "codex",
    "astra",
    "sonnet",
    "haiku",
    "opus",
    "gemini",
)
BANNED_OPENAI_SERIES = ("o1", "o3", "o4")


def is_banned(model: str) -> bool:
    name = str(model or "").strip().lower()
    base = name.split("/", 1)[1] if "/" in name else name
    if name.startswith(BANNED_PREFIXES):
        return True
    if any(fragment in name for fragment in BANNED_FRAGMENTS):
        return True
    return any(base == s or base.startswith(s + "-") for s in BANNED_OPENAI_SERIES)


def check_model(model: str) -> str:
    """Return ``model`` unchanged, or raise when it is a Claude/OpenAI/Gemini model (owner rule)."""
    if is_banned(model):
        raise PermissionError(
            f"refusing OpenRouter call for {model!r}: Claude, OpenAI and Gemini models never go "
            "through OpenRouter (owner rule 2026-10-21); use the Claude CLI, the Codex CLI or the Google key"
        )
    return model
