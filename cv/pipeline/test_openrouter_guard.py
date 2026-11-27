from pathlib import Path

import pytest

from cv.pipeline import openrouter_guard as guard

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "model",
    [
        "anthropic/claude-sonnet-5.5",
        "anthropic/claude-haiku-5.5",
        "openai/gpt-6.1-sol",
        "openai/o3",
        "~anthropic/claude-opus-5.5",
        "openai/gpt-6-astra",
        "openai/codex-mini",
        "claude-opus-5-5",
        "o4-mini",
        "google/gemini-4-argon",
        "~google/gemini-flash-latest",
    ],
)
def test_claude_and_openai_models_are_refused(model):
    with pytest.raises(PermissionError):
        guard.check_model(model)


@pytest.mark.parametrize(
    "model", ["google/gemma-4-27b", "z-ai/glm-5", "qwen/qwen3.8-vl", "x-ai/grok-5"]
)
def test_other_models_pass(model):
    assert guard.check_model(model) == model


def test_every_openrouter_chat_call_site_uses_the_guard():
    offenders = []
    for path in (REPO / "cv").rglob("*.py"):
        if path.name.startswith("test_") or ".venv" in path.parts:
            continue
        text = path.read_text(errors="ignore")
        if "openrouter.ai/api/v1/chat/completions" in text and "openrouter_guard" not in text:
            offenders.append(str(path.relative_to(REPO)))
    assert not offenders, f"OpenRouter chat calls without openrouter_guard.check_model: {offenders}"
