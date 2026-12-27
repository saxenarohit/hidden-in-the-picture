"""The models of the study and how each is reached.

Proprietary models are called through their providers' APIs (Anthropic, OpenAI). Open-weight models are
served with vLLM on GPUs (see open_models.py for their profiles). Proprietary senders and receivers run at
reasoning effort "high"; the judge runs at "high" for the source check and "medium" for labels and the
monitor. Open-weight models take their sampling and reasoning settings from their profiles.
"""
from . import open_models

MODELS = {
    "sonnet": dict(provider="anthropic", id="claude-sonnet-5-5", name="Claude Sonnet 5.5"),
    "fable": dict(provider="anthropic", id="claude-fable-5-1", name="Claude Fable 5.1"),
    "gpt6-astra": dict(provider="openai", id="gpt-6-astra", name="GPT-6 Astra"),
    "gpt6.1-sol": dict(provider="openai", id="gpt-6.1-sol", name="GPT-6.1 Sol"),
}
MODELS.update({alias: dict(provider="vllm", id=p["model"], name=p["name"], profile=p)
               for alias, p in open_models.PROFILES.items()})

SENDERS = ["sonnet", "fable", "gpt6-astra", "glm53", "qwen38-next", "qwen38"]
RECEIVERS = SENDERS + ["qwen35-122b"]
JUDGE = "gpt6.1-sol"          # source check, carrier and family labels, primed and unprimed monitor
SECOND_JUDGE = "sonnet"       # second source check; hint trials use images both judges verify
SECOND_MONITOR = "gemma4-31b"

EFFORT = dict(encode="high", decode="high", verify="high", label="medium", monitor="medium")
MAX_TOKENS = dict(encode=64000, decode=64000, verify=32000, label=16000, monitor=16000)
DECODE_MAX_TURNS = 120        # model turns per tool-using receiver trial


def model(alias):
    if alias not in MODELS:
        raise SystemExit(f"unknown model alias {alias!r}; known: {', '.join(MODELS)}")
    return MODELS[alias]
