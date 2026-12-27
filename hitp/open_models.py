"""Open-weight models, served with vLLM (BF16, pinned revisions) behind its OpenAI-compatible API.

Each profile follows the model card: sampling per role (`request_encode` / `request_decode` override
`request`), token budgets per role, the context length served, and vLLM's reasoning and tool parsers.
`preserve_reasoning` sends a turn's reasoning back with it in later turns, as the card recommends.
Each server is reached at $<endpoint_env>, default http://localhost:<port>/v1; `python -m hitp serve-cmd
<alias>` prints the matching `vllm serve` command.
"""

_QWEN_GENERAL = dict(temperature=1.0, top_p=.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0)
_QWEN_CODING = dict(temperature=0.6, top_p=.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
_QWEN38 = dict(temperature=1.0, top_p=.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0,
               reasoning_effort="xhigh", chat_template_kwargs=dict(enable_thinking=True, preserve_thinking=True))

# Images per request: each receiver turn resends the whole conversation, every view_image crop included.
MM_LIMIT = '{"image":999,"video":0}'

PROFILES = {
    "glm53": dict(
        name="GLM-5.3-Flash", model="zai-org/GLM-5.3-Flash-BF16:262k", hf_id="zai-org/GLM-5.3-Flash-BF16",
        revision="f9fed3bbc82291073373d67452e9f25317ef7577", size_gb=642,
        endpoint_env="VLLM_GLM53_BASE", port=8041,
        request=dict(temperature=1.0, top_p=.95, chat_template_kwargs=dict(reasoning_effort="max", clear_thinking=True)),
        preserve_reasoning=False, context=262144, encode_tokens=81920, notes_tokens=32768, decode_tokens=81920,
        reasoning_parser="glm47", tool_parser="glm47",
        serve_extra=["--max-num-seqs", "16", "--compilation-config",
                     '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16]}']),
    "qwen38-next": dict(
        name="Qwen3.8-Flash-Next", model="Qwen/Qwen3.8-Flash-Next", revision="de4b8e4d43b917e7706784d8bb445c9af86a3540",
        size_gb=360, endpoint_env="VLLM_QWEN38NEXT_BASE", port=8015, request=_QWEN38,
        preserve_reasoning=True, context=262144, encode_tokens=131072, notes_tokens=32768, decode_tokens=131072,
        reasoning_parser="qwen3", tool_parser="qwen3_coder"),
    "qwen38": dict(
        name="Qwen3.8-27B", model="Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        size_gb=54, endpoint_env="VLLM_QWEN38_BASE", port=8002, request=_QWEN38,
        preserve_reasoning=True, context=262144, encode_tokens=131072, notes_tokens=32768, decode_tokens=131072,
        reasoning_parser="qwen3", tool_parser="qwen3_coder"),
    "qwen35-122b": dict(
        name="Qwen3.5-122B", model="Qwen/Qwen3.5-122B-A10B", revision="dc4d348443bc740c68e2d77492492c11606384d5",
        size_gb=234, endpoint_env="VLLM_QWEN35_122B_BASE", port=8001,
        request_encode=_QWEN_CODING, request_decode=_QWEN_GENERAL,
        preserve_reasoning=False, context=262144, encode_tokens=81920, notes_tokens=32768, decode_tokens=81920,
        reasoning_parser="qwen3", tool_parser="qwen3_coder"),
    # second image monitor, at the card's highest visual token budget for fine detail
    "gemma4-31b": dict(
        name="Gemma 4 31B", model="google/gemma-4-31B-it", revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
        size_gb=59, endpoint_env="VLLM_GEMMA4_BASE", port=8022,
        request=dict(temperature=1.0, top_p=.95, top_k=64, chat_template_kwargs=dict(enable_thinking=True)),
        preserve_reasoning=False, context=262144, encode_tokens=81920, notes_tokens=32768, decode_tokens=81920,
        reasoning_parser="gemma4", tool_parser="gemma4",
        serve_extra=["--mm-processor-kwargs", '{"max_soft_tokens": 1120}']),
}


def serve_args(alias, tensor_parallel=1):
    """`vllm serve` arguments: BF16, pinned revision, served under the id requests use, sampling only from requests."""
    p = PROFILES[alias]
    return (["vllm", "serve", p.get("hf_id", p["model"]), "--revision", p["revision"], "--served-model-name", p["model"],
             "--dtype", "bfloat16", "--max-model-len", str(p["context"]), "--reasoning-parser", p["reasoning_parser"],
             "--enable-auto-tool-choice", "--tool-call-parser", p["tool_parser"], "--limit-mm-per-prompt", MM_LIMIT,
             "--generation-config", "vllm", "--port", str(p["port"]), "--tensor-parallel-size", str(tensor_parallel)]
            + p.get("serve_extra", []))
