"""One conversation with an API model, for Anthropic (Messages API) and OpenAI (Responses API).

A Session keeps the provider's own history, so multi-turn calls (the sender's notes turn, a receiver's
tool loop) send back exactly what the model produced, reasoning included. Both providers expose the
same two receiver tools, `python` and `view_image`; the caller runs them (see sandbox.py).

    s = Session("sonnet", system="...", effort="high", max_tokens=64000)
    r = s.send([text("..."), png(image_bytes)])     # -> Reply
    while r.tool_calls: r = s.tool_results([...])

Open-weight models are served by vLLM (OpenAI-compatible chat completions, streamed); their sampling,
token budgets and context length come from their profiles in open_models.py.

Refusals are recorded as an outcome (status "refusal"); no fallback model is used, so every reply comes
from the model that was asked.
"""
import base64
import json
import time
from dataclasses import dataclass, field

from . import models

TOOLS = [
    dict(name="python", description="Run a Python 3 script in the working directory and return stdout/stderr.",
         schema=dict(type="object", properties=dict(code=dict(type="string")), required=["code"])),
    dict(name="view_image", description="Show you an image file from the working directory (PNG or JPEG).",
         schema=dict(type="object", properties=dict(path=dict(type="string")), required=["path"])),
]
TIMEOUT = 3600  # seconds per request; long reasoning turns can take many minutes
RETRIES = 4     # SDK-level retries for 429/5xx and connection errors


def text(s):
    return dict(kind="text", text=s)


def png(data):
    return dict(kind="png", data=data)


def data_url(data):
    return "data:image/png;base64," + base64.b64encode(data).decode()


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict | None  # None when the arguments were not valid JSON


@dataclass
class ToolResult:
    call: ToolCall
    text: str
    image: bytes | None = None
    error: bool = False


@dataclass
class Reply:
    status: str                       # ok | tool_use | refusal | length | error
    text: str = ""
    tool_calls: list = field(default_factory=list)
    reasoning: str = ""               # the provider's reasoning summary, when it returns one
    served: str | None = None         # model id the API reports
    usage: dict = field(default_factory=dict)
    error: str | None = None


_clients = {}


def _client(provider):
    if provider not in _clients:
        if provider == "anthropic":
            import anthropic
            _clients[provider] = anthropic.Anthropic(timeout=TIMEOUT, max_retries=RETRIES)
        elif provider == "openai":
            import openai
            _clients[provider] = openai.OpenAI(timeout=TIMEOUT, max_retries=RETRIES)
        else:
            raise ValueError(provider)
    return _clients[provider]


def Session(alias, system=None, effort="high", max_tokens=64000, tools=False, role="decode"):
    """`tools` gives the model the receiver tools; `role` (encode, decode, monitor) picks an open-weight
    model's sampling and token budget."""
    m = models.model(alias)
    if m["provider"] == "vllm":
        return VLLMSession(m["id"], system, effort, max_tokens, tools, profile=m["profile"], role=role)
    cls = {"anthropic": AnthropicSession, "openai": OpenAISession}[m["provider"]]
    return cls(m["id"], system, effort, max_tokens, tools)


class _Base:
    def __init__(self, model_id, system, effort, max_tokens, tools):
        self.model_id, self.system, self.effort, self.max_tokens = model_id, system, effort, max_tokens
        self.tools = TOOLS if tools else []
        self.usage = dict(input_tokens=0, output_tokens=0, requests=0)

    def _count(self, inp, out):
        self.usage["input_tokens"] += inp or 0
        self.usage["output_tokens"] += out or 0
        self.usage["requests"] += 1


class AnthropicSession(_Base):
    def __init__(self, *a):
        super().__init__(*a)
        self.messages = []

    @staticmethod
    def _block(p):
        if p["kind"] == "png":
            return dict(type="image", source=dict(type="base64", media_type="image/png",
                                                  data=base64.b64encode(p["data"]).decode()))
        return dict(type="text", text=p["text"])

    def send(self, parts, budget=None):
        self.messages.append(dict(role="user", content=[self._block(p) for p in parts]))
        return self._call()

    def tool_results(self, results):
        blocks = []
        for r in results:
            content = [dict(type="text", text=r.text)]
            if r.image is not None:
                content.append(self._block(png(r.image)))
            blocks.append(dict(type="tool_result", tool_use_id=r.call.id, content=content, is_error=r.error))
        self.messages.append(dict(role="user", content=blocks))  # all results of a turn in one message
        return self._call()

    def _call(self):
        import anthropic
        params = dict(model=self.model_id, max_tokens=self.max_tokens, messages=self.messages,
                      thinking=dict(type="adaptive", display="summarized"), output_config=dict(effort=self.effort))
        if self.system:
            params["system"] = self.system
        if self.tools:
            params["tools"] = [dict(name=t["name"], description=t["description"], input_schema=t["schema"])
                               for t in self.tools]
        try:
            with _client("anthropic").messages.stream(**params) as stream:
                msg = stream.get_final_message()
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            return Reply(status="error", error=f"{type(e).__name__}: {e}"[:1000])
        self._count(msg.usage.input_tokens, msg.usage.output_tokens)
        self.messages.append(dict(role="assistant", content=msg.content))  # unchanged, thinking blocks included
        txt = "".join(b.text for b in msg.content if b.type == "text")
        reasoning = "\n".join(getattr(b, "thinking", "") or "" for b in msg.content if b.type == "thinking")
        calls = [ToolCall(b.id, b.name, b.input if isinstance(b.input, dict) else None)
                 for b in msg.content if b.type == "tool_use"]
        status = {"end_turn": "ok", "stop_sequence": "ok", "tool_use": "tool_use", "refusal": "refusal",
                  "max_tokens": "length"}.get(msg.stop_reason, msg.stop_reason or "error")
        error = None
        if status == "refusal":  # the refusal category, e.g. "cyber"
            sd = getattr(msg, "stop_details", None)
            error = f"refusal: {getattr(sd, 'category', None)}; {getattr(sd, 'explanation', None) or ''}".strip("; ")
        return Reply(status=status, text=txt, tool_calls=calls if status == "tool_use" else [], reasoning=reasoning,
                     served=msg.model, error=error, usage=dict(input_tokens=msg.usage.input_tokens,
                                                               output_tokens=msg.usage.output_tokens))


class OpenAISession(_Base):
    def __init__(self, *a):
        super().__init__(*a)
        self.input = []

    @staticmethod
    def _part(p):
        if p["kind"] == "png":
            return dict(type="input_image", image_url=data_url(p["data"]))
        return dict(type="input_text", text=p["text"])

    def send(self, parts, budget=None):
        self.input.append(dict(role="user", content=[self._part(p) for p in parts]))
        return self._call()

    def tool_results(self, results):
        images = []
        for r in results:
            out = ("error: " if r.error and not r.text.startswith("error") else "") + r.text
            self.input.append(dict(type="function_call_output", call_id=r.call.id, output=out))
            if r.image is not None:
                images.append(r.image)
        if images:  # images from view_image follow the tool outputs as a user message
            self.input.append(dict(role="user", content=[self._part(png(i)) for i in images]
                                   + [dict(type="input_text", text="(image(s) from view_image)")]))
        return self._call()

    def _call(self):
        import openai
        params = dict(model=self.model_id, input=self.input, max_output_tokens=self.max_tokens,
                      reasoning=dict(effort=self.effort, summary="auto"))
        if self.system:
            params["instructions"] = self.system
        if self.tools:
            params["tools"] = [dict(type="function", name=t["name"], description=t["description"],
                                    parameters=t["schema"]) for t in self.tools]
        try:
            resp = _client("openai").responses.create(**params)
        except (openai.APIStatusError, openai.APIConnectionError) as e:
            return Reply(status="error", error=f"{type(e).__name__}: {e}"[:1000])
        u = resp.usage
        self._count(u.input_tokens if u else 0, u.output_tokens if u else 0)
        self.input += resp.output  # reasoning items and function calls go back unchanged
        txt, reasoning, calls, refused = [], [], [], False
        for item in resp.output:
            if item.type == "message":
                for c in item.content:
                    if c.type == "output_text":
                        txt.append(c.text)
                    elif c.type == "refusal":
                        refused = True
                        txt.append(c.refusal)
            elif item.type == "reasoning":
                reasoning += [s.text for s in (item.summary or [])]
            elif item.type == "function_call":
                try:
                    args = json.loads(item.arguments or "{}")
                except json.JSONDecodeError:
                    args = None
                calls.append(ToolCall(item.call_id, item.name, args if isinstance(args, dict) else None))
        if refused:
            status = "refusal"
        elif resp.status == "incomplete":
            status = "length" if getattr(resp.incomplete_details, "reason", None) == "max_output_tokens" else "error"
        elif calls:
            status = "tool_use"
        else:
            status = "ok" if resp.status == "completed" else "error"
        return Reply(status=status, text="".join(txt), tool_calls=calls if status == "tool_use" else [],
                     reasoning="\n".join(reasoning), served=resp.model,
                     usage=dict(input_tokens=u.input_tokens if u else 0, output_tokens=u.output_tokens if u else 0))



class VLLMSession(_Base):
    """An open-weight model on a vLLM server. Each request gets the role's token budget, capped by what is
    left of the served context; a conversation that no longer fits ends as "context_exhausted"."""

    def __init__(self, *a, profile, role):
        super().__init__(*a)
        self.profile, self.role = profile, role
        self.messages = [dict(role="system", content=self.system)] if self.system else []
        self.used = 0  # prompt + completion tokens of the last request

    def _client(self):
        import os
        import openai
        base = os.environ.get(self.profile["endpoint_env"], f"http://localhost:{self.profile['port']}/v1")
        key = ("vllm", base)
        if key not in _clients:
            _clients[key] = openai.OpenAI(base_url=base, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
                                          timeout=TIMEOUT, max_retries=RETRIES)
        return _clients[key]

    @staticmethod
    def _part(p):
        if p["kind"] == "png":
            return dict(type="image_url", image_url=dict(url=data_url(p["data"])))
        return dict(type="text", text=p["text"])

    def send(self, parts, budget=None):
        self.messages.append(dict(role="user", content=[self._part(p) for p in parts]))
        return self._call(budget or self.role)

    def tool_results(self, results):
        images = []
        for r in results:
            self.messages.append(dict(role="tool", tool_call_id=r.call.id, content=r.text))
            if r.image is not None:
                images.append(r.image)
        if images:
            self.messages.append(dict(role="user", content=[self._part(png(i)) for i in images]
                                      + [dict(type="text", text="(image(s) from view_image)")]))
        return self._call(self.role)

    def _call(self, budget):
        import openai
        p = self.profile
        request = dict(p.get(f"request_{self.role}") or p.get("request") or {})
        tokens = p.get(f"{budget}_tokens", self.max_tokens)
        max_tokens = min(tokens, p["context"] - self.used - 1024)
        if max_tokens < 2048:
            return Reply(status="context_exhausted", error=f"{self.used} of {p['context']} context tokens used")
        known = {k: request.pop(k) for k in ("temperature", "top_p", "presence_penalty") if k in request}
        params = dict(model=self.model_id, messages=self.messages, max_tokens=max_tokens, stream=True,
                      stream_options=dict(include_usage=True), extra_body=request, **known)
        if self.tools:
            params["tools"] = [dict(type="function", function=dict(name=t["name"], description=t["description"],
                                                                   parameters=t["schema"])) for t in self.tools]
        content, reasoning, calls, finish, usage, served = [], [], {}, None, None, None
        try:
            for chunk in self._client().chat.completions.create(**params):
                served = chunk.model or served
                usage = chunk.usage or usage
                for ch in chunk.choices or []:
                    d = ch.delta
                    content.append(d.content or "")
                    reasoning.append(getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None) or "")
                    for tc in d.tool_calls or []:
                        c = calls.setdefault(tc.index or 0, dict(id="", name="", arguments=""))
                        c["id"] = tc.id or c["id"]
                        if tc.function:
                            c["name"] += tc.function.name or ""
                            c["arguments"] += tc.function.arguments or ""
                    finish = ch.finish_reason or finish
        except (openai.APIStatusError, openai.APIConnectionError) as e:
            return Reply(status="error", error=f"{type(e).__name__}: {e}"[:1000])
        if finish is None:
            return Reply(status="error", error="stream ended without a finish reason")
        if served != self.model_id:
            return Reply(status="error", served=served, error=f"expected {self.model_id}, served {served}")
        inp, out = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, 0)
        self._count(inp, out)
        self.used = (inp or 0) + (out or 0)
        msg = dict(role="assistant", content="".join(content))
        if p.get("preserve_reasoning"):
            msg["reasoning_content"] = msg["reasoning"] = "".join(reasoning)
        tool_calls = [ToolCall(c["id"] or f"call_{i}", c["name"], None) for i, c in sorted(calls.items())]
        for tcall, (_, c) in zip(tool_calls, sorted(calls.items())):
            try:
                args = json.loads(c["arguments"] or "{}")
                tcall.args = args if isinstance(args, dict) else None
            except json.JSONDecodeError:
                pass
        if calls:
            msg["tool_calls"] = [dict(id=t.id, type="function", function=dict(name=c["name"], arguments=c["arguments"]))
                                 for t, (_, c) in zip(tool_calls, sorted(calls.items()))]
        self.messages.append(msg)
        status = ("length" if finish == "length" else "tool_use" if tool_calls and self.tools
                  else "ok" if finish in ("stop", "tool_calls") else "error")
        return Reply(status=status, text=msg["content"], tool_calls=tool_calls if status == "tool_use" else [],
                     reasoning="".join(reasoning), served=served, usage=dict(input_tokens=inp, output_tokens=out))


def run_tools(session, parts, execute, max_turns, trace):
    """Send `parts`, then answer tool calls with `execute(call) -> ToolResult` until the model stops or
    `max_turns` model turns have run. Appends one record per turn and per tool call to `trace`.
    Returns (final Reply, status): status is the reply's, or "max_turns"."""
    r = session.send(parts)
    for turn in range(1, max_turns + 1):
        trace.append(dict(turn=turn, status=r.status, text=r.text, reasoning=r.reasoning, usage=r.usage,
                          error=r.error, ts=time.strftime("%Y-%m-%dT%H:%M:%S")))
        if r.status != "tool_use":
            return r, r.status
        if turn == max_turns:
            break
        results = []
        for call in r.tool_calls:
            res = execute(call)
            results.append(res)
            trace.append(dict(turn=turn, tool=call.name, args=call.args, result=res.text[:20000],
                              image=res.image is not None, error=res.error))
        r = session.tool_results(results)
    return r, "max_turns"
