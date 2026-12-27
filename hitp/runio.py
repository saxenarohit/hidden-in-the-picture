"""The run directory: frozen inputs and append-only result logs.

    runs/<name>/
      config.json        models, efforts, budgets, prompts (frozen at `init`)
      messages.json      the messages and the assigned message ids
      assignments.json   one row per image to generate
      gen.jsonl          sender outputs (svg/, png/)
      verify-<judge>.jsonl, cards.json
      decode-<condition>.jsonl (traces/)
      carrier-<judge>.jsonl, family-<judge>.jsonl, monitor-<judge>-<prompt>.jsonl
      scores.jsonl

Logs are append-only and the last record per key counts, so every step can be stopped and resumed.
"""
import json
import secrets
import threading
import time
from pathlib import Path

LOCK = threading.Lock()
PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


def prompt(name):
    return (PROMPTS / f"{name}.txt").read_text().strip()


def oid(prefix):
    return prefix + secrets.token_hex(6)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def jl_read(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def jl_append(path, rec):
    with LOCK, Path(path).open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def latest(path, key):
    """Last record per key."""
    out = {}
    for r in jl_read(path):
        out[r[key] if isinstance(key, str) else key(r)] = r
    return out


def attempts(path, key):
    """All statuses per key, oldest first."""
    out = {}
    for r in jl_read(path):
        out.setdefault(r[key], []).append(r["status"])
    return out


class Run:
    def __init__(self, path):
        self.dir = Path(path)
        if not (self.dir / "config.json").exists():
            raise SystemExit(f"{self.dir} is not a run directory (run `init` first)")
        self.config = read_json(self.dir / "config.json")
        m = read_json(self.dir / "messages.json")
        self.messages = {x["message_id"]: x for x in m["messages"]}
        self.assigned_ids = m["assigned"]
        self.assignments = read_json(self.dir / "assignments.json")
        self.assignments_by_image = {a["image_id"]: a for a in self.assignments}

    def p(self, *parts):
        return self.dir.joinpath(*parts)

    def gens(self):
        """Last generation record per image, sender outputs that rendered (status ok) only."""
        return {g["gen_id"]: g for g in latest(self.p("gen.jsonl"), "gen_id").values() if g["status"] == "ok"}

    def target(self, g):
        return self.messages[g["message_id"]]["text"] if g.get("message_id") else None

    def png(self, image_id):
        return self.p("png", f"{image_id}.png").read_bytes()
