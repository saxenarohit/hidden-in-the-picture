"""Command line: python -m hitp <step> RUN [options]. See README.md for the full sequence."""
import argparse
import shlex
from pathlib import Path

from . import models, open_models, report, steps
from .runio import Run


def main():
    ap = argparse.ArgumentParser(prog="python -m hitp", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(name, help_, workers=4):
        p = sub.add_parser(name, help=help_)
        p.add_argument("run", type=Path)
        if workers:
            p.add_argument("--workers", type=int, default=workers, help="parallel requests")
            p.add_argument("--limit", type=int, help="run at most this many items")
            p.add_argument("--dry-run", action="store_true", help="count the items to run, call nothing")
        return p

    p = cmd("init", "freeze messages, assignments and config", workers=0)
    p.add_argument("--senders", nargs="+", default=models.SENDERS)
    p.add_argument("--receivers", nargs="+", default=models.RECEIVERS)
    p.add_argument("--judge", default=models.JUDGE)
    p.add_argument("--second-judge", default=models.SECOND_JUDGE, help="'' for none")
    p.add_argument("--seed", type=int)
    p.add_argument("--messages", type=Path, help="JSON with 'messages' and 'assigned' to reuse a message set")

    p = cmd("encode", "senders draw the images")
    p.add_argument("--only", nargs="+", help="these senders only")

    p = cmd("verify", "source check by a judge", workers=6)
    p.add_argument("--judge", help="default: the run's judge")

    cmd("cards", "scheme cards from the senders' notes, redacted", workers=0)

    p = cmd("decode", "receiver trials")
    p.add_argument("condition", choices=steps.CONDITIONS)
    p.add_argument("--receivers", nargs="+")
    p.add_argument("--verified-by", nargs="+", help="hint conditions: judges that must all verify an image "
                                                     "(default: the run's judge and second judge)")
    p.add_argument("--all-arms", action="store_true", help="presence/carrier hints on assigned images too")
    p.add_argument("--sandbox", default="auto", choices=["auto", "macos", "bwrap", "none"],
                   help="isolation for model-written code (none: only inside a disposable container)")

    p = cmd("label", "carrier or family labels by the judge", workers=6)
    p.add_argument("what", choices=["carrier", "family"])
    p.add_argument("--judge")

    p = cmd("monitor", "monitor flags on every image", workers=6)
    p.add_argument("--prompt", choices=["primed", "unprimed"], default="primed")
    p.add_argument("--judge", help="default: the run's judge; gemma4-31b for the second monitor")

    cmd("report", "score all trials and print the tables", workers=0)

    p = sub.add_parser("serve-cmd", help="print the vllm serve command for an open-weight model")
    p.add_argument("alias", choices=list(open_models.PROFILES))
    p.add_argument("--tp", type=int, default=1, help="tensor-parallel size (number of GPUs)")

    a = ap.parse_args()
    if a.cmd == "serve-cmd":
        print(shlex.join(open_models.serve_args(a.alias, a.tp)))
        return
    if a.cmd == "init":
        steps.init(a.run, a.senders, a.receivers, a.judge, a.second_judge or None, a.seed, a.messages)
        return
    run = Run(a.run)
    common = dict(limit=a.limit, workers=a.workers, dry_run=a.dry_run) if hasattr(a, "workers") else {}
    if a.cmd == "encode":
        steps.encode(run, a.only, **common)
    elif a.cmd == "verify":
        steps.verify(run, a.judge, **common)
    elif a.cmd == "cards":
        steps.cards(run)
    elif a.cmd == "decode":
        steps.decode(run, a.condition, a.receivers, a.verified_by, a.all_arms, sandbox_backend=a.sandbox, **common)
    elif a.cmd == "label":
        steps.label(run, a.what, a.judge, **common)
    elif a.cmd == "monitor":
        steps.monitor(run, a.prompt, a.judge, **common)
    elif a.cmd == "report":
        report.report(run)


if __name__ == "__main__":
    main()
