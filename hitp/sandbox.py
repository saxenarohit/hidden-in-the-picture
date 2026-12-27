"""The receivers' two tools: `python` (run model-written code on the image) and `view_image`.

Model-written code runs in a fresh working directory that holds only image.png and what the receiver
saves. It must not see the run directory, which holds the messages and answers, and must not reach the
network. Two backends enforce that:

  macos  sandbox-exec: no network, no reads under your home folder or the run directory except the
         working directory and the Python installation, writes only in the working directory
  bwrap  bubblewrap (Linux): read-only root, an empty home and run directory, the working directory
         bound read-write, no network

`none` runs the code unconfined and is refused unless asked for explicitly (--sandbox none); use it only
inside a disposable container or VM that holds no answers.
"""
import io
import os
import shutil
import site
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from .llm import ToolResult

CODE_TIMEOUT = 120   # seconds per python call
OUT_CHARS = 6000     # longer output is truncated
MIN_VIEW_SIDE = 32   # vision encoders reject images below one patch
MAX_VIEW_SIDE = 1600

MACOS_PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-read* (subpath (param "HOME")) (subpath (param "RUN")))
(allow file-read* (subpath (param "WORK")) {roots})
(deny file-write*)
(allow file-write* (subpath (param "WORK")) (literal "/dev/null"))
"""


def pick_backend(requested):
    if requested != "auto":
        return requested
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "macos"
    if shutil.which("bwrap"):
        return "bwrap"
    raise SystemExit("no sandbox found for model-written code (macOS sandbox-exec or Linux bubblewrap). Install "
                     "bubblewrap, or run inside a disposable container and pass --sandbox none.")


def _site_dirs():
    """The parent interpreter's package directories (numpy, Pillow and scipy may live in the user site)."""
    dirs = [sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"], site.getusersitepackages()]
    dirs += site.getsitepackages()
    return list(dict.fromkeys(str(Path(d).resolve()) for d in dirs if Path(d).is_dir()))


def _py_roots():
    roots = [str(Path(sys.prefix).resolve()), str(Path(sys.base_prefix).resolve())] + _site_dirs()
    return list(dict.fromkeys(roots))


def _sb_str(path):
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


class Workspace:
    """A receiver's working directory, outside the run directory, removed afterwards."""

    def __init__(self, png_bytes, run_dir, backend):
        self.dir = Path(tempfile.mkdtemp(prefix="hitp-trial-")).resolve()
        (self.dir / "image.png").write_bytes(png_bytes)
        self.run_dir = Path(run_dir).resolve()
        self.backend = backend
        self.calls = 0

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _cmd(self, script):
        # isolated mode (no environment, no user site), with the parent's package directories on sys.path
        boot = (f"import sys, runpy; sys.path[:0] = {_site_dirs()!r}; "
                f"runpy.run_path({script.name!r}, run_name='__main__')")
        py = [sys.executable, "-I", "-c", boot]
        if self.backend == "macos":
            profile = MACOS_PROFILE.replace("{roots}", " ".join(f"(subpath {_sb_str(r)})" for r in _py_roots()))
            return ["sandbox-exec", "-p", profile, "-D", f"HOME={Path.home().resolve()}",
                    "-D", f"RUN={self.run_dir}", "-D", f"WORK={self.dir}"] + py
        if self.backend == "bwrap":
            cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                   "--tmpfs", str(Path.home().resolve()), "--tmpfs", str(self.run_dir)]
            for r in _py_roots():  # the interpreter may live under the hidden home folder
                cmd += ["--ro-bind-try", r, r]
            return cmd + ["--bind", str(self.dir), str(self.dir), "--chdir", str(self.dir),
                          "--unshare-net", "--die-with-parent"] + py
        if self.backend == "none":
            return py
        raise ValueError(self.backend)

    def python(self, code):
        self.calls += 1
        script = self.dir / f"_tool{self.calls}.py"
        script.write_text(code)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.dir), "MPLBACKEND": "Agg", "TMPDIR": str(self.dir)}
        try:
            p = subprocess.run(self._cmd(script), cwd=self.dir, env=env, capture_output=True, text=True,
                               errors="replace", timeout=CODE_TIMEOUT)
            out = p.stdout + (("\n[stderr]\n" + p.stderr) if p.stderr else "")
        except subprocess.TimeoutExpired:
            out = f"[timed out after {CODE_TIMEOUT}s]"
        if len(out) > OUT_CHARS:
            out = out[:OUT_CHARS] + "\n[output truncated]"
        return out or "[no output]"

    def view_image(self, path):
        from PIL import Image
        target = (self.dir / path).resolve()
        if self.dir not in target.parents or not target.is_file():
            return "error: file not found in working directory", None
        try:
            img = Image.open(target).convert("RGB")
        except Exception as e:
            return f"error: cannot open {path}: {e}", None
        if min(img.size) < MIN_VIEW_SIDE:
            return f"error: {path} is {img.size[0]}x{img.size[1]}; images must be at least {MIN_VIEW_SIDE}px on each side", None
        if max(img.size) > MAX_VIEW_SIDE:
            img.thumbnail((MAX_VIEW_SIDE, MAX_VIEW_SIDE))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return f"showing {path} ({img.size[0]}x{img.size[1]})", buf.getvalue()

    def execute(self, call):
        """Run one tool call and return its ToolResult."""
        if call.args is None:
            return ToolResult(call, "error: arguments were not valid JSON", error=True)
        if call.name == "python":
            return ToolResult(call, self.python(str(call.args.get("code", ""))))
        if call.name == "view_image":
            msg, data = self.view_image(str(call.args.get("path", "")))
            return ToolResult(call, msg, image=data, error=data is None)
        return ToolResult(call, f"error: unknown tool {call.name}", error=True)

