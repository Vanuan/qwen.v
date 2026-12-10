#!/usr/bin/env python3
"""Minimal tokenizer bridge: prompt -> chat template -> token IDs -> engine -> text.

The V binary stays dependency-free (no JSON parsing at runtime); this script is
the only Python in the live loop.

  tools/chat.py --tokenizer /models/Qwen4/tokenizer.json --prompt "Hello" --n 64
  printf 'Hello\\nHi\\n' | tools/chat.py --tokenizer /models/Qwen4/tokenizer.json
  tools/chat.py --tokenizer ... --core .../qwen4_core.q4e --interactive

By default the prompt is rendered with the model's official chat template, read
from `tokenizer_config.json` (`chat_template`, string or named list) next to the
tokenizer, or a sibling `chat_template.jinja`. Rendering needs `jinja2`; without
it (or without a template / with `--raw`) the prompt is sent verbatim.

`--interactive` keeps one `--serve` process alive and appends only the new turn
to the model state (the KV cache / GDN recurrence carries over), so a
conversation never reloads the 15.4 GiB artifact. `/reset` in that mode zeroes
the recurrent state and re-prefills the whole history.

The engine stops at `<|endoftext|>`/`<|im_end|>` (`--no-stop` disables that),
and the `<think>` block is hidden unless `--show-think` is given.

`tokenizers` is not a hard dependency of the repo; install it locally with
`pip install --target build/pydeps tokenizers`.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "pydeps"))

# config.json eos_token_id and the tokenizer's <|im_end|>.
EOS_IDS = (248044, 248046)
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

# Jinja tags from HF that only mark a span for the assistant-tokens mask; they
# are not content and plain jinja2 rejects them.
_GENERATION_TAGS = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")


def load_tokenizer(path: str):
    try:
        from tokenizers import Tokenizer
    except ImportError as e:  # pragma: no cover - optional dep
        raise SystemExit(
            "needs `tokenizers`: pip install --target build/pydeps tokenizers"
        ) from e
    p = Path(path)
    if p.is_dir():
        p = p / "tokenizer.json"
    if not p.exists():
        raise SystemExit(f"tokenizer not found: {p}")
    return Tokenizer.from_file(str(p))


def load_template(tokenizer_path: str, explicit: str | None = None) -> str | None:
    """The checkpoint's chat template: tokenizer_config.json, else *.jinja."""
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise SystemExit(f"chat template not found: {p}")
        if p.suffix == ".json":
            data = json.loads(p.read_text())
            return _template_from_config(data)
        return p.read_text()
    tok = Path(tokenizer_path)
    d = tok if tok.is_dir() else tok.parent
    cfg = d / "tokenizer_config.json"
    if cfg.exists():
        try:
            found = _template_from_config(json.loads(cfg.read_text()))
        except (OSError, json.JSONDecodeError):
            found = None
        if found:
            return found
    for name in ("chat_template.jinja", "chat_template.j2"):
        p = d / name
        if p.exists():
            return p.read_text()
    return None


def _template_from_config(data: dict) -> str | None:
    ct = data.get("chat_template")
    if isinstance(ct, str) and ct.strip():
        return ct
    if isinstance(ct, list):
        named = [e for e in ct if isinstance(e, dict) and e.get("template")]
        for want in ("default", "chatml", None):
            for e in named:
                if e.get("name") == want:
                    return e["template"]
    return None


def render_chat(template: str, messages, enable_thinking: bool | None = None) -> str | None:
    """Render messages (with the generation prompt); None if jinja2 is absent.

    `messages` is a list of {role, content[, reasoning_content]}, or a single
    prompt string (shorthand for one user turn).
    """
    try:
        import jinja2
    except ImportError:  # pragma: no cover - optional dep
        return None

    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]

    def _raise(message: str):
        raise ValueError(message)

    env = jinja2.Environment()
    env.globals["raise_exception"] = _raise
    if "tojson" not in env.filters:  # pragma: no cover - jinja2 >= 2.9 has it
        env.filters["tojson"] = json.dumps
    tpl = env.from_string(_GENERATION_TAGS.sub("", template))
    return tpl.render(
        messages=messages,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        tools=None,
    )


def split_think(text: str) -> tuple[str, str]:
    """(reasoning, answer). The generation prompt opens `<think>`, so the model
    continues the reasoning and closes it before the answer."""
    head, sep, tail = text.partition(THINK_CLOSE)
    if sep:
        return head.strip(), tail.strip()
    if text.lstrip().startswith(THINK_OPEN):
        return text.lstrip()[len(THINK_OPEN):].strip(), ""
    return "", text.strip()


def parse_tokens(stdout: str) -> list[int]:
    """The engine prints the generated ids on the first digit-only line."""
    for line in stdout.splitlines():
        if line and all(c.isdigit() or c == "," for c in line):
            return [int(x) for x in line.split(",") if x]
    return []


def build_prompt(tok, prompt: str, template: str | None, *, raw: bool,
                 enable_thinking: bool | None) -> str:
    if raw or not template:
        return prompt
    rendered = render_chat(template, prompt, enable_thinking)
    if rendered is None:  # no jinja2
        return prompt
    return rendered


def generate(engine: str, core: str, tok, prompt: str, n: int,
             theta: float | None = None, *, template: str | None = None,
             raw: bool = False, enable_thinking: bool | None = None,
             stop: bool = True, gguf: bool = False, engram: str | None = None,
             ctx: int = 4096) -> tuple[str, list[int]]:
    text = build_prompt(tok, prompt, template, raw=raw, enable_thinking=enable_thinking)
    ids = tok.encode(text).ids
    if not ids:
        return "", []
    if gguf:
        # --gguf-gen <model.gguf> <id,...> <n> [engram| -] [ctx]; greedy.
        cmd = [engine, "--gguf-gen", core, ",".join(map(str, ids)), str(n),
               engram or "-", str(ctx)]
    else:
        cmd = [engine, "--gen", core, ",".join(map(str, ids)), str(n), "0",
               str(theta or 0), "1" if stop else "0"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr.strip() or r.stdout.strip())
    if gguf:
        # --gguf-gen prints one `TOK <id>` line per generated token.
        toks = [int(ln[4:]) for ln in r.stdout.splitlines() if ln.startswith("TOK ")]
    else:
        toks = parse_tokens(r.stdout)
    for i, t in enumerate(toks):
        if t in EOS_IDS:
            toks = toks[:i]
            break
    return tok.decode(toks), toks


class ServeSession:
    """One long-lived `--serve` process; turns append only their delta tokens.

    The first turn sends the full rendered prompt. Later turns send
    `\\n<|im_start|>user\\n…<|im_end|>\\n<|im_start|>assistant\\n<think>` — exactly
    the fragment the template would emit for the next turn — so the model's KV
    cache and GDN state are reused instead of re-prefilled. `/reset` zeroes the
    state and re-renders the whole history through the template.
    """

    def __init__(self, engine: str, core: str, tok, template: str | None, n: int,
                 *, raw: bool = False, enable_thinking: bool | None = None,
                 stop: bool = True, threads: int | None = None,
                 gguf: bool = False, engram: str | None = None, ctx: int = 4096):
        self.tok = tok
        self.template = template
        self.n = n
        self.raw = raw or template is None
        self.enable_thinking = enable_thinking
        self.stop = stop
        self.messages: list[dict] = []
        self.first = True
        if gguf:
            cmd = [engine, "--gguf-serve", core, engram or "-",
                   str(threads or 6), str(ctx)]
        else:
            cmd = [engine, "--serve", core]
            if threads:
                cmd.append(str(threads))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        self._wait_ready()

    # -- engine plumbing --------------------------------------------------
    def _wait_ready(self) -> None:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise SystemExit("serve exited during startup")
            if line.startswith("READY"):
                return

    def _send(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _read_result(self) -> tuple[list[int], int]:
        toks: list[int] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise SystemExit("serve exited mid-generation")
            line = line.rstrip("\n")
            if line.startswith("TOK "):
                toks.append(int(line[4:]))
            elif line.startswith("DONE"):
                fields = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
                return toks, int(fields.get("stop", 0))
            elif line.startswith("ERR"):
                raise SystemExit(line)

    def reset(self) -> None:
        self._send("RESET")
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise SystemExit("serve exited during reset")
            if line.startswith("OK") or line.startswith("ERR"):
                break
        self.first = True

    def close(self) -> None:
        try:
            self._send("QUIT")
            self.proc.wait(timeout=30)
        except Exception:  # noqa: BLE001 - teardown must never raise
            self.proc.kill()

    # -- conversation ------------------------------------------------------
    def _delta_text(self, prompt: str) -> str:
        if self.raw:
            return prompt
        if self.first:
            self.first = False
            return render_chat(self.template, [{"role": "user", "content": prompt}],
                               self.enable_thinking)
        head = "\n<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
        return head + ("<think></think>" if self.enable_thinking is False else "<think>")

    def turn(self, prompt: str) -> tuple[str, list[int]]:
        text = self._delta_text(prompt)
        ids = self.tok.encode(text).ids
        if ids:
            self._send(f"GEN {self.n} 0 0 {1 if self.stop else 0} "
                       + " ".join(map(str, ids)))
            toks, _stop = self._read_result()
        else:
            toks, _stop = [], 0
        reasoning, answer = split_think(self.tok.decode(toks))
        if not self.raw:
            self.messages.append({"role": "user", "content": prompt})
            msg = {"role": "assistant", "content": answer}
            if reasoning:
                msg["reasoning_content"] = reasoning
            self.messages.append(msg)
        return answer, toks, reasoning


def emit_turn(reasoning: str, answer: str, show_think: bool, n: int) -> None:
    if show_think and reasoning:
        print(f"<think>{reasoning}</think>", flush=True)
    if answer:
        print(answer, flush=True)
    elif reasoning:
        print(f"(no answer yet: still thinking after {n} tokens; "
              "raise --n or pass --no-think)", file=sys.stderr)


def run_interactive(a, tok, template) -> int:
    session = ServeSession(a.engine, a.core, tok, template, a.n, raw=a.raw,
                           enable_thinking=False if a.no_think else None,
                           stop=not a.no_stop, threads=a.threads,
                           gguf=a.gguf, engram=a.engram, ctx=a.ctx)
    prompts = [a.prompt] if a.prompt is not None else None
    try:
        if prompts is None:
            prompts = sys.stdin
            for raw_line in prompts:
                line = raw_line.rstrip("\n")
                if not line.strip():
                    continue
                if line.strip() in ("/quit", "/exit"):
                    break
                if line.strip() == "/reset":
                    session.reset()
                    continue
                answer, _, reasoning = session.turn(line)
                emit_turn(reasoning, answer, a.show_think, a.n)
        else:
            answer, _, reasoning = session.turn(prompts[0])
            emit_turn(reasoning, answer, a.show_think, a.n)
    finally:
        session.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=str(REPO / "bin" / "qwen4_gp107"))
    ap.add_argument("--core", default=str(REPO / "build" / "full" / "qwen4_core.q4e"))
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt", default=None, help="one prompt; default: stdin lines")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--template", default=None,
                    help="chat_template.jinja or tokenizer_config.json")
    ap.add_argument("--raw", action="store_true", help="send the prompt verbatim")
    ap.add_argument("--no-think", action="store_true",
                    help="render with enable_thinking=False (no reasoning block)")
    ap.add_argument("--show-think", action="store_true", help="print the reasoning block")
    ap.add_argument("--no-stop", action="store_true",
                    help="keep generating after eos/<|im_end|>")
    ap.add_argument("--interactive", action="store_true",
                    help="keep one --serve process; /reset and /quit on stdin")
    ap.add_argument("--threads", type=int, default=None,
                    help="with --interactive: AVX2 expert threads (default 6)")
    ap.add_argument("--gguf", action="store_true",
                    help="drive the GGUF engine (--gguf-gen / --gguf-serve) instead of .q4e")
    ap.add_argument("--engram", default=None,
                    help="engram/Layer-1 PLE file for --gguf (Q4_0 .bin or Q8_0 .gguf)")
    ap.add_argument("--ctx", type=int, default=4096,
                    help="with --gguf: context capacity")
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    template = load_template(a.tokenizer, a.template)
    if template is None and not a.raw:
        print("no chat template found; sending prompts verbatim (--raw behaviour)",
              file=sys.stderr)

    if a.interactive:
        return run_interactive(a, tok, template)

    thinking = False if a.no_think else None
    prompts = [a.prompt] if a.prompt is not None else [ln.rstrip("\n") for ln in sys.stdin]
    for p in prompts:
        if not p.strip():
            continue
        text, _ = generate(a.engine, a.core, tok, p, a.n, a.theta, template=template,
                           raw=a.raw, enable_thinking=thinking, stop=not a.no_stop,
                           gguf=a.gguf, engram=a.engram, ctx=a.ctx)
        reasoning, answer = split_think(text)
        emit_turn(reasoning, answer, a.show_think, a.n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
