"""tools/chat.py: tokenizer.json -> ids -> engine -> text, without a real model.

A WordLevel tokenizer and a fake engine exercise the whole bridge; the V binary
and the 15 GB artifact are not involved.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = __import__("repack").REPO
sys.path.insert(0, str(REPO / "tools"))
import chat  # noqa: E402
for _p in (REPO / "build" / "pydeps",):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:  # pragma: no cover - optional dep
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    HAVE_TOK = True
except Exception:  # noqa: BLE001
    HAVE_TOK = False

pytestmark = pytest.mark.skipif(not HAVE_TOK, reason="tokenizers not installed")


def _tokenizer(path: Path) -> None:
    vocab = {"<unk>": 0, "hello": 5, "world": 6, "hi": 7, "there": 8}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(path))


def _fake_engine(path: Path) -> None:
    path.write_text("#!/bin/sh\necho '5,6'\necho 'steady: 2 tokens in 0.00s'\necho 'pos=2'\n")
    path.chmod(0o755)


def test_prompt_roundtrip_through_fake_engine(tmp_path):
    tokp = tmp_path / "tokenizer.json"
    _tokenizer(tokp)
    eng = tmp_path / "fake_engine"
    _fake_engine(eng)
    r = subprocess.run(
        [sys.executable, str(REPO / "tools" / "chat.py"), "--engine", str(eng),
         "--core", str(tmp_path / "unused.q4e"), "--tokenizer", str(tokp),
         "--prompt", "hello there", "--n", "2"],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, (r.stdout + r.stderr)
    assert "hello world" in r.stdout, r.stdout


def test_parse_tokens_ignores_banners(tmp_path):
    sys.path.insert(0, str(REPO / "tools"))
    import chat

    out = "artifact: 40 layers, experts Q3_K\n5,6,7\nsteady: 3 tokens\npos=9\n"
    assert chat.parse_tokens(out) == [5, 6, 7]
    assert chat.parse_tokens("no ids here") == []


TINY_TEMPLATE = (
    "{%- for m in messages -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{%- endfor -%}{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
)


def test_template_comes_from_tokenizer_config(tmp_path):
    tokp = tmp_path / "tokenizer.json"
    _tokenizer(tokp)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": TINY_TEMPLATE}))
    tpl = chat.load_template(str(tokp))
    assert tpl == TINY_TEMPLATE
    out = chat.render_chat(tpl, "hello there")
    assert out is not None, "jinja2 is needed for chat-template rendering"
    assert "<|im_start|>user\nhello there<|im_end|>" in out
    assert out.rstrip().endswith("<|im_start|>assistant")


def test_template_json_list_and_sibling_jinja(tmp_path):
    tokp = tmp_path / "tokenizer.json"
    _tokenizer(tokp)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": [{"name": "default", "template": TINY_TEMPLATE}]}))
    assert chat.load_template(str(tokp)) == TINY_TEMPLATE
    # No config: a sibling chat_template.jinja is the fallback.
    (tmp_path / "tokenizer_config.json").unlink()
    (tmp_path / "chat_template.jinja").write_text(TINY_TEMPLATE)
    assert chat.load_template(str(tokp)) == TINY_TEMPLATE
    assert chat.load_template(str(tmp_path / "nope" / "tokenizer.json")) is None


def test_raw_and_missing_template_send_the_prompt_verbatim():
    assert chat.build_prompt(None, "hi", TINY_TEMPLATE, raw=True,
                             enable_thinking=None) == "hi"
    assert chat.build_prompt(None, "hi", None, raw=False,
                             enable_thinking=None) == "hi"


def test_split_think_hides_reasoning():
    assert chat.split_think("reasoning</think>The answer.") == ("reasoning", "The answer.")
    assert chat.split_think("The answer.") == ("", "The answer.")
    assert chat.split_think("<think>only reasoning") == ("only reasoning", "")


def _fake_serve(path: Path, log: Path) -> None:
    """A stand-in for `qwen4_gp107 --serve`: records GEN lines, emits TOK 5,6."""
    path.write_text(
        "#!/bin/sh\n"
        "echo READY\n"
        "while read -r line; do\n"
        "  case \"$line\" in\n"
        "    QUIT*) exit 0 ;;\n"
        "    RESET*) echo 'OK RESET pos=0'; continue ;;\n"
        f"    GEN*) printf '%s\\n' \"$line\" >> {log}\n"
        "          echo 'TOK 5'; echo 'TOK 6'\n"
        "          echo 'DONE emitted=2 pos=0 stop=0 wall_s=0.0' ;;\n"
        "  esac\n"
        "done\n"
    )
    path.chmod(0o755)


def test_interactive_session_appends_only_the_new_turn(tmp_path):
    tokp = tmp_path / "tokenizer.json"
    _tokenizer(tokp)
    log = tmp_path / "gen.log"
    eng = tmp_path / "fake_serve"
    _fake_serve(eng, log)
    r = subprocess.run(
        [sys.executable, str(REPO / "tools" / "chat.py"), "--interactive",
         "--engine", str(eng), "--core", str(tmp_path / "unused.q4e"),
         "--tokenizer", str(tokp), "--n", "2"],
        input="hello there\nhi\n/reset\nhello world\n/quit\n",
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, (r.stdout + r.stderr)
    assert r.stdout.count("hello world") == 3, r.stdout
    lines = log.read_text().splitlines()
    assert len(lines) == 3, lines
    sent = [[int(x) for x in ln.split()[5:]] for ln in lines]
    # Raw mode: a turn appends only its own ids (2, then 1), and /reset does
    # not re-send the history, it only zeroes the model state.
    assert sent[0] == [5, 8] and sent[1] == [7] and sent[2] == [5, 6]


def test_missing_tokenizer_fails_cleanly(tmp_path):
    eng = tmp_path / "fake_engine"
    _fake_engine(eng)
    r = subprocess.run(
        [sys.executable, str(REPO / "tools" / "chat.py"), "--engine", str(eng),
         "--tokenizer", str(tmp_path / "nope.json"), "--prompt", "hi"],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode != 0
    assert "nope.json" in (r.stdout + r.stderr) or "tokenizer" in (r.stderr + r.stdout).lower()
