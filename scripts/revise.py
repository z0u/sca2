#!/usr/bin/env python
"""Ask an outside model to revise a report's prose for readability, or to critique it (``./go revise``).

The model is GLM 5.4 on a Modal shared endpoint, which is pay-per-token: a section costs a cent or two, and a whole report a few cents more. A model from another family brings different blind spots from the Claude reviewers, which is the point of asking it. The pass runs before the human's paper round, so that round starts from cleaner text (see the ``science`` skill).

The report is rendered to Markdown first (``scripts/render_report.py``, through the shared render cache), so the model reads the numbers a reader sees. It never sees the template expressions behind them, so its revision is a draft for the lead to carry into ``report.py`` by hand, checking each change against the data. Figures and tables in the text to revise are replaced by ``[[KEEP n: caption]]`` markers, which the model copies through.

The prompt puts the fixed material first (the brief, a primer on the series, the ``writing`` skill, the writing tics from ``text-lint``, and the glossary), then the whole report, then the text to revise, so that calls can share a cached prefix. The shared pool spreads calls over replicas, so a cache hit is luck, and worth about a cent.

The endpoint is looked up by name in each Modal environment in turn, ``dev`` first. A lookup or call that fails moves on to the next one, and when all fail the command exits with ``EXIT_UNAVAILABLE`` and says why, so the caller can carry on without the pass. The response streams, so a long call isn't dropped by an idle proxy. Output tokens are capped (``--max-tokens``), in case the model loops; a capped response is kept, marked, and exits with ``EXIT_TRUNCATED``.

Needs ``MODAL_PROXY_ID`` and ``MODAL_PROXY_SECRET`` (a Modal proxy token with access to the environments), and Modal credentials for the lookup.

The endpoint is a shared one, with nothing running between calls. To create it in another environment (the repo's ``modal`` is too old for the ``--shared`` flag)::

    uv run --with 'modal[api-proxy-support]==1.6.4' python -m mini._modal_cli endpoint create --shared --model zai-org/GLM-5.4 --name glm-5-4 -e dev

The prompts are in ``scripts/revise_prompts/``: the two briefs, and a primer on the series vocabulary that keeps the model from asking for it to be defined.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
PROMPTS = Path(__file__).parent / "revise_prompts"
ENDPOINT = "glm-5-4"
MODEL = "zai-org/GLM-5.4"
ENVIRONMENTS = ("dev", "main")
PRICE = {"input": 1.40e-6, "cached": 0.26e-6, "output": 4.40e-6}  # USD per token, Modal's Model API prices
MAX_TOKENS = {"section": 24_000, "report": 64_000}  # output cap, reasoning included
TIMEOUT = 1200  # seconds for one call
MODAL_CLI = ["uv", "run", "-q", "--with", "modal[api-proxy-support]==1.6.4", "python", "-m", "mini._modal_cli"]
EXIT_UNAVAILABLE, EXIT_TRUNCATED = 3, 4

FIGURE_RE = re.compile(r"<figure\b.*?</figure>", re.DOTALL)
DARK_IMG_RE = re.compile(r'<img[^>]*class="[^"]*-dark"[^>]*>')
IMG_RE = re.compile(r'<img[^>]*?\balt="([^"]*)"[^>]*>', re.DOTALL)
MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
HEADING_RE = re.compile(r"^(#{1,3}) (.+)$", re.MULTILINE)


class Unavailable(Exception):
    """No environment could serve the call; the message says why for each one tried."""


# Prompt


def tics(text_lint: str) -> str:
    """The lists of writing tics and body metaphors from the ``text-lint`` skill, for the prompt.

    Only these lists: the rest of that skill asks for trimming, which made the revisions terser than wanted.
    """
    lists = re.findall(
        r"(These are verbal/writing tics.*?</anti-example list>|No body metaphors.*?</anti-example list>)",
        text_lint,
        re.DOTALL,
    )
    if len(lists) != 2:
        raise ValueError("text-lint no longer has the two lists of tics this prompt quotes; update revise.tics")
    return "\n\n".join(lists)


def strip_front_matter(text: str) -> str:
    return re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)


def system_prompt(mode: str) -> str:
    skills = ROOT / ".agents" / "skills"
    return "\n\n".join(
        [
            (PROMPTS / f"{mode}.md").read_text(),
            (PROMPTS / "primer.md").read_text(),
            "# House style: writing\n\n" + strip_front_matter((skills / "writing" / "SKILL.md").read_text()),
            "# House style: writing tics\n\n" + tics((skills / "text-lint" / "SKILL.md").read_text()),
            "# Glossary\n\n" + (ROOT / "docs" / "glossary.md").read_text(),
        ]
    )


def user_prompt(mode: str, report: str, target: str, whole: bool) -> str:
    ask = {"revise": "Please revise", "critique": "Please read"}[mode]
    what = "the whole report" if whole else "this section"
    return f"Here is the whole report, for context.\n\n<report>\n{report}\n</report>\n\n{ask} {what} for readability.\n\n<text>\n{target}\n</text>"


# The report as Markdown


def clean(markdown: str) -> str:
    """The rendered Markdown with images reduced to their alt text, and one copy of each themed image."""
    text = DARK_IMG_RE.sub("", markdown)
    text = IMG_RE.sub(lambda m: f"[Figure; alt text: {m.group(1)}]", text)
    text = MD_IMG_RE.sub(lambda m: f"[Figure; alt text: {m.group(1)}]", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def keep_markers(text: str) -> str:
    """*text* with each figure or table replaced by a numbered ``[[KEEP n: caption]]`` marker."""
    counter = iter(range(1, 10_000))

    def marker(m: re.Match[str]) -> str:
        caption = re.search(r"<strong>(.*?)</strong>", m.group(0), re.DOTALL)
        label = " ".join(caption.group(1).split()) if caption else "figure"
        return f"[[KEEP {next(counter)}: {label}]]"

    return FIGURE_RE.sub(marker, text)


def section(markdown: str, name: str) -> str:
    """The ``##`` section whose heading contains *name* (case-insensitive), up to the next ``##`` heading."""
    headings = [m for m in HEADING_RE.finditer(markdown) if len(m.group(1)) == 2]
    hits = [m for m in headings if name.casefold() in m.group(2).casefold()]
    if len(hits) != 1:
        known = "\n".join(f"  {m.group(2)}" for m in headings)
        problem = "no section matches" if not hits else f"{len(hits)} sections match"
        raise SystemExit(f"revise: {problem} {name!r}; the sections are:\n{known}")
    start = hits[0].start()
    later = [m.start() for m in headings if m.start() > start]
    return markdown[start : later[0] if later else None].strip()


def render(report: Path) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.md"
        cmd = ["uv", "run", "-q", str(ROOT / "scripts" / "render_report.py"), str(report), "-o", str(out)]
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        return out.read_text()


# The call


@dataclass
class Result:
    content: str
    reasoning: str
    usage: dict
    finish: str | None
    environment: str
    seconds: float
    tried: list[str] = field(default_factory=list)

    @property
    def cost(self) -> float:
        cached = (self.usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        fresh = self.usage.get("prompt_tokens", 0) - cached
        return (
            fresh * PRICE["input"] + cached * PRICE["cached"] + self.usage.get("completion_tokens", 0) * PRICE["output"]
        )


def lookup(environment: str) -> str:
    """The URL of the endpoint in *environment*, from Modal's CLI."""
    cmd = [*MODAL_CLI, "endpoint", "info", ENDPOINT, "-e", environment]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    url = re.search(r"URL:\s+(https://\S+)", out.stdout)
    if out.returncode or not url:
        detail = " ".join((out.stderr or out.stdout).split())[-200:]
        raise Unavailable(f"no endpoint {ENDPOINT!r} in {environment}: {detail}")
    return url.group(1)


def stream(url: str, body: dict, key: str) -> Iterator[dict]:
    """The decoded server-sent events of one streamed chat completion."""
    request = urllib.request.Request(
        f"{url}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        for raw in response:
            line = raw.decode().strip()
            if line.startswith("data:") and line != "data: [DONE]":
                yield json.loads(line[5:])


def collect(events: Iterable[dict]) -> tuple[str, str, dict, str | None]:
    content, reasoning, usage, finish = [], [], {}, None
    for event in events:
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
            finish = choice.get("finish_reason") or finish
    return "".join(content), "".join(reasoning), usage, finish


def call(
    messages: list[dict],
    max_tokens: int,
    effort: str,
    find: Callable[[str], str] = lookup,
    send: Callable[[str, dict, str], Iterable[dict]] = stream,
) -> Result:
    """One completion from the first environment that serves it; ``Unavailable`` if none does."""
    key = f"{os.environ.get('MODAL_PROXY_ID', '')}.{os.environ.get('MODAL_PROXY_SECRET', '')}"
    if key == ".":
        raise Unavailable("MODAL_PROXY_ID and MODAL_PROXY_SECRET are not set")
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "temperature": 0.6,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    tried = []
    for environment in ENVIRONMENTS:
        start = time.monotonic()
        try:
            content, reasoning, usage, finish = collect(send(find(environment), body, key))
        except Unavailable as e:
            tried.append(str(e))
        except urllib.error.HTTPError as e:  # 401/403 without access, 402/429 out of credits or rate-limited, 5xx
            tried.append(f"{environment}: HTTP {e.code} {e.reason}")
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            tried.append(f"{environment}: {e}")
        else:
            return Result(content, reasoning, usage, finish, environment, time.monotonic() - start, tried)
    raise Unavailable("; ".join(tried))


# Command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="./go revise", description=__doc__.split("\n\n")[0])
    parser.add_argument("report", type=Path, help="a report (.py) or Markdown page under docs/")
    parser.add_argument(
        "--section", help="revise one ## section, named by a part of its heading (e.g. E2); default: the whole report"
    )
    parser.add_argument("--critique", action="store_true", help="list readability findings instead of revising")
    parser.add_argument("-o", "--out", type=Path, help="output directory (default: .mini/revise/<report>/)")
    parser.add_argument(
        "--effort", choices=("low", "high", "max"), default="high", help="reasoning effort (default: high)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="cap on output tokens, reasoning included (default: 24000 for a section, 64000 for a whole report)",
    )
    args = parser.parse_args(argv)

    mode = "critique" if args.critique else "revise"
    report = args.report.resolve()
    key = report.parent.name if report.name == "report.py" else report.stem
    out_dir = args.out or ROOT / ".mini" / "revise" / key
    markdown = clean(render(report))
    whole = args.section is None
    target = keep_markers(markdown if whole else section(markdown, args.section))
    name = "report" if whole else re.sub(r"\W+", "-", args.section.casefold()).strip("-")
    messages = [
        {"role": "system", "content": system_prompt(mode)},
        {"role": "user", "content": user_prompt(mode, markdown, target, whole)},
    ]
    max_tokens = args.max_tokens or MAX_TOKENS["report" if whole else "section"]

    try:
        result = call(messages, max_tokens, args.effort)
    except Unavailable as e:
        print(
            f"revise: GLM is unavailable ({e}).\nCarry on without this pass, and tell the human it was skipped and why.",
            file=sys.stderr,
        )
        return EXIT_UNAVAILABLE

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{name}.{mode}"
    truncated = result.finish == "length"
    text = result.content + (f"\n\n<!-- TRUNCATED at {max_tokens} output tokens -->\n" if truncated else "")
    Path(f"{stem}.md").write_text(text)
    Path(f"{stem}.input.md").write_text(target)
    Path(f"{stem}.reasoning.md").write_text(result.reasoning)
    meta = {
        "model": MODEL,
        "environment": result.environment,
        "effort": args.effort,
        "usage": result.usage,
        "finish": result.finish,
        "seconds": round(result.seconds, 1),
        "cost_usd": round(result.cost, 4),
        "skipped": result.tried,
    }
    Path(f"{stem}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    if result.tried:
        print(f"revise: fell back to {result.environment} ({'; '.join(result.tried)})", file=sys.stderr)
    print(f"{stem}.md  ({result.environment}, {result.seconds:.0f} s, ${result.cost:.3f})")
    if truncated:
        print(f"revise: the response hit the cap of {max_tokens} output tokens and is incomplete", file=sys.stderr)
        return EXIT_TRUNCATED
    return 0


if __name__ == "__main__":
    sys.exit(main())
