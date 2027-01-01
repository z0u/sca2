"""Tests for `./go revise`: the prompt, the cut of the report, and the fallback between Modal environments. Nothing here touches the network."""

import urllib.error

import pytest

from tests.conftest import load_script

revise = load_script("revise")

RENDER = """# A report

The lede.

## Scope

Runs at eight seeds.

## Removal (E1)

Removal is high.

<figure class="report-figure"><img class="mini-themed-img-light" alt="Removal by dose." src="a.png">
<img class="mini-themed-img-dark" alt="Removal by dose." src="b.png">
<figcaption><p><strong>Removal by dose.</strong> One line per run.</p></figcaption></figure>

It stays high.

## Spill (E2)

Spill is low.
"""


def test_tics_quotes_both_lists_from_text_lint():
    text = (revise.ROOT / ".agents" / "skills" / "text-lint" / "SKILL.md").read_text()
    quoted = revise.tics(text)
    assert "Furthermore" in quoted
    assert "wart/wrinkle" in quoted
    assert "say it straight" not in quoted  # the trimming advice stays out


def test_system_prompt_puts_the_brief_first_and_the_glossary_last():
    prompt = revise.system_prompt("revise")
    assert prompt.startswith((revise.PROMPTS / "revise.md").read_text())
    assert prompt.index("# Primer on the series") < prompt.index("# House style: writing") < prompt.index("# Glossary")


def test_user_prompt_puts_the_report_before_the_text():
    prompt = revise.user_prompt("revise", "REPORT", "TEXT", whole=False)
    assert prompt.index("REPORT") < prompt.index("this section") < prompt.index("TEXT")


def test_section_matches_part_of_a_heading():
    assert revise.section(RENDER, "e2") == "## Spill (E2)\n\nSpill is low."
    assert revise.section(RENDER, "Scope").endswith("Runs at eight seeds.")


def test_section_names_the_headings_when_nothing_matches():
    with pytest.raises(SystemExit, match="Removal"):
        revise.section(RENDER, "E9")


def test_section_refuses_an_ambiguous_name():
    with pytest.raises(SystemExit, match="2 sections match"):
        revise.section(RENDER, "(E")


def test_figures_become_keep_markers():
    text = revise.keep_markers(revise.clean(RENDER))
    assert "[[KEEP 1: Removal by dose.]]" in text
    assert "<figure" not in text
    assert "It stays high." in text


def test_clean_keeps_one_copy_of_a_themed_image():
    text = revise.clean(RENDER)
    assert text.count("[Figure; alt text: Removal by dose.]") == 1


EVENTS = [
    {"choices": [{"delta": {"reasoning_content": "Think."}}]},
    {"choices": [{"delta": {"content": "## Spill"}}]},
    {"choices": [{"delta": {"content": " (E2)"}, "finish_reason": "stop"}]},
    {
        "choices": [],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 400}},
    },
]


@pytest.fixture
def proxy_token(monkeypatch):
    monkeypatch.setenv("MODAL_PROXY_ID", "wk-id")
    monkeypatch.setenv("MODAL_PROXY_SECRET", "ws-secret")


def test_call_collects_the_stream(proxy_token):
    result = revise.call([], 100, "high", find=lambda env: f"https://{env}", send=lambda url, body, key: EVENTS)
    assert (result.content, result.reasoning, result.finish, result.environment) == (
        "## Spill (E2)",
        "Think.",
        "stop",
        "dev",
    )
    assert result.cost == pytest.approx(600 * 1.40e-6 + 400 * 0.26e-6 + 100 * 4.40e-6)


def test_call_falls_back_to_main_when_dev_refuses(proxy_token):
    def send(url, body, key):
        if url == "https://dev":
            raise urllib.error.HTTPError(url, 402, "Payment Required", {}, None)  # ty: ignore[invalid-argument-type]
        return EVENTS

    result = revise.call([], 100, "high", find=lambda env: f"https://{env}", send=send)
    assert result.environment == "main"
    assert result.tried == ["dev: HTTP 402 Payment Required"]


def test_call_is_unavailable_when_every_environment_fails(proxy_token):
    def find(env):
        raise revise.Unavailable(f"no endpoint in {env}")

    with pytest.raises(revise.Unavailable, match="no endpoint in dev; no endpoint in main"):
        revise.call([], 100, "high", find=find, send=lambda url, body, key: EVENTS)


def test_call_needs_the_proxy_token(monkeypatch):
    monkeypatch.delenv("MODAL_PROXY_ID", raising=False)
    monkeypatch.delenv("MODAL_PROXY_SECRET", raising=False)
    with pytest.raises(revise.Unavailable, match="MODAL_PROXY_ID"):
        revise.call([], 100, "high", find=lambda env: "x", send=lambda url, body, key: EVENTS)


def test_body_caps_output_tokens(proxy_token):
    seen = {}

    def send(url, body, key):
        seen.update(body)
        return EVENTS

    revise.call([], 1234, "low", find=lambda env: "x", send=send)
    assert (seen["max_tokens"], seen["reasoning_effort"], seen["stream"]) == (1234, "low", True)


def test_main_marks_a_capped_response_and_exits_truncated(monkeypatch, tmp_path):
    monkeypatch.setattr(revise, "render", lambda report: RENDER)
    result = revise.Result(
        "## Spill (E2)\n\nHalf", "", {"prompt_tokens": 10, "completion_tokens": 5}, "length", "dev", 1.0
    )
    monkeypatch.setattr(revise, "call", lambda messages, max_tokens, effort: result)  # noqa: V107 — call's signature
    code = revise.main(["docs/x/report.py", "--section", "E2", "-o", str(tmp_path), "--max-tokens", "5"])
    assert code == revise.EXIT_TRUNCATED
    assert "TRUNCATED at 5 output tokens" in (tmp_path / "e2.revise.md").read_text()
    assert (tmp_path / "e2.revise.input.md").read_text() == "## Spill (E2)\n\nSpill is low."


def test_main_says_what_to_do_when_unavailable(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(revise, "render", lambda report: RENDER)

    def unavailable(messages, max_tokens, effort):  # noqa: V107 — call's signature
        raise revise.Unavailable("dev: HTTP 402 Payment Required")

    monkeypatch.setattr(revise, "call", unavailable)
    assert revise.main(["docs/x/report.py", "--critique", "-o", str(tmp_path)]) == revise.EXIT_UNAVAILABLE
    assert "tell the human" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
