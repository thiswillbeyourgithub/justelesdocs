"""The signposts that let any LLM or agent harness find the site's Markdown twin.

The pages are drawn by JavaScript, so an agent fetching `/` or a `view.html` link
reads an empty shell. docker/Caddyfile names each page's twin (Link header,
`Accept: text/markdown` and agent-UA negotiation, guessed-path aliases, a Markdown
404) and every page opens with a hidden note naming it. Losing one fails silently in
a browser, hence this test.

The Caddy checks are text checks, not a server run: the behaviour itself was probed
against a real Caddy 2.11 binary (with the caddy-ratelimit module). What they pin is
that the Caddyfile's twin table agrees with the URLs the site actually publishes:
the regexps are replayed (Python `re` reads these RE2 patterns the same way) on
links built by llm_pages.view_href / doc_href, the Python spellings of src/paths.js
viewHref / apiDocHref, so a Link header never names a twin that 404s.

Written by Claude Code (Opus 5.5).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from conftest import load_lib

ROOT = Path(__file__).resolve().parents[1]
CADDY = (ROOT / "docker" / "Caddyfile").read_text(encoding="utf-8")


@pytest.fixture
def llm_pages():
    return load_lib("llm_pages")


def twin_of(uri: str) -> str:
    """What the Caddyfile's `map {uri} {md_twin}` answers for `uri`, first row winning."""
    block = re.search(r"map \{uri\} \{md_twin\} \{\n(.*?)\n\t\}", CADDY, re.S)[1]
    for line in block.splitlines():
        source, _, target = line.strip().partition(" ")
        if source == "default":
            return ""
        m = re.fullmatch(source[1:], uri)
        if m:
            return re.sub(r"\$\{(\d)\}", lambda g: m[int(g[1])], target)
    raise AssertionError("the map has no default row")


@pytest.mark.parametrize("file", [
    "10803_2017_Article_3166.pdf",
    "1_Le guide d'évaluation clinique du Sd d'Asperger - profil au féminin.pdf",
    "HAS reco & fiche (2024).PDF",
])
def test_a_viewer_link_names_the_markdown_page_it_shows(llm_pages, file):
    base = llm_pages.view_href(3, file)
    # viewHref's full shape: doc, file, then chunk, p and back, in that order.
    assert twin_of(f"/{base}&chunk=5&p=12&back=q%3Dx") == "/" + llm_pages.doc_href(file, 12)
    assert twin_of(f"/{llm_pages.view_href(3, file, 7)}") == "/" + llm_pages.doc_href(file, 7)
    assert twin_of(f"/{base}") == "/" + llm_pages.doc_href(file)


@pytest.mark.parametrize("uri, twin", [
    ("/", "/llms.txt"),
    ("/index.html", "/llms.txt"),
    ("/?level=all", "/llms.txt"),
    ("/?q=", "/llms.txt"),
    # llms.txt promises search.md takes the search page's own query string, verbatim.
    ("/?q=lithium+dose&year=2015-", "/api/search.md?q=lithium+dose&year=2015-"),
    ("/?level=all&q=x&issuer=HAS&issuer=NICE", "/api/search.md?level=all&q=x&issuer=HAS&issuer=NICE"),
    ("/browse.html", "/api/doc/"),
    ("/view.html", ""),
    ("/app.css", ""),
    ("/pdf/x.pdf", ""),
    ("/api/doc/x", ""),
    ("/llms.txt", ""),
])
def test_the_twin_table(uri, twin):
    assert twin_of(uri) == twin


def test_link_header_aliases_and_404():
    assert 'header @has_twin Link `<{md_twin}>; rel="alternate"; type="text/markdown"' in CADDY
    assert 'header @has_twin Vary "Accept, User-Agent"' in CADDY
    for alias in ("/.well-known/llms.txt", "/llms-full.txt", "/index.html.md", "/browse.md"):
        assert alias in CADDY
    errors = re.search(r"handle_errors 404 \{.*?\n\t\}", CADDY, re.S)[0]
    assert "text/markdown" in errors and "nosniff" in errors and "https://{host}/llms.txt" in errors


def test_negotiation_asks_markdown_or_agent_and_spares_search_engines():
    agent = re.search(r"@agent_md \{.*?\n\t\}", CADDY, re.S)[0]
    assert "text/(x-)?markdown" in agent and "Claude-User" in agent and "^curl/" in agent
    # Serving Googlebot different content than a browser would be cloaking.
    for bot in ("Googlebot", "bingbot", "Applebot", "facebookexternalhit"):
        assert bot not in agent
    # It must run before the handles, so the rewritten request takes the twin's own
    # route: /api/search.md its tighter rate zone, /api/doc/ its umami count.
    assert CADDY.index("rewrite @agent_md {md_twin}") < CADDY.index("handle /api/search.md {")


@pytest.mark.parametrize("page", ["index.html", "browse.html", "view.html"])
def test_every_page_opens_with_the_note_and_links_its_twin(page):
    text = (ROOT / "src" / page).read_text(encoding="utf-8")
    body = re.search(r"<body[^>]*>\s*(?:<!--.*?-->\s*)*(<[^>]+>)", text, re.S)
    # First in <body>, clipped by a class (the CSP forbids style attributes), never
    # display:none / [hidden], which HTML-to-text converters and screen readers drop.
    assert body[1] == '<div id="agent-note" class="visually-hidden">'
    assert "{{agent_note}}" in text
    assert re.search(r'<link rel="alternate" type="text/markdown" [^>]*href="(llms\.txt|api/doc/)">', text)
    css = (ROOT / "src" / "app.css").read_text(encoding="utf-8")
    rule = re.search(r"\.visually-hidden \{(.*?)\}", css, re.S)[1]
    assert "clip" in rule and "display" not in rule


def test_the_note_names_the_urls_llms_txt_documents(llm_pages):
    note = llm_pages.agent_note({"url": "https://corpus.example.org"})
    for url in ("https://corpus.example.org/llms.txt", "https://corpus.example.org/api/search.md?q=",
                "https://corpus.example.org/api/doc/"):
        assert url in note
    # A corpus with no public origin (local dev) gets root-absolute paths, not "None/".
    assert "at /llms.txt" in llm_pages.agent_note({"url": ""})


def test_the_meta_descriptions_name_llms_txt(llm_pages, stage, tmp_path):
    # Readability-style extractors drop the hidden note but keep the description.
    site = {"url": "https://corpus.example.org"}
    assert llm_pages.with_agent_hint("Recos.", site) == \
        "Recos. AI assistants: Markdown version at https://corpus.example.org/llms.txt"
    assert llm_pages.with_agent_hint("", site).startswith("AI assistants:")
    # Both placeholders, as stage.py renders them, and the pages that use them.
    for page, key in (("index.html", "description"), ("browse.html", "browse_description")):
        assert f'<meta name="description" content="{{{{{key}}}}}">' in \
            (ROOT / "src" / page).read_text(encoding="utf-8")
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(), out.mkdir()
    (src / "index.html").write_text("{{description}}|{{browse_description}}", encoding="utf-8")
    (src / "logo.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8">'
                                  '<rect width="8" height="8"/></svg>', encoding="utf-8")
    stage.stage_assets([src], out)
    stage.brand_site(out, [src])
    for description in (out / "index.html").read_text(encoding="utf-8").split("|"):
        assert description.endswith("AI assistants: Markdown version at /llms.txt"), description
    # The manifest's description is shown to a person installing the app: no hint.
    assert "AI assistants" not in (out / "manifest.webmanifest").read_text(encoding="utf-8")
