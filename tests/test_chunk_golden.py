"""Golden values that pin chunking against an accidental change.

Every shipped vector is keyed by its chunk file's `src_hash`, and a chunk's text
is what got embedded. A refactor of chunk.py that changed either, even by one
space, would quietly invalidate (or worse, silently mismatch) a bake that takes a
GPU half an hour to redo. These tests do not say the values are RIGHT; they say
they have not MOVED. When a change is meant to move them, bump
CHUNK_FORMAT_VERSION and recompute the constants below in the same commit.

Written by Claude Code (Opus 5.5), before splitting chunk.py, so that the split
could be shown to be hash-identical.
"""

import hashlib
import json

import pytest

from conftest import WordTokenizer

TOKENIZER = "jina-embeddings-v5-text-small-retrieval"
BASE = dict(target_tokens=512, overlap_tokens=0, tokenizer_name=TOKENIZER, boundaries=True,
            sections=True, heading_tokens=0, page_chunks=False, section_chunks=False,
            tables=True, table_layout="9.9.9")

# arm -> (the CLI flags it stands for, overrides of BASE, expected source_hash of GOLDEN_BYTES)
ARMS = {
    "default": ({}, "67c2f64ce1278f6bb28a17993b17b1beb9e9731d70f9d05ad888af5955b54891"),
    "t256-o26": ({"target_tokens": 256, "overlap_tokens": 26},
                 "8cc0e4741a95188c5f93072d579b10730413d2185a65e4321357fdf957f393b8"),
    "greedy": ({"boundaries": False}, "d76436b8e35982f8685636b15b7f98c99db587407cf33a98aa794572ffad676a"),
    "paragraph-first": ({"sections": False}, "93465fa97c6a30520ea6736c5acdd281626f10c3b1fadf7bd9f79d6f4cecd7e4"),
    "headings": ({"heading_tokens": 60}, "e606dd902c130cc90c05a06eb1676afe8c3187fb1335352e132b6e899809a6d5"),
    "page": ({"page_chunks": True}, "e70312a328b6d728d76f59c01323c94adebaaa56013f45b4f5dcd46bcce33956"),
    "section": ({"section_chunks": True}, "527f8dad80f043386ac2ce9c73af63a5e9c1edc0050714cb8d2c93fd7bcfb39c"),
    "overlap-at-boundaries": ({"overlap_tokens": 51, "overlap_boundaries": True},
                              "27c5ca02fc52537f84c22f19a3938b24620ea8102f612f0c8e62fdbdbdd9af6e"),
    "no-tables": ({"tables": False, "table_layout": None},
                  "912a858a0d10bb8f1b1f7c82cf41e39df007b77c9d0da381d3afdc49c239e899"),
}
GOLDEN_BYTES = b"%PDF-1.7 golden bytes\n"


def test_the_format_version_is_the_one_these_values_were_taken_at(chunk):
    assert chunk.CHUNK_FORMAT_VERSION == 25, \
        "a format bump moves every source_hash: recompute ARMS in the same commit"


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_source_hash_has_not_moved(chunk, tmp_path, arm):
    overrides, expected = ARMS[arm]
    pdf = tmp_path / "golden.pdf"
    pdf.write_bytes(GOLDEN_BYTES)
    params = chunk.chunk_params(**{**BASE, **overrides})
    assert chunk.source_hash(pdf, params) == expected, params


def golden_pdf(path):
    """Three pages: headings at a larger size, body paragraphs, a page break mid-section."""
    import pymupdf

    doc = pymupdf.open()
    words = ("insulation structure pressure retrofits heat balancing monitoring "
             "thermal effects renewal prevention refurbishment combination").split()
    for page_no in range(3):
        page = doc.new_page()
        y = 72
        for section in range(2):
            page.insert_text((72, y), f"Section {page_no}.{section} heading", fontsize=16)
            y += 28
            for para in range(4):
                line = " ".join(words[(page_no + section + para + i) % len(words)] for i in range(12))
                for _ in range(2):
                    page.insert_text((72, y), line, fontsize=10)
                    y += 13
                y += 8
    doc.save(path)


def digest(chunks):
    """What reaches the encoder and the highlight layer: text, pages, boxes."""
    payload = [(c.text, [(r.page, [round(v, 2) for v in r.bbox]) for r in c.rows]) for c in chunks]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


# mode -> (chunk_document keyword arguments, expected digest of its chunks). The default
# and paragraph-first agree on this PDF because no section here outgrows the budget.
OUTPUTS = {
    "default": (dict(target=60, overlap=0, boundaries=True),
               "888b972895f3ac2f1d1e6a1d4438d0691d5ca74453cc321035490b9d55bd4c90"),
    "greedy-overlap": (dict(target=60, overlap=10),
                      "b0a746cad0297b7f6b2bdc118c1c6645ca702bec50187099448fcab1af6379e8"),
    "paragraph-first": (dict(target=60, overlap=0, boundaries=True, sections=False),
                       "888b972895f3ac2f1d1e6a1d4438d0691d5ca74453cc321035490b9d55bd4c90"),
    "headings": (dict(target=60, overlap=0, boundaries=True, headings=20),
                "9d0856c02f4d149341bcef51ebe4dc7f2b4860ea8d7074e236531cd564e24228"),
    "page": (dict(target=60, overlap=0, page_chunks=True),
            "b287ddaa8b30b71c095e3b6011afd3e16050e6423f8c4fc13e3fe8290161c884"),
    "section": (dict(target=60, overlap=0, section_chunks=True),
               "5895298e5cc0750455d01e5e55340fb828259adc0fa372ade2f2225fdf2dafc5"),
}


@pytest.mark.parametrize("mode", sorted(OUTPUTS))
def test_chunk_output_has_not_moved(chunk, tmp_path, mode):
    kwargs, expected = OUTPUTS[mode]
    pdf = tmp_path / "golden.pdf"
    golden_pdf(pdf)
    chunks, _stats = chunk.chunk_document(pdf, WordTokenizer(),
                                          chunk.ChunkSettings(tables=False, **kwargs))
    assert chunks, "the golden PDF produced no chunks"
    assert digest(chunks) == expected, (mode, digest(chunks), len(chunks))
