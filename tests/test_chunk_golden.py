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
    "default": ({}, "6802f989bb4b8e4b2ff50b6c9405770f08940f41d948764981a9942abe3d37e5"),
    "t256-o26": ({"target_tokens": 256, "overlap_tokens": 26},
                 "5084efdb68d84ea44df90be8cb66d8d33e787bc0292ae648cb0e5dc69755d35a"),
    "greedy": ({"boundaries": False}, "f374e4a908b4f673112e5786c963e42753e2426406228c1943ca4bd48a88c0e6"),
    "paragraph-first": ({"sections": False}, "13db00d2964fcd356c7547447df5048760e4243c0d538f7c663ca9ed738a2da7"),
    "headings": ({"heading_tokens": 60}, "40cd8d99d6389bf3355cdb474b555329f49a5c311fb916494e4eef2305dbb6f6"),
    "page": ({"page_chunks": True}, "04613205b6ef495b486680f26b5f1a3329a1a5773d49d738c9909bb4f527cee2"),
    "section": ({"section_chunks": True}, "eb4cc8df5f6257c6d352f245f909ca433d209e5909bc2539ca5cb58ee33fa2d0"),
    "overlap-at-boundaries": ({"overlap_tokens": 51, "overlap_boundaries": True},
                              "8f1941837f3dd5e41137665edde2498e32de9e26b0e2cc47adaaf1e46c58326f"),
    "no-tables": ({"tables": False, "table_layout": None},
                  "dacd8096e688cab65565a9ed258bfffacc433d2fcc3ce5664b843be233f6004c"),
}
GOLDEN_BYTES = b"%PDF-1.7 golden bytes\n"


def test_the_format_version_is_the_one_these_values_were_taken_at(chunk):
    assert chunk.CHUNK_FORMAT_VERSION == 26, \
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
               "f161900a07c8d50778d4a2305e6db94d7a9101238057992f758aed2c092faa33"),
    "greedy-overlap": (dict(target=60, overlap=10),
                      "b0a746cad0297b7f6b2bdc118c1c6645ca702bec50187099448fcab1af6379e8"),
    "paragraph-first": (dict(target=60, overlap=0, boundaries=True, sections=False),
                       "f161900a07c8d50778d4a2305e6db94d7a9101238057992f758aed2c092faa33"),
    "headings": (dict(target=60, overlap=0, boundaries=True, headings=20),
                "614d741fa2e1844032ca0dc8f584f8257537f0c3fcf2240a9a82d49972a08de9"),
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
