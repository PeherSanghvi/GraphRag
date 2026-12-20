from conftest import ABSTRACT
from graphrag.chunker import (chunk_article, fixed_token_chunks,
                              sentence_boundary_chunks, semantic_chunks, split_sentences)

def test_fixed_100_no_overlap():
    text = " ".join(f"w{i}" for i in range(250))
    chunks = fixed_token_chunks("a1", text)
    assert [len(c.text.split()) for c in chunks] == [100, 100, 50]
    assert chunks[0].text.split()[-1] == "w99" and chunks[1].text.split()[0] == "w100"

def test_empty_and_short():
    assert fixed_token_chunks("a", "") == []
    assert sentence_boundary_chunks("a", "") == []
    assert len(sentence_boundary_chunks("a", "One sentence only.")) == 1

def test_sentence_boundary_preserves_text_and_limit():
    chunks = sentence_boundary_chunks("a1", ABSTRACT, max_tokens=20)
    assert all(len(c.text.split()) <= 20 for c in chunks)
    assert " ".join(c.text for c in chunks) == " ".join(split_sentences(ABSTRACT))

def test_semantic_chunks_provenance_unique(embedder):
    chunks = semantic_chunks("a1", ABSTRACT, embedder, max_tokens=20)
    assert chunks and all(c.article_id == "a1" and c.strategy == "semantic" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    covered = sorted(i for c in chunks for i in c.sentence_indices)
    assert covered == list(range(len(split_sentences(ABSTRACT))))

def test_semantic_short_abstract_single_chunk(embedder):
    assert len(semantic_chunks("a", "Short abstract here.", embedder)) == 1
    assert semantic_chunks("a", "", embedder) == []

def test_chunk_article_dispatch_and_bad_strategy(embedder):
    art = {"article_id": "x", "abstract": ABSTRACT}
    for s in ("fixed", "sentence", "semantic"):
        assert chunk_article(art, s, embedder)
    try:
        chunk_article(art, "nope", embedder); assert False
    except ValueError:
        pass

def test_semantic_one_sentence_345_tokens_split(embedder):
    # Live regression 2026-12-19: <=2-sentence shortcut emitted 345 tokens.
    text = " ".join(f"w{i}" for i in range(345)) + "."
    chunks = semantic_chunks("a1", text, embedder, max_tokens=100)
    assert [c.token_count for c in chunks] == [100, 100, 100, 45]
    assert all(c.sentence_indices == (0,) and c.cluster_id == 0 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert " ".join(c.text for c in chunks) == text

def test_semantic_two_sentences_over_limit_split(embedder):
    s1 = " ".join(f"a{i}" for i in range(150)) + "."
    s2 = " ".join(f"B{i}" for i in range(80)) + "."
    chunks = semantic_chunks("a1", f"{s1} {s2}", embedder, max_tokens=100)
    assert [c.token_count for c in chunks] == [100, 50, 80]
    assert [c.sentence_indices for c in chunks] == [(0,), (0,), (1,)]
    assert " ".join(c.text for c in chunks) == f"{s1} {s2}"

def test_semantic_short_abstract_still_single_chunk(embedder):
    chunks = semantic_chunks("a", "One short sentence. Another short one.", embedder)
    assert len(chunks) == 1 and chunks[0].sentence_indices == (0, 1)




