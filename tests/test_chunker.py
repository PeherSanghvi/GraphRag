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
