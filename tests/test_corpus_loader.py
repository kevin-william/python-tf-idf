"""
tests/test_corpus_loader.py
Testes unitários para corpus.loader, corpus.preprocessor e corpus.stats.
"""

import json

import pandas as pd
import pytest

from corpus.loader import (
    detect_format,
    load_corpus_csv,
    load_corpus_from_dataframe,
    load_corpus_json,
    load_corpus_txt,
    load_documents_advanced,
    load_from_dataframe,
)
from corpus.preprocessor import BatchPreprocessor, preprocess_corpus
from corpus.stats import get_corpus_stats


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_txt(tmp_path):
    p = tmp_path / "docs.txt"
    p.write_text("doc one\ndoc two\ndoc three\n", encoding="utf-8")
    return p


@pytest.fixture
def temp_csv(tmp_path):
    df = pd.DataFrame({"text": ["doc1", "doc2", "doc3"]})
    p = tmp_path / "test.csv"
    df.to_csv(p, index=False)
    return p


@pytest.fixture
def temp_csv_semicolon(tmp_path):
    p = tmp_path / "test_semi.csv"
    p.write_text("text;extra\nhello;1\nworld;2\n", encoding="utf-8")
    return p


@pytest.fixture
def temp_json_array(tmp_path):
    data = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    p = tmp_path / "test.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


@pytest.fixture
def temp_jsonl(tmp_path):
    lines = ['{"text": "x"}', '{"text": "y"}', '{"text": "z"}']
    p = tmp_path / "test.jsonl"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({"content": ["a", "b", "c"], "id": [1, 2, 3]})


# ---------------------------------------------------------------------------
# detect_format
# ---------------------------------------------------------------------------


def test_detect_format_txt():
    assert detect_format("data.txt") == "txt"


def test_detect_format_csv():
    assert detect_format("data.csv") == "csv"


def test_detect_format_json():
    assert detect_format("data.json") == "json"


def test_detect_format_jsonl():
    assert detect_format("data.jsonl") == "json"


def test_detect_format_unknown_defaults_txt():
    assert detect_format("data.xml") == "txt"


# ---------------------------------------------------------------------------
# load_corpus_txt
# ---------------------------------------------------------------------------


def test_load_corpus_txt(temp_txt):
    docs = [doc for chunk in load_corpus_txt(str(temp_txt)) for doc in chunk]
    assert docs == ["doc one", "doc two", "doc three"]


def test_load_corpus_txt_skips_empty_lines(tmp_path):
    p = tmp_path / "sparse.txt"
    p.write_text("line1\n\nline2\n\n\nline3\n", encoding="utf-8")
    docs = [doc for chunk in load_corpus_txt(str(p)) for doc in chunk]
    assert docs == ["line1", "line2", "line3"]


# ---------------------------------------------------------------------------
# load_corpus_csv
# ---------------------------------------------------------------------------


def test_load_corpus_csv_with_column(temp_csv):
    docs = [doc for chunk in load_corpus_csv(str(temp_csv), text_column="text") for doc in chunk]
    assert docs == ["doc1", "doc2", "doc3"]


def test_load_corpus_csv_auto_column(temp_csv):
    docs = [doc for chunk in load_corpus_csv(str(temp_csv)) for doc in chunk]
    assert len(docs) == 3


def test_load_corpus_csv_semicolon_delimiter(temp_csv_semicolon):
    docs = [doc for chunk in load_corpus_csv(str(temp_csv_semicolon), text_column="text") for doc in chunk]
    assert docs == ["hello", "world"]


def test_load_corpus_csv_invalid_column(temp_csv):
    with pytest.raises(ValueError, match="não encontrada"):
        list(load_corpus_csv(str(temp_csv), text_column="nonexistent"))


def test_load_corpus_csv_drops_nan(tmp_path):
    df = pd.DataFrame({"text": ["valid", None, "also valid"]})
    p = tmp_path / "nan.csv"
    df.to_csv(p, index=False)
    docs = [doc for chunk in load_corpus_csv(str(p), text_column="text") for doc in chunk]
    assert docs == ["valid", "also valid"]


# ---------------------------------------------------------------------------
# load_corpus_from_dataframe
# ---------------------------------------------------------------------------


def test_load_corpus_from_dataframe(sample_dataframe):
    docs = load_corpus_from_dataframe(sample_dataframe, "content")
    assert docs == ["a", "b", "c"]


def test_load_corpus_from_dataframe_auto_column(sample_dataframe):
    docs = load_corpus_from_dataframe(sample_dataframe)
    assert docs == ["a", "b", "c"]


def test_load_corpus_from_dataframe_invalid_column(sample_dataframe):
    with pytest.raises(ValueError, match="não encontrada"):
        load_corpus_from_dataframe(sample_dataframe, "missing")


def test_load_corpus_from_dataframe_drops_nan():
    df = pd.DataFrame({"text": ["hello", None, "world"]})
    docs = load_corpus_from_dataframe(df, "text")
    assert docs == ["hello", "world"]


# ---------------------------------------------------------------------------
# load_corpus_json
# ---------------------------------------------------------------------------


def test_load_corpus_json_array(temp_json_array):
    docs = [doc for chunk in load_corpus_json(str(temp_json_array)) for doc in chunk]
    assert docs == ["a", "b", "c"]


def test_load_corpus_json_jsonl(temp_jsonl):
    docs = [doc for chunk in load_corpus_json(str(temp_jsonl)) for doc in chunk]
    assert docs == ["x", "y", "z"]


def test_load_corpus_json_custom_field(tmp_path):
    data = [{"body": "hello"}, {"body": "world"}]
    p = tmp_path / "custom.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    docs = [doc for chunk in load_corpus_json(str(p), text_field="body") for doc in chunk]
    assert docs == ["hello", "world"]


# ---------------------------------------------------------------------------
# load_documents_advanced
# ---------------------------------------------------------------------------


def test_load_documents_advanced_txt(temp_txt):
    docs = load_documents_advanced(path=str(temp_txt))
    assert docs == ["doc one", "doc two", "doc three"]


def test_load_documents_advanced_csv(temp_csv):
    docs = load_documents_advanced(path=str(temp_csv), text_column="text")
    assert docs == ["doc1", "doc2", "doc3"]


def test_load_documents_advanced_json(temp_json_array):
    docs = load_documents_advanced(path=str(temp_json_array), text_column="text")
    assert docs == ["a", "b", "c"]


def test_load_documents_advanced_dataframe(sample_dataframe):
    docs = load_documents_advanced(dataframe=sample_dataframe, text_column="content")
    assert docs == ["a", "b", "c"]


def test_load_documents_advanced_no_args():
    with pytest.raises(ValueError):
        load_documents_advanced()


def test_load_documents_advanced_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_documents_advanced(path="/nonexistent/path.txt")


def test_load_documents_advanced_unsupported_format(temp_txt):
    with pytest.raises(ValueError, match="não suportado"):
        load_documents_advanced(path=str(temp_txt), format="xlsx")


# ---------------------------------------------------------------------------
# load_from_dataframe
# ---------------------------------------------------------------------------


def test_load_from_dataframe(sample_dataframe):
    docs = load_from_dataframe(sample_dataframe, text_column="content")
    assert docs == ["a", "b", "c"]


def test_load_from_dataframe_auto_column(sample_dataframe):
    docs = load_from_dataframe(sample_dataframe)
    assert docs == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# preprocess_corpus
# ---------------------------------------------------------------------------


def test_preprocess_lowercase():
    docs = ["Hello World", "PYTHON TEST"]
    result = preprocess_corpus(docs, lowercase=True)
    assert result == ["hello world", "python test"]


def test_preprocess_no_lowercase():
    docs = ["Hello World"]
    result = preprocess_corpus(docs, lowercase=False)
    assert result == ["Hello World"]


def test_preprocess_min_len():
    docs = ["a", "abc", "abcdef"]
    result = preprocess_corpus(docs, min_len=3)
    assert result == ["abc", "abcdef"]


def test_preprocess_max_len():
    docs = ["a", "abc", "abcdef"]
    result = preprocess_corpus(docs, max_len=3)
    assert result == ["a", "abc"]


def test_preprocess_deduplicate():
    docs = ["unique", "duplicate", "duplicate"]
    result = preprocess_corpus(docs, deduplicate=True)
    assert len(result) == 2
    assert "unique" in result
    assert "duplicate" in result


def test_preprocess_remove_urls():
    docs = ["Visit https://example.com now", "No url here"]
    result = preprocess_corpus(docs, remove_urls=True)
    assert "https://" not in result[0]
    assert result[1] == "no url here"


def test_preprocess_remove_emails():
    docs = ["Send to user@example.com please", "No email"]
    result = preprocess_corpus(docs, remove_emails=True)
    assert "@" not in result[0]


def test_preprocess_remove_special():
    docs = ["hello, world!"]
    result = preprocess_corpus(docs, remove_special=True)
    assert result == ["hello world"]


def test_preprocess_remove_digits():
    docs = ["abc123def"]
    result = preprocess_corpus(docs, remove_digits=True)
    assert result == ["abcdef"]


def test_preprocess_strips_empty_after_transform():
    docs = ["  ", "valid"]
    result = preprocess_corpus(docs)
    assert result == ["valid"]


def test_preprocess_batch_processing():
    """Garante que batch_size menor que o corpus produza o mesmo resultado."""
    docs = ["doc" + str(i) for i in range(10)]
    result_direct = preprocess_corpus(docs)
    result_batch = preprocess_corpus(docs, batch_size=3)
    assert result_direct == result_batch


# ---------------------------------------------------------------------------
# BatchPreprocessor
# ---------------------------------------------------------------------------


def test_batch_preprocessor_stream():
    batches = [["Hello", "World"], ["FOO", "BAR"]]
    bp = BatchPreprocessor(lowercase=True)
    result = list(bp.process_stream(iter(batches)))
    assert result == [["hello", "world"], ["foo", "bar"]]


def test_batch_preprocessor_deduplication_across_batches():
    batches = [["dup", "unique"], ["dup", "other"]]
    bp = BatchPreprocessor(deduplicate=True)
    result = [doc for chunk in bp.process_stream(iter(batches)) for doc in chunk]
    assert result.count("dup") == 1


# ---------------------------------------------------------------------------
# get_corpus_stats
# ---------------------------------------------------------------------------


def test_get_corpus_stats_shape():
    docs = ["hello world", "foo bar baz"]
    stats = get_corpus_stats(docs)
    assert "métrica" in stats.columns
    assert "valor" in stats.columns
    assert len(stats) == 8


def test_get_corpus_stats_total():
    docs = ["a", "bb", "ccc"]
    stats = get_corpus_stats(docs)
    total = stats.loc[stats["métrica"] == "total_documentos", "valor"].values[0]
    assert total == 3


def test_get_corpus_stats_unique():
    docs = ["same", "same", "different"]
    stats = get_corpus_stats(docs)
    unique = stats.loc[stats["métrica"] == "documentos_únicos", "valor"].values[0]
    assert unique == 2


# ---------------------------------------------------------------------------
# Large file chunk processing
# ---------------------------------------------------------------------------


def test_load_corpus_txt_chunk_processing(tmp_path):
    """Testa processamento em chunks com chunk_size pequeno."""
    p = tmp_path / "many.txt"
    lines = [f"documento {i}" for i in range(100)]
    p.write_text("\n".join(lines), encoding="utf-8")

    docs = [doc for chunk in load_corpus_txt(str(p), chunk_size=20) for doc in chunk]
    assert len(docs) == 100
