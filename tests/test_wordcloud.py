"""
Testes para generate_wordcloud.py
Execução: pytest tests/test_wordcloud.py -v
"""

import logging
import os
import tempfile
from pathlib import Path

import pytest

from generate_wordcloud import (
    compute_tfidf,
    generate_wordcloud,
    get_global_weights,
    load_documents,
    save_wordcloud,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_temp_corpus(lines: list) -> str:
    """Escreve linhas em arquivo temporário e retorna o caminho."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    )
    tmp.write("\n".join(lines))
    tmp.close()
    return tmp.name


# ---------------------------------------------------------------------------
# load_documents
# ---------------------------------------------------------------------------

class TestLoadDocuments:
    def test_returns_valid_lines(self):
        path = _write_temp_corpus(["hello world", "foo bar", ""])
        try:
            docs = load_documents(path)
            assert docs == ["hello world", "foo bar"]
        finally:
            os.unlink(path)

    def test_ignores_empty_lines(self):
        path = _write_temp_corpus(["doc one", "", "", "doc two"])
        try:
            docs = load_documents(path)
            assert len(docs) == 2
        finally:
            os.unlink(path)

    def test_returns_all_lines_when_no_blanks(self):
        path = _write_temp_corpus(["a", "b", "c"])
        try:
            assert len(load_documents(path)) == 3
        finally:
            os.unlink(path)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_documents("/nonexistent/path/corpus.txt")

    def test_log_count_message(self, caplog):
        path = _write_temp_corpus(["doc a", "doc b", "doc c"])
        try:
            with caplog.at_level(logging.INFO):
                load_documents(path)
            assert "Carregados 3 documentos" in caplog.text
        finally:
            os.unlink(path)

    def test_missing_file_logs_error(self, caplog):
        with caplog.at_level(logging.ERROR):
            with pytest.raises(FileNotFoundError):
                load_documents("/nonexistent/file.txt")
        assert "não encontrado" in caplog.text


# ---------------------------------------------------------------------------
# compute_tfidf
# ---------------------------------------------------------------------------

class TestComputeTfidf:
    CORPUS = [
        "the quick brown fox jumps over the lazy dog",
        "a fox is a quick animal that jumps over fences",
        "dogs are lazy animals and often sleep all day",
    ]

    def test_returns_two_values(self):
        result = compute_tfidf(self.CORPUS, max_features=20)
        assert len(result) == 2

    def test_matrix_row_count(self):
        _, matrix = compute_tfidf(self.CORPUS, max_features=20)
        assert matrix.shape[0] == 3

    def test_max_features_respected(self):
        _, matrix = compute_tfidf(self.CORPUS, max_features=5)
        assert matrix.shape[1] <= 5

    def test_log_matrix_shape(self, caplog):
        with caplog.at_level(logging.INFO):
            compute_tfidf(self.CORPUS, max_features=20)
        assert "Matriz TF-IDF gerada" in caplog.text

    def test_log_parameters(self, caplog):
        with caplog.at_level(logging.INFO):
            compute_tfidf(self.CORPUS, max_features=10)
        assert "Calculando TF-IDF" in caplog.text


# ---------------------------------------------------------------------------
# get_global_weights
# ---------------------------------------------------------------------------

class TestGetGlobalWeights:
    CORPUS = [
        "apple banana cherry",
        "banana cherry date",
        "cherry date elderberry",
    ]

    def _vect_matrix(self):
        return compute_tfidf(self.CORPUS, max_features=20)

    def test_returns_dict(self):
        vect, mat = self._vect_matrix()
        weights = get_global_weights(vect, mat, method="sum")
        assert isinstance(weights, dict)
        assert len(weights) > 0

    def test_sum_totals_larger_than_mean(self):
        vect, mat = self._vect_matrix()
        total_sum = sum(get_global_weights(vect, mat, method="sum").values())
        total_mean = sum(get_global_weights(vect, mat, method="mean").values())
        assert total_sum > total_mean

    def test_all_weights_non_negative(self):
        vect, mat = self._vect_matrix()
        weights = get_global_weights(vect, mat)
        assert all(v >= 0.0 for v in weights.values())

    def test_invalid_method_raises(self):
        vect, mat = self._vect_matrix()
        with pytest.raises(ValueError, match="Método desconhecido"):
            get_global_weights(vect, mat, method="invalid")

    def test_log_aggregation_method(self, caplog):
        vect, mat = self._vect_matrix()
        with caplog.at_level(logging.INFO):
            get_global_weights(vect, mat, method="sum")
        assert "sum" in caplog.text


# ---------------------------------------------------------------------------
# generate_wordcloud
# ---------------------------------------------------------------------------

class TestGenerateWordcloud:
    WEIGHTS = {
        "python": 5.0,
        "data": 4.0,
        "science": 3.0,
        "machine": 2.0,
        "learning": 1.0,
    }

    def test_returns_wordcloud_instance(self):
        from wordcloud import WordCloud
        wc = generate_wordcloud(self.WEIGHTS, width=400, height=200)
        assert isinstance(wc, WordCloud)

    def test_width_respected(self):
        wc = generate_wordcloud(self.WEIGHTS, width=300, height=150)
        assert wc.width == 300

    def test_height_respected(self):
        wc = generate_wordcloud(self.WEIGHTS, width=300, height=150)
        assert wc.height == 150

    def test_log_dimensions(self, caplog):
        with caplog.at_level(logging.INFO):
            generate_wordcloud(self.WEIGHTS, width=800, height=400)
        assert "800x400" in caplog.text


# ---------------------------------------------------------------------------
# save_wordcloud
# ---------------------------------------------------------------------------

class TestSaveWordcloud:
    WEIGHTS = {"test": 3.0, "word": 2.0, "cloud": 1.0}

    def test_creates_file(self, tmp_path):
        wc = generate_wordcloud(self.WEIGHTS)
        output = str(tmp_path / "out.png")
        save_wordcloud(wc, output)
        assert Path(output).exists()

    def test_file_has_content(self, tmp_path):
        wc = generate_wordcloud(self.WEIGHTS)
        output = str(tmp_path / "out.png")
        save_wordcloud(wc, output)
        assert Path(output).stat().st_size > 0

    def test_log_save_path(self, caplog, tmp_path):
        wc = generate_wordcloud(self.WEIGHTS)
        output = str(tmp_path / "result.png")
        with caplog.at_level(logging.INFO):
            save_wordcloud(wc, output)
        assert "result.png" in caplog.text
