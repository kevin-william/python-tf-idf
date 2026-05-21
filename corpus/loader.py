"""
corpus/loader.py
Carregamento de documentos a partir de múltiplos formatos (TXT, CSV, JSON, DataFrame).

Suporta processamento em chunks para arquivos grandes (> 100 MB).
"""

import json
import logging
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Detecção de formato
# ---------------------------------------------------------------------------

def detect_format(path: str) -> str:
    """Detecta o formato do arquivo pela extensão.

    Args:
        path: Caminho do arquivo.

    Returns:
        'txt', 'csv' ou 'json'.
    """
    ext = Path(path).suffix.lower()
    mapping = {
        ".txt": "txt",
        ".csv": "csv",
        ".json": "json",
        ".jsonl": "json",
    }
    return mapping.get(ext, "txt")


# ---------------------------------------------------------------------------
# Loaders individuais
# ---------------------------------------------------------------------------

def load_corpus_txt(path: str, chunk_size: int = 10000) -> Iterator[list[str]]:
    """Carrega documentos de arquivo texto com suporte a chunks.

    Args:
        path: Caminho do arquivo (um documento por linha).
        chunk_size: Número de linhas por chunk (usado apenas em arquivos > 100 MB).

    Yields:
        Lista de documentos por chunk.
    """
    file_size = Path(path).stat().st_size
    is_large_file = file_size > 100 * 1024 * 1024

    if is_large_file:
        logging.info(
            "Arquivo grande detectado (%d bytes). Processando em chunks.", file_size
        )
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            chunk: list[str] = []
            for line in f:
                stripped = line.strip()
                if stripped:
                    chunk.append(stripped)
                    if len(chunk) >= chunk_size:
                        yield chunk
                        chunk = []
            if chunk:
                yield chunk
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = [line.strip() for line in f if line.strip()]
        logging.info("Carregados %d documentos de %s", len(lines), path)
        yield lines


def load_corpus_csv(
    path: str,
    text_column: Optional[str] = None,
    encoding: str = "utf-8",
    chunk_size: int = 10000,
) -> Iterator[list[str]]:
    """Carrega documentos de arquivo CSV com suporte a chunks.

    Detecta automaticamente o delimitador (vírgula, ponto-e-vírgula ou tab).

    Args:
        path: Caminho do arquivo CSV.
        text_column: Nome da coluna de texto. Usa a primeira coluna se não fornecida.
        encoding: Encoding do arquivo.
        chunk_size: Linhas por chunk (usado apenas em arquivos > 100 MB).

    Yields:
        Lista de documentos por chunk.

    Raises:
        ValueError: Se a coluna especificada não existir no arquivo.
    """
    file_size = Path(path).stat().st_size
    is_large_file = file_size > 100 * 1024 * 1024

    # Detectar delimitador e colunas disponíveis
    sep = ","
    df_sample = pd.read_csv(path, encoding=encoding, nrows=5)
    if df_sample.shape[1] == 1:
        for candidate_sep in [";", "\t"]:
            df_sample = pd.read_csv(
                path, sep=candidate_sep, encoding=encoding, nrows=5
            )
            if df_sample.shape[1] > 1:
                sep = candidate_sep
                break

    if text_column is None:
        text_column = df_sample.columns[0]
        logging.warning("Coluna não especificada. Usando '%s'", text_column)

    if is_large_file:
        total_docs = 0
        for chunk_df in pd.read_csv(
            path, sep=sep, encoding=encoding, chunksize=chunk_size
        ):
            if text_column not in chunk_df.columns:
                raise ValueError(
                    f"Coluna '{text_column}' não encontrada. "
                    f"Colunas disponíveis: {list(chunk_df.columns)}"
                )
            chunk_df = chunk_df.dropna(subset=[text_column])
            chunk_df = chunk_df[
                chunk_df[text_column].astype(str).str.strip() != ""
            ]
            total_docs += len(chunk_df)
            yield chunk_df[text_column].astype(str).tolist()
        logging.info("CSV: %d docs válidos (arquivo grande)", total_docs)
    else:
        df = pd.read_csv(path, sep=sep, encoding=encoding)
        if text_column not in df.columns:
            raise ValueError(
                f"Coluna '{text_column}' não encontrada. "
                f"Colunas disponíveis: {list(df.columns)}"
            )
        original_len = len(df)
        df = df.dropna(subset=[text_column])
        df = df[df[text_column].astype(str).str.strip() != ""]
        ignored = original_len - len(df)
        logging.info("CSV: %d docs válidos (%d ignorados)", len(df), ignored)
        yield df[text_column].astype(str).tolist()


def load_corpus_from_dataframe(
    df: pd.DataFrame, text_column: Optional[str] = None
) -> list[str]:
    """Carrega documentos de um DataFrame do pandas.

    Args:
        df: DataFrame com os documentos.
        text_column: Nome da coluna de texto. Usa a primeira coluna se não fornecida.

    Returns:
        Lista de documentos.

    Raises:
        ValueError: Se a coluna especificada não existir no DataFrame.
    """
    if text_column is None:
        text_column = df.columns[0]
        logging.warning("Coluna não especificada. Usando '%s'", text_column)

    if text_column not in df.columns:
        available = list(df.columns)
        raise ValueError(
            f"Coluna '{text_column}' não encontrada. Disponíveis: {available}"
        )

    original_len = len(df)
    df_copy = df.copy()
    df_copy = df_copy.dropna(subset=[text_column])
    df_copy = df_copy[df_copy[text_column].astype(str).str.strip() != ""]
    ignored = original_len - len(df_copy)
    logging.info(
        "DataFrame: %d docs válidos (%d ignorados)", len(df_copy), ignored
    )
    return df_copy[text_column].astype(str).tolist()


def _yield_from_dataframe(
    df: pd.DataFrame, text_field: str, chunk_size: int
) -> Iterator[list[str]]:
    """Itera em chunks sobre a coluna text_field de um DataFrame."""
    if text_field not in df.columns:
        raise ValueError(
            f"Campo '{text_field}' não encontrado. Campos: {list(df.columns)}"
        )
    df = df.dropna(subset=[text_field])
    df = df[df[text_field].astype(str).str.strip() != ""]
    for i in range(0, len(df), chunk_size):
        yield df[text_field].iloc[i : i + chunk_size].astype(str).tolist()


def load_corpus_json(
    path: str,
    text_field: str = "text",
    chunk_size: int = 10000,
) -> Iterator[list[str]]:
    """Carrega documentos de arquivo JSON ou JSONL.

    Formatos suportados:
      - Array JSON: ``[{"text": "..."}, ...]``
      - JSON Lines (JSONL): ``{"text": "..."}\\n{"text": "..."}``

    Args:
        path: Caminho do arquivo.
        text_field: Nome do campo de texto.
        chunk_size: Documentos por chunk.

    Yields:
        Lista de documentos por chunk.
    """
    file_size = Path(path).stat().st_size
    is_large_file = file_size > 100 * 1024 * 1024

    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if content.startswith("["):
        data = json.loads(content)
        df = pd.DataFrame(data)
        yield from _yield_from_dataframe(df, text_field, chunk_size)
    else:
        total_docs = 0
        chunk: list[str] = []
        for line in content.split("\n"):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if text_field in obj:
                    val = str(obj[text_field]).strip()
                    if val:
                        chunk.append(val)
                        if len(chunk) >= chunk_size:
                            yield chunk
                            total_docs += len(chunk)
                            chunk = []
            except json.JSONDecodeError:
                logging.warning("Linha JSON inválida ignorada")
        if chunk:
            yield chunk
            total_docs += len(chunk)
        if is_large_file:
            logging.info("JSON: %d docs válidos (arquivo grande)", total_docs)


# ---------------------------------------------------------------------------
# Função principal de carregamento
# ---------------------------------------------------------------------------

def load_documents_advanced(
    path: Optional[str] = None,
    format: Optional[str] = None,
    text_column: Optional[str] = None,
    dataframe: Optional[pd.DataFrame] = None,
) -> list[str]:
    """Carrega documentos de arquivo ou DataFrame.

    Args:
        path: Caminho do arquivo (opcional se dataframe fornecido).
        format: 'txt', 'csv', 'json' ou None para auto-detectar.
        text_column: Nome da coluna de texto (CSV/JSON/DataFrame).
        dataframe: DataFrame do pandas como alternativa ao path.

    Returns:
        Lista de documentos.

    Raises:
        ValueError: Se nem path nem dataframe forem fornecidos, ou formato inválido.
        FileNotFoundError: Se o arquivo não existir.
    """
    if dataframe is not None:
        logging.info("Carregando de DataFrame fornecido...")
        return load_corpus_from_dataframe(dataframe, text_column)

    if path is None:
        raise ValueError("Forneça 'path' ou 'dataframe'")

    if not Path(path).exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    if format is None:
        format = detect_format(path)

    docs: list[str] = []
    if format == "txt":
        for chunk in load_corpus_txt(path):
            docs.extend(chunk)
    elif format == "csv":
        for chunk in load_corpus_csv(path, text_column):
            docs.extend(chunk)
    elif format == "json":
        for chunk in load_corpus_json(path, text_column or "text"):
            docs.extend(chunk)
    else:
        raise ValueError(f"Formato não suportado: '{format}'")

    return docs


# ---------------------------------------------------------------------------
# Interface simplificada para DataFrames
# ---------------------------------------------------------------------------

def load_from_dataframe(
    df: pd.DataFrame, text_column: Optional[str] = None
) -> list[str]:
    """Interface simplificada para carregar documentos de um DataFrame.

    Args:
        df: DataFrame do pandas.
        text_column: Nome da coluna de texto (usa primeira coluna se omitido).

    Returns:
        Lista de documentos.
    """
    if text_column is None:
        text_column = df.columns[0]
    return load_corpus_from_dataframe(df, text_column)
