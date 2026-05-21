"""
corpus/stats.py
Estatísticas descritivas do corpus.
"""

import logging
import random
from typing import Iterator

import pandas as pd


def get_corpus_stats(docs: list[str], sample_size: int = 10000) -> pd.DataFrame:
    """Retorna estatísticas descritivas do corpus.

    Para corpora maiores que *sample_size*, as métricas de comprimento são
    calculadas sobre uma amostra aleatória; o total de documentos e únicos
    refletem o corpus completo.

    Args:
        docs: Lista de documentos.
        sample_size: Tamanho máximo para cálculo exato (padrão: 10 000).

    Returns:
        DataFrame com métricas (colunas: 'métrica', 'valor').
    """
    if len(docs) <= sample_size:
        df = pd.DataFrame({"text": docs})
    else:
        sample = random.sample(docs, sample_size)
        df = pd.DataFrame({"text": sample})
        logging.info(
            "Estatísticas calculadas sobre amostra de %d documentos", sample_size
        )

    lengths = df["text"].str.len()

    stats = pd.DataFrame(
        {
            "métrica": [
                "total_documentos",
                "caracteres_mín",
                "caracteres_máx",
                "caracteres_média",
                "caracteres_mediana",
                "caracteres_desvio_pad",
                "documentos_vazios",
                "documentos_únicos",
            ],
            "valor": [
                len(docs),
                int(lengths.min()),
                int(lengths.max()),
                round(float(lengths.mean()), 2),
                round(float(lengths.median()), 2),
                round(float(lengths.std()), 2),
                int((lengths == 0).sum()),
                len(set(docs)),
            ],
        }
    )

    return stats


def get_corpus_stats_streaming(
    doc_iterator: Iterator[list[str]],
    sample_size: int = 10000,
) -> pd.DataFrame:
    """Estatísticas para processamento em streaming.

    Consome o iterator e mantém todos os documentos em memória para calcular
    as estatísticas. Use apenas quando o corpus já foi filtrado/reduzido.

    Args:
        doc_iterator: Iterator de batches de documentos.
        sample_size: Tamanho da amostra para cálculo de percentis.

    Returns:
        DataFrame com métricas (colunas: 'métrica', 'valor').
    """
    all_docs: list[str] = []
    total_docs = 0
    total_chars = 0
    empty_count = 0

    for batch in doc_iterator:
        total_docs += len(batch)
        all_docs.extend(batch)
        for doc in batch:
            if doc:
                total_chars += len(doc)
            else:
                empty_count += 1

    lengths = (
        [len(d) for d in all_docs[:sample_size]]
        if len(all_docs) > sample_size
        else [len(d) for d in all_docs]
    )

    stats = pd.DataFrame(
        {
            "métrica": [
                "total_documentos",
                "caracteres_total",
                "caracteres_mín",
                "caracteres_máx",
                "caracteres_média",
                "caracteres_mediana",
                "documentos_vazios",
            ],
            "valor": [
                total_docs,
                total_chars,
                min(lengths) if lengths else 0,
                max(lengths) if lengths else 0,
                round(sum(lengths) / len(lengths), 2) if lengths else 0,
                sorted(lengths)[len(lengths) // 2] if lengths else 0,
                empty_count,
            ],
        }
    )

    return stats
