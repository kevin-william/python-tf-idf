"""
corpus/preprocessor.py
Limpeza e transformação de texto com suporte a processamento em batches.
"""

import logging
from typing import Iterator, Optional

import pandas as pd


class BatchPreprocessor:
    """Pré-processador com suporte a batches para grandes volumes de dados."""

    def __init__(
        self,
        lowercase: bool = True,
        strip: bool = True,
        min_len: Optional[int] = None,
        max_len: Optional[int] = None,
        remove_special: bool = False,
        remove_digits: bool = False,
        remove_urls: bool = False,
        remove_emails: bool = False,
        deduplicate: bool = False,
        strip_accents: bool = False,
        batch_size: int = 50000,
    ):
        self.config = {
            "lowercase": lowercase,
            "strip": strip,
            "min_len": min_len,
            "max_len": max_len,
            "remove_special": remove_special,
            "remove_digits": remove_digits,
            "remove_urls": remove_urls,
            "remove_emails": remove_emails,
            "deduplicate": deduplicate,
            "strip_accents": strip_accents,
        }
        self.batch_size = batch_size
        self._deduplication_set: Optional[set] = set() if deduplicate else None

    def process_stream(
        self, documents: Iterator[list[str]]
    ) -> Iterator[list[str]]:
        """Processa documentos em stream (iterator de listas).

        Args:
            documents: Iterator onde cada item é uma lista de documentos.

        Yields:
            Listas de documentos processados.
        """
        logger = logging.getLogger()
        total_input = 0
        total_output = 0

        for batch_idx, batch in enumerate(documents):
            total_input += len(batch)
            processed = self._process_batch(batch)
            total_output += len(processed)
            if batch_idx % 10 == 0:
                logger.debug(
                    "Processado batch %d: %d -> %d docs",
                    batch_idx, len(batch), len(processed),
                )
            yield processed

        logger.info(
            "Pré-processamento completo: %d docs -> %d docs",
            total_input, total_output,
        )

    def _process_batch(self, docs: list[str]) -> list[str]:
        """Processa um único batch de documentos."""
        df = pd.DataFrame({"text": docs})

        if self.config["lowercase"]:
            df["text"] = df["text"].str.lower()

        if self.config["strip"]:
            df["text"] = df["text"].str.strip()

        df = df[df["text"].str.len() > 0]

        if self.config["min_len"]:
            df = df[df["text"].str.len() >= self.config["min_len"]]

        if self.config["max_len"]:
            df = df[df["text"].str.len() <= self.config["max_len"]]

        if self.config["remove_special"]:
            df["text"] = df["text"].str.replace(
                r"[^a-zA-Z0-9\s]", "", regex=True
            )

        if self.config["remove_digits"]:
            df["text"] = df["text"].str.replace(r"\d+", "", regex=True)

        if self.config["remove_urls"]:
            df["text"] = df["text"].str.replace(
                r"https?://\S+", "", regex=True
            )

        if self.config["remove_emails"]:
            df["text"] = df["text"].str.replace(r"\S+@\S+", "", regex=True)

        if self.config["deduplicate"] and self._deduplication_set is not None:
            original_len = len(df)
            df = df[~df["text"].isin(self._deduplication_set)]
            self._deduplication_set.update(df["text"].tolist())
            logger = logging.getLogger()
            logger.debug(
                "Batch: %d duplicatas removidas", original_len - len(df)
            )

        if self.config["strip_accents"]:
            df["text"] = (
                df["text"]
                .str.normalize("NFD")
                .str.encode("ascii", errors="ignore")
                .str.decode("utf-8")
            )

        return df["text"].tolist()


def preprocess_corpus(
    docs: list[str], batch_size: int = 50000, **opts
) -> list[str]:
    """Pré-processa documentos com suporte a batches.

    Para listas menores que *batch_size* o processamento é direto.
    Para listas maiores, usa :class:`BatchPreprocessor`.

    Args:
        docs: Lista de documentos.
        batch_size: Tamanho do batch (padrão: 50 000).
        **opts: Opções de pré-processamento (mesmas do BatchPreprocessor).

    Returns:
        Lista de documentos processados.
    """
    if len(docs) <= batch_size:
        return _preprocess_direct(docs, **opts)

    preprocessor = BatchPreprocessor(batch_size=batch_size, **opts)
    result: list[str] = []
    batches = [docs[i : i + batch_size] for i in range(0, len(docs), batch_size)]
    for batch in preprocessor.process_stream(iter(batches)):
        result.extend(batch)
    return result


def _preprocess_direct(docs: list[str], **opts) -> list[str]:
    """Processamento direto (sem batches) para listas pequenas."""
    logger = logging.getLogger()
    original_count = len(docs)

    df = pd.DataFrame({"text": docs})

    if opts.get("lowercase", True):
        df["text"] = df["text"].str.lower()

    if opts.get("strip", True):
        df["text"] = df["text"].str.strip()

    df = df[df["text"].str.len() > 0]

    if opts.get("min_len"):
        df = df[df["text"].str.len() >= opts["min_len"]]

    if opts.get("max_len"):
        df = df[df["text"].str.len() <= opts["max_len"]]

    if opts.get("remove_special"):
        df["text"] = df["text"].str.replace(r"[^a-zA-Z0-9\s]", "", regex=True)

    if opts.get("remove_digits"):
        df["text"] = df["text"].str.replace(r"\d+", "", regex=True)

    if opts.get("remove_urls"):
        df["text"] = df["text"].str.replace(r"https?://\S+", "", regex=True)

    if opts.get("remove_emails"):
        df["text"] = df["text"].str.replace(r"\S+@\S+", "", regex=True)

    if opts.get("deduplicate"):
        before = len(df)
        df = df.drop_duplicates(subset=["text"])
        logger.info("Removidas %d duplicatas", before - len(df))

    if opts.get("strip_accents"):
        df["text"] = (
            df["text"]
            .str.normalize("NFD")
            .str.encode("ascii", errors="ignore")
            .str.decode("utf-8")
        )

    final_count = len(df)
    logger.info(
        "Pré-processamento: %d docs -> %d docs (%d removidos)",
        original_count, final_count, original_count - final_count,
    )

    return df["text"].tolist()
