"""
generate_wordcloud.py
Gera uma nuvem de palavras a partir de pesos TF-IDF calculados sobre um corpus.

Uso:
    python generate_wordcloud.py [--input FILE] [--output FILE]
                                  [--max-features N] [--stop-words LANG]
                                  [--method {sum,mean}]
                                  [--width W] [--height H]
                                  [--log-file FILE]
                                  [--verbose]

Os logs são emitidos simultaneamente no terminal (stderr) e em
arquivo de texto (DEBUG completo) para rastreabilidade completa.
"""

import argparse
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud

from corpus.loader import load_documents_advanced
from corpus.preprocessor import preprocess_corpus
from corpus.stats import get_corpus_stats


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(verbose: bool = False, log_file: str | None = None) -> None:
    """Configura o logger raiz com saída dupla: terminal (stderr) e arquivo.

    O terminal respeita o nível definido por *verbose* (INFO ou DEBUG).
    O arquivo sempre grava em DEBUG para rastreabilidade completa.
    """
    fmt = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_level = logging.DEBUG if verbose else logging.INFO
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(console_level)
    console.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()
    root.addHandler(console)

    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)


# ---------------------------------------------------------------------------
# Leitura do corpus
# ---------------------------------------------------------------------------

def load_documents(path: str) -> list:
    """Lê o arquivo e retorna a lista de linhas não-vazias.

    Parameters
    ----------
    path : str
        Caminho para o arquivo de entrada (uma linha = um documento).

    Returns
    -------
    list[str]
        Lista de documentos válidos.

    Raises
    ------
    FileNotFoundError
        Se o arquivo não existir.
    """
    logging.info("Lendo documentos do arquivo '%s'...", path)

    file_path = Path(path)
    if not file_path.exists():
        logging.error("Arquivo não encontrado: '%s'", path)
        raise FileNotFoundError(f"Arquivo não encontrado: '{path}'")

    docs: list = []
    ignored = 0
    with file_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                docs.append(stripped)
            else:
                ignored += 1

    logging.info(
        "Carregados %d documentos válidos (linhas ignoradas: %d)", len(docs), ignored
    )
    return docs


# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------

def compute_tfidf(docs: list, max_features: int = 500, stop_words=None):
    """Ajusta um TfidfVectorizer sobre *docs* e retorna (vectorizer, matrix).

    Parameters
    ----------
    docs : list[str]
        Corpus de documentos.
    max_features : int
        Número máximo de termos a manter.
    stop_words : str or list or None
        Passado diretamente ao TfidfVectorizer (ex.: 'english').

    Returns
    -------
    tuple[TfidfVectorizer, scipy.sparse matrix]
    """
    logging.info(
        "Calculando TF-IDF com max_features=%d, stop_words=%r...",
        max_features,
        stop_words,
    )
    logging.debug(
        "Parâmetros completos do TfidfVectorizer: max_features=%d, stop_words=%r, "
        "sublinear_tf=True, strip_accents='unicode', analyzer='word'",
        max_features,
        stop_words,
    )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words=stop_words,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
    )
    tfidf_matrix = vectorizer.fit_transform(docs)

    n_docs, n_terms = tfidf_matrix.shape
    logging.info("Matriz TF-IDF gerada: %d documentos × %d termos", n_docs, n_terms)

    feature_names = vectorizer.get_feature_names_out()
    idf_scores = vectorizer.idf_
    top5_idx = np.argsort(idf_scores)[-5:][::-1]
    logging.debug(
        "Top 5 palavras com maior IDF: %s",
        [(feature_names[i], round(float(idf_scores[i]), 4)) for i in top5_idx],
    )

    return vectorizer, tfidf_matrix


# ---------------------------------------------------------------------------
# Agregação dos pesos
# ---------------------------------------------------------------------------

def get_global_weights(vectorizer, tfidf_matrix, method: str = "sum") -> dict:
    """Agrega os pesos TF-IDF de todos os documentos em um único dicionário.

    Parameters
    ----------
    vectorizer : TfidfVectorizer
        Vectorizer já ajustado.
    tfidf_matrix : sparse matrix
        Saída de ``vectorizer.fit_transform``.
    method : {'sum', 'mean'}
        Estratégia de agregação por coluna.

    Returns
    -------
    dict[str, float]
        Mapeamento termo → peso agregado.

    Raises
    ------
    ValueError
        Se *method* não for 'sum' nem 'mean'.
    """
    logging.info("Agregando pesos pelo método '%s'...", method)

    if method == "sum":
        scores = np.asarray(tfidf_matrix.sum(axis=0)).flatten()
    elif method == "mean":
        scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
    else:
        raise ValueError(f"Método desconhecido: '{method}'. Use 'sum' ou 'mean'.")

    feature_names = vectorizer.get_feature_names_out()
    word_weights = {
        word: float(score) for word, score in zip(feature_names, scores)
    }

    zero_count = sum(1 for v in word_weights.values() if v == 0.0)
    if zero_count:
        logging.warning("%d termo(s) com peso zero encontrado(s).", zero_count)

    top3 = sorted(word_weights.items(), key=lambda item: item[1], reverse=True)[:3]
    logging.debug("Exemplo de pesos: %s", top3)

    return word_weights


# ---------------------------------------------------------------------------
# Geração da nuvem
# ---------------------------------------------------------------------------

def generate_wordcloud(word_weights: dict, width: int = 800, height: int = 400):
    """Cria e retorna um objeto WordCloud gerado a partir de *word_weights*.

    Parameters
    ----------
    word_weights : dict[str, float]
        Dicionário termo → peso (deve conter valores > 0).
    width : int
        Largura da imagem em pixels.
    height : int
        Altura da imagem em pixels.

    Returns
    -------
    WordCloud
    """
    positive_count = sum(1 for v in word_weights.values() if v > 0)
    logging.info(
        "Gerando nuvem de palavras com dimensões %dx%d...", width, height
    )
    logging.debug("Total de palavras com peso > 0: %d", positive_count)

    wc = WordCloud(
        prefer_horizontal=1, 
        width=width,
        height=height,
        background_color="white",
        max_words=200, 
    )
    wc.generate_from_frequencies(word_weights)
    return wc


# ---------------------------------------------------------------------------
# Salvamento
# ---------------------------------------------------------------------------

def save_wordcloud(wc, output: str) -> None:
    """Salva a nuvem de palavras no caminho *output*.

    Parameters
    ----------
    wc : WordCloud
    output : str
        Caminho do arquivo de saída (ex.: 'wordcloud.png').

    Raises
    ------
    Exception
        Qualquer erro de I/O ao salvar.
    """
    try:
        wc.to_file(output)
        logging.info("Nuvem salva em '%s'", output)
    except Exception as exc:
        logging.critical("Erro ao salvar a imagem: %s", exc)
        logging.debug("Traceback:", exc_info=True)
        raise


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera nuvem de palavras com base em pesos TF-IDF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        default="flow_baseline.txt",
        help="Arquivo de entrada com um documento por linha",
    )
    parser.add_argument(
        "--output", "-o",
        default="wordcloud.png",
        help="Caminho de saída da imagem",
    )
    parser.add_argument(
        "--max-features", "-n",
        type=int,
        default=500,
        dest="max_features",
        help="Número máximo de features do TF-IDF",
    )
    parser.add_argument(
        "--stop-words",
        default=None,
        dest="stop_words",
        help="Stop words para o TfidfVectorizer (ex.: 'english')",
    )
    parser.add_argument(
        "--method",
        choices=["sum", "mean"],
        default="sum",
        help="Método de agregação dos pesos TF-IDF",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=800,
        help="Largura da imagem em pixels",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=400,
        help="Altura da imagem em pixels",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Logs detalhados (nível DEBUG)",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        dest="log_file",
        help="Caminho do arquivo de log (padrão: <output>.log)",
    )

    # Grupo de argumentos de entrada
    input_group = parser.add_argument_group("Entrada de dados")
    input_group.add_argument(
        "--input-format",
        type=str,
        choices=["txt", "csv", "json", "auto"],
        default="auto",
        dest="input_format",
        help="Formato do arquivo de entrada (padrão: auto-detectar)",
    )
    input_group.add_argument(
        "--text-column",
        type=str,
        default=None,
        dest="text_column",
        help="Nome da coluna com texto (CSV/JSON/DataFrame)",
    )
    input_group.add_argument(
        "--batch-size",
        type=int,
        default=50000,
        dest="batch_size",
        help="Tamanho do batch para processar arquivos grandes",
    )

    # Grupo de pré-processamento
    preprocess_group = parser.add_argument_group("Pré-processamento")
    preprocess_group.add_argument(
        "--no-lowercase",
        action="store_true",
        help="Não converter texto para minúsculas",
    )
    preprocess_group.add_argument(
        "--min-len",
        type=int,
        default=None,
        dest="min_len",
        help="Tamanho mínimo de documento (caracteres)",
    )
    preprocess_group.add_argument(
        "--max-len",
        type=int,
        default=None,
        dest="max_len",
        help="Tamanho máximo de documento (caracteres)",
    )
    preprocess_group.add_argument(
        "--deduplicate",
        action="store_true",
        help="Remover documentos duplicados",
    )
    preprocess_group.add_argument(
        "--remove-special",
        action="store_true",
        dest="remove_special",
        help="Remover caracteres especiais (manter apenas letras e números)",
    )
    preprocess_group.add_argument(
        "--remove-urls",
        action="store_true",
        dest="remove_urls",
        help="Remover URLs do texto",
    )
    preprocess_group.add_argument(
        "--remove-emails",
        action="store_true",
        dest="remove_emails",
        help="Remover endereços de email do texto",
    )
    preprocess_group.add_argument(
        "--stats",
        action="store_true",
        help="Exibir estatísticas do corpus e sair",
    )

    args = parser.parse_args()

    if args.log_file is None:
        args.log_file = Path(args.output).with_suffix(".log").as_posix()

    setup_logging(args.verbose, args.log_file)
    start_time = time.time()

    logging.info("=" * 60)
    logging.info("NOVA EXECUCAO — WordCloud com TF-IDF")
    logging.info("=" * 60)
    logging.info("Python    : %s", platform.python_version())
    logging.info("Plataforma: %s — %s", platform.system(), platform.node())
    logging.info("Timestamp : %s", time.strftime("%Y-%m-%d %H:%M:%S"))
    logging.info("Diretorio : %s", Path.cwd())
    logging.info("-" * 60)
    logging.info("Parametros da execucao:")
    logging.info("  --input        : %s", Path(args.input).resolve())
    logging.info("  --output       : %s", Path(args.output).resolve())
    logging.info("  --log-file     : %s", Path(args.log_file).resolve())
    logging.info("  --max-features : %d", args.max_features)
    logging.info("  --stop-words   : %s", args.stop_words or "nenhuma")
    logging.info("  --method       : %s", args.method)
    logging.info("  --width        : %d", args.width)
    logging.info("  --height       : %d", args.height)
    logging.info("  --verbose      : %s", args.verbose)
    logging.info("  --input-format : %s", args.input_format)
    logging.info("  --text-column  : %s", args.text_column or "(auto)")
    logging.info("  --batch-size   : %d", args.batch_size)
    logging.info("  --no-lowercase : %s", args.no_lowercase)
    logging.info("  --min-len      : %s", args.min_len)
    logging.info("  --max-len      : %s", args.max_len)
    logging.info("  --deduplicate  : %s", args.deduplicate)
    logging.info("  --remove-special: %s", args.remove_special)
    logging.info("  --remove-urls  : %s", args.remove_urls)
    logging.info("  --remove-emails: %s", args.remove_emails)
    logging.info("-" * 60)

    try:
        logging.info("Carregando documentos de '%s'...", args.input)
        fmt = None if args.input_format == "auto" else args.input_format
        docs = load_documents_advanced(
            path=args.input,
            format=fmt,
            text_column=args.text_column,
        )

        preprocess_opts = {
            "lowercase": not args.no_lowercase,
            "min_len": args.min_len,
            "max_len": args.max_len,
            "deduplicate": args.deduplicate,
            "remove_special": args.remove_special,
            "remove_urls": args.remove_urls,
            "remove_emails": args.remove_emails,
        }
        docs = preprocess_corpus(docs, batch_size=args.batch_size, **preprocess_opts)

        if args.stats:
            stats = get_corpus_stats(docs)
            print("\n" + "=" * 50)
            print("ESTATÍSTICAS DO CORPUS")
            print("=" * 50)
            print(stats.to_string(index=False))
            print("=" * 50 + "\n")

        vectorizer, tfidf_matrix = compute_tfidf(
            docs,
            max_features=args.max_features,
            stop_words=args.stop_words,
        )
        word_weights = get_global_weights(vectorizer, tfidf_matrix, method=args.method)
        wc = generate_wordcloud(word_weights, width=args.width, height=args.height)
        save_wordcloud(wc, args.output)
    except FileNotFoundError:
        sys.exit(1)
    except Exception as exc:
        logging.critical("Erro inesperado: %s", exc)
        logging.debug("Traceback:", exc_info=True)
        sys.exit(1)

    elapsed = time.time() - start_time
    logging.info("-" * 60)
    logging.info(
        "Processamento concluido em %.2fs. Imagem: %s", elapsed, args.output
    )
    logging.info("Log gravado em: %s", Path(args.log_file).resolve())
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
