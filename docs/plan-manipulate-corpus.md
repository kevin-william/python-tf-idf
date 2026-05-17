# Plano 2 – Integrar Pandas para Manipular o Corpus

## Objetivo
Usar pandas para carregar, limpar, filtrar e transformar o texto antes do TF-IDF, oferecendo suporte a múltiplos formatos de entrada (incluindo DataFrame direto), opções robustas de pré-processamento e processamento em batches para grandes volumes de dados.

---

## 1. Dependências

Adicionar ao `requirements.txt`:
```text
pandas>=1.5
```

Instalar com:
```bash
pip install pandas
```

---

## 2. Arquitetura Nova

### 2.1 Estrutura de Módulos
```
generate_wordcloud.py      # código original
├── corpus/
│   ├── loader.py          # carregamento de múltiplos formatos + DataFrame
│   ├── preprocessor.py    # limpeza e transformação (com suporte a batches)
│   ├── stats.py           # estatísticas do corpus
│   └── __init__.py
```

### 2.2 Novos Imports
```python
import pandas as pd
from pathlib import Path
import re
from typing import Iterator, Callable, Optional
import logging
```

---

## 3. Funções de Carregamento

### 3.1 `load_corpus_txt(path: str) -> list[str]`

**Descrição**: Carrega documentos de arquivo de texto puro (formato atual).

**Formato esperado**: Um documento por linha.

**Suporte a arquivos grandes**: Utilizar leitura em chunks para arquivos > 100MB.

```python
def load_corpus_txt(path: str, chunk_size: int = 10000) -> Iterator[list[str]]:
    """Carrega documentos de arquivo texto com suporte a chunks.

    Args:
        path: Caminho do arquivo
        chunk_size: Número de linhas por chunk (padrão: 10000)

    Yields:
        Lista de documentos por chunk
    """
    file_size = Path(path).stat().st_size
    is_large_file = file_size > 100 * 1024 * 1024  # > 100MB

    if is_large_file:
        logging.info("Arquivo grande detectado (%s). Processando em chunks.", file_size)
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            chunk = []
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
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            lines = [line.strip() for line in f if line.strip()]
        logging.info("Carregados %d documentos de %s", len(lines), path)
        yield lines
```

---

### 3.2 `load_corpus_csv(path: str, text_column: str, encoding: str = 'utf-8') -> Iterator[list[str]]`

**Descrição**: Carrega documentos de arquivo CSV com suporte a chunks para arquivos grandes.

**Parâmetros**:
- `path`: caminho do arquivo CSV
- `text_column`: nome da coluna que contém o texto
- `encoding`: encoding do arquivo (padrão: utf-8)
- `chunk_size`: linhas por chunk (padrão: 10000)

**Comportamento**:
- Detectar delimitador automaticamente (vírgula, ponto-e-vírgula, tab)
- Se `text_column` não especificada, usar primeira coluna
- Para arquivos grandes: usar `pd.read_csv(chunksize=...)`
- Pular linhas com valores NaN na coluna de texto
- Logging de documentos ignorados

```python
def load_corpus_csv(path: str, text_column: str = None, encoding: str = 'utf-8', chunk_size: int = 10000) -> Iterator[list[str]]:
    # Verificar tamanho do arquivo
    file_size = Path(path).stat().st_size
    is_large_file = file_size > 100 * 1024 * 1024  # > 100MB

    # Leitura inicial para detectar delimitador e colunas
    df_sample = pd.read_csv(path, encoding=encoding, nrows=5)

    # Detectar delimitador se necessário
    if df_sample.shape[1] == 1:
        for sep in [';', '\t']:
            df_sample = pd.read_csv(path, sep=sep, encoding=encoding, nrows=5)
            if df_sample.shape[1] > 1:
                break

    # Selecionar coluna de texto
    if text_column is None:
        text_column = df_sample.columns[0]
        logging.warning("Coluna não especificada. Usando '%s'", text_column)

    all_columns = df_sample.columns.tolist()

    if is_large_file:
        # Processar em chunks
        total_docs = 0
        for chunk_df in pd.read_csv(path, encoding=encoding, chunksize=chunk_size):
            # Validar coluna existe
            if text_column not in chunk_df.columns:
                raise ValueError(f"Coluna '{text_column}' não encontrada. Colunas: {list(chunk_df.columns)}")

            # Filtrar valores inválidos
            chunk_df = chunk_df.dropna(subset=[text_column])
            chunk_df = chunk_df[chunk_df[text_column].astype(str).str.strip() != '']

            count = len(chunk_df)
            total_docs += count
            yield chunk_df[text_column].astype(str).tolist()

        logging.info("CSV: %d docs válidos (arquivo grande)", total_docs)
    else:
        # Processamento normal
        df = pd.read_csv(path, encoding=encoding)

        if text_column not in df.columns:
            raise ValueError(f"Coluna '{text_column}' não encontrada. Colunas: {list(df.columns)}")

        original_len = len(df)
        df = df.dropna(subset=[text_column])
        df = df[df[text_column].astype(str).str.strip() != '']
        ignored = original_len - len(df)

        logging.info("CSV: %d docs válidos (%d ignorados)", len(df), ignored)
        yield df[text_column].astype(str).tolist()
```

---

### 3.3 `load_corpus_from_dataframe(df: pd.DataFrame, text_column: str) -> list[str]`

**Descrição**: Aceita um DataFrame do pandas diretamente como entrada.

**Parâmetros**:
- `df`: DataFrame do pandas
- `text_column`: nome da coluna que contém o texto

**Caso de uso**: Ideal para integração com outros pipelines Python.

```python
def load_corpus_from_dataframe(df: pd.DataFrame, text_column: str) -> list[str]:
    """Carrega documentos de um DataFrame do pandas.

    Args:
        df: DataFrame com os documentos
        text_column: Nome da coluna de texto

    Returns:
        Lista de documentos

    Raises:
        ValueError: Se a coluna não existir
    """
    if text_column not in df.columns:
        available = list(df.columns)
        raise ValueError(f"Coluna '{text_column}' não encontrada. Disponíveis: {available}")

    original_len = len(df)

    # Criar cópia para não modificar o original
    df_copy = df.copy()

    # Filtrar valores inválidos
    df_copy = df_copy.dropna(subset=[text_column])
    df_copy = df_copy[df_copy[text_column].astype(str).str.strip() != '']

    ignored = original_len - len(df_copy)

    logging.info("DataFrame: %d docs válidos (%d ignorados)", len(df_copy), ignored)
    return df_copy[text_column].astype(str).tolist()
```

---

### 3.4 `load_corpus_json(path: str, text_field: str) -> Iterator[list[str]]`

**Descrição**: Carrega documentos de arquivo JSON com suporte a streaming para arquivos grandes.

**Formatos suportados**:
- Array de objetos: `[{"text": "..."}, {"text": "..."}]`
- JSON Lines (JSONL): `{"text": "..."}\n{"text": "..."}`

```python
def load_corpus_json(path: str, text_field: str = 'text', chunk_size: int = 10000) -> Iterator[list[str]]:
    file_size = Path(path).stat().st_size
    is_large_file = file_size > 100 * 1024 * 1024

    with open(path, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    # Detectar formato
    if content.startswith('['):
        # Array JSON (carregar tudo, pode ser lento para grandes arquivos)
        data = json.loads(content)
        df = pd.DataFrame(data)
        yield from _yield_from_dataframe(df, text_field, chunk_size)
    else:
        # JSONL - processar linha a linha
        total_docs = 0
        chunk = []
        for line in content.split('\n'):
            if line.strip():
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

def _yield_from_dataframe(df, text_field, chunk_size):
    if text_field not in df.columns:
        raise ValueError(f"Campo '{text_field}' não encontrado. Campos: {list(df.columns)}")

    df = df.dropna(subset=[text_field])
    df = df[df[text_field].astype(str).str.strip() != '']

    for i in range(0, len(df), chunk_size):
        yield df[text_field].iloc[i:i+chunk_size].astype(str).tolist()
```

---

### 3.5 `detect_format(path: str) -> str`

**Descrição**: Detecta automaticamente o formato do arquivo pela extensão.

```python
def detect_format(path: str) -> str:
    ext = Path(path).suffix.lower()
    mapping = {
        '.txt': 'txt',
        '.csv': 'csv',
        '.json': 'json',
        '.jsonl': 'json',
    }
    return mapping.get(ext, 'txt')
```

---

### 3.6 `load_documents_advanced(path: str = None, format: str = None, text_column: str = None, dataframe: pd.DataFrame = None) -> list[str]`

**Descrição**: Função principal que detecta formato e carrega adequadamente. Aceita tanto caminho de arquivo quanto DataFrame direto.

```python
def load_documents_advanced(
    path: str = None,
    format: str = None,
    text_column: str = None,
    dataframe: pd.DataFrame = None
) -> list[str]:
    """Carrega documentos de arquivo ou DataFrame.

    Args:
        path: Caminho do arquivo (opcional)
        format: Formato do arquivo ('txt', 'csv', 'json', 'auto')
        text_column: Nome da coluna de texto
        dataframe: DataFrame do pandas (alternativa ao path)

    Returns:
        Lista de documentos

    Raises:
        ValueError: Se nem path nem dataframe forem fornecidos
    """
    if dataframe is not None:
        # Modo DataFrame direto
        logging.info("Carregando de DataFrame fornecido...")
        return load_corpus_from_dataframe(dataframe, text_column)

    if path is None:
        raise ValueError("Forneça 'path' ou 'dataframe'")

    if not Path(path).exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    if format is None:
        format = detect_format(path)

    if format == 'txt':
        # Retorna iterator, precisamos consumir
        docs = []
        for chunk in load_corpus_txt(path):
            docs.extend(chunk)
        return docs
    elif format == 'csv':
        docs = []
        for chunk in load_corpus_csv(path, text_column):
            docs.extend(chunk)
        return docs
    elif format == 'json':
        docs = []
        for chunk in load_corpus_json(path, text_column or 'text'):
            docs.extend(chunk)
        return docs
    else:
        raise ValueError(f"Formato não suportado: {format}")
```

---

### 3.7 API para Integração Programática

```python
def load_from_dataframe(df: pd.DataFrame, text_column: str = None) -> list[str]:
    """Interface simplificada para aceitar DataFrame.

    Args:
        df: DataFrame do pandas
        text_column: Nome da coluna de texto (usa primeira se não especificada)

    Returns:
        Lista de documentos
    """
    if text_column is None:
        text_column = df.columns[0]
    return load_corpus_from_dataframe(df, text_column)
```

---

## 4. Funções de Pré-processamento

### 4.1 Processamento em Batches (INDISPENSÁVEL)

Para corpora grandes, todo o pré-processamento deve ser feito em batches para evitar estouro de memória.

```python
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
        batch_size: int = 50000
    ):
        self.config = {
            'lowercase': lowercase,
            'strip': strip,
            'min_len': min_len,
            'max_len': max_len,
            'remove_special': remove_special,
            'remove_digits': remove_digits,
            'remove_urls': remove_urls,
            'remove_emails': remove_emails,
            'deduplicate': deduplicate,
            'strip_accents': strip_accents,
        }
        self.batch_size = batch_size
        self._deduplication_set = set() if deduplicate else None

    def process_stream(self, documents: Iterator[list[str]]) -> Iterator[list[str]]:
        """Processa documentos em stream (iterator de lists).

        Args:
            documents: Iterator onde cada item é uma lista de documentos

        Yields:
            Listas de documentos processados
        """
        logger = logging.getLogger()
        total_input = 0
        total_output = 0

        for batch_idx, batch in enumerate(documents):
            total_input += len(batch)
            processed = self._process_batch(batch)
            total_output += len(processed)

            if batch_idx % 10 == 0:
                logger.debug("Processado batch %d: %d -> %d docs", batch_idx, len(batch), len(processed))

            yield processed

        logger.info(
            "Pré-processamento completo: %d docs -> %d docs",
            total_input, total_output
        )

    def _process_batch(self, docs: list[str]) -> list[str]:
        """Processa um único batch de documentos."""
        df = pd.DataFrame({'text': docs})

        # Lowercase
        if self.config['lowercase']:
            df['text'] = df['text'].str.lower()

        # Strip
        if self.config['strip']:
            df['text'] = df['text'].str.strip()

        # Filtrar vazios
        df = df[df['text'].str.len() > 0]

        # min_len
        if self.config['min_len']:
            df = df[df['text'].str.len() >= self.config['min_len']]

        # max_len
        if self.config['max_len']:
            df = df[df['text'].str.len() <= self.config['max_len']]

        # remove_special
        if self.config['remove_special']:
            df['text'] = df['text'].str.replace(r'[^a-zA-Z0-9\s]', '', regex=True)

        # remove_digits
        if self.config['remove_digits']:
            df['text'] = df['text'].str.replace(r'\d+', '', regex=True)

        # remove_urls
        if self.config['remove_urls']:
            df['text'] = df['text'].str.replace(r'https?://\S+', '', regex=True)

        # remove_emails
        if self.config['remove_emails']:
            df['text'] = df['text'].str.replace(r'\S+@\S+', '', regex=True)

        # deduplicate (com memória)
        if self.config['deduplicate'] and self._deduplication_set is not None:
            original_len = len(df)
            df = df[~df['text'].isin(self._deduplication_set)]
            self._deduplication_set.update(df['text'].tolist())
            logger = logging.getLogger()
            logger.debug("Batch: %d duplicatas removidas", original_len - len(df))

        # strip_accents
        if self.config['strip_accents']:
            df['text'] = df['text'].str.normalize('NFD').str.encode('ascii', errors='ignore').str.decode('utf-8')

        return df['text'].tolist()
```

---

### 4.2 Função Wrapper (para backward compatibility)

```python
def preprocess_corpus(docs: list[str], batch_size: int = 50000, **opts) -> list[str]:
    """Pré-processa documentos com suporte a batches.

    Args:
        docs: Lista de documentos
        batch_size: Tamanho do batch (padrão: 50000)
        **opts: Opções de pré-processamento (same as BatchPreprocessor)

    Returns:
        Lista de documentos processados
    """
    # Se lista pequena, processar diretamente
    if len(docs) <= batch_size:
        return _preprocess_direct(docs, **opts)

    # Processar em batches
    preprocessor = BatchPreprocessor(batch_size=batch_size, **opts)
    result = []
    for batch in preprocessor.process_stream([docs[i:i+batch_size] for i in range(0, len(docs), batch_size)]):
        result.extend(batch)
    return result
```

---

### 4.3 Função Original (para uso interno em batches pequenos)

```python
def _preprocess_direct(docs: list[str], **opts) -> list[str]:
    """Processamento direto (sem batches) para listas pequenas."""
    logger = logging.getLogger()
    original_count = len(docs)

    df = pd.DataFrame({'text': docs})

    if opts.get('lowercase', True):
        df['text'] = df['text'].str.lower()

    if opts.get('strip', True):
        df['text'] = df['text'].str.strip()

    df = df[df['text'].str.len() > 0]

    if opts.get('min_len'):
        df = df[df['text'].str.len() >= opts['min_len']]

    if opts.get('max_len'):
        df = df[df['text'].str.len() <= opts['max_len']]

    if opts.get('remove_special'):
        df['text'] = df['text'].str.replace(r'[^a-zA-Z0-9\s]', '', regex=True)

    if opts.get('remove_digits'):
        df['text'] = df['text'].str.replace(r'\d+', '', regex=True)

    if opts.get('remove_urls'):
        df['text'] = df['text'].str.replace(r'https?://\S+', '', regex=True)

    if opts.get('remove_emails'):
        df['text'] = df['text'].str.replace(r'\S+@\S+', '', regex=True)

    if opts.get('deduplicate'):
        before = len(df)
        df = df.drop_duplicates(subset=['text'])
        logger.info("Removidas %d duplicatas", before - len(df))

    if opts.get('strip_accents'):
        df['text'] = df['text'].str.normalize('NFD').str.encode('ascii', errors='ignore').str.decode('utf-8')

    final_count = len(df)
    logger.info(
        "Pré-processamento: %d docs -> %d docs (%d removidos)",
        original_count, final_count, original_count - final_count
    )

    return df['text'].tolist()
```

---

## 5. Estatísticas do Corpus

### 5.1 Estatísticas Detalhadas

```python
def get_corpus_stats(docs: list[str], sample_size: int = 10000) -> pd.DataFrame:
    """Retorna estatísticas descritivas do corpus.

    Para corpora muito grandes, calcula estatísticas baseadas em amostra.

    Args:
        docs: Lista de documentos
        sample_size: Tamanho máximo para cálculo exato (padrão: 10000)

    Returns:
        DataFrame com métricas
    """
    if len(docs) <= sample_size:
        df = pd.DataFrame({'text': docs})
    else:
        # Amostragem para documentos muito grandes
        import random
        sample = random.sample(docs, sample_size)
        df = pd.DataFrame({'text': sample})
        logging.info("Estatísticas calculadas sobre amostra de %d documentos", sample_size)

    lengths = df['text'].str.len()

    stats = pd.DataFrame({
        'métrica': [
            'total_documentos',
            'caracteres_mín',
            'caracteres_máx',
            'caracteres_média',
            'caracteres_mediana',
            'caracteres_desvio_pad',
            'documentos_vazios',
            'documentos_únicos'
        ],
        'valor': [
            len(docs),
            lengths.min(),
            lengths.max(),
            round(lengths.mean(), 2),
            round(lengths.median(), 2),
            round(lengths.std(), 2),
            (lengths == 0).sum(),
            len(set(docs))
        ]
    })

    return stats
```

### 5.2 Estatísticas Avançadas (para grandes corpus)

```python
def get_corpus_stats_streaming(doc_iterator: Iterator[list[str]], sample_size: int = 10000) -> pd.DataFrame:
    """Estatísticas para processamento em streaming.

    Args:
        doc_iterator: Iterator de batches de documentos
        sample_size: Tamanho da amostra para estatísticas

    Returns:
        DataFrame com métricas
    """
    import random
    all_docs = []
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

    # Calcular estatísticas
    lengths = [len(d) for d in all_docs[:sample_size]] if len(all_docs) > sample_size else [len(d) for d in all_docs]

    stats = pd.DataFrame({
        'métrica': [
            'total_documentos',
            'caracteres_total',
            'caracteres_mín',
            'caracteres_máx',
            'caracteres_média',
            'caracteres_mediana',
            'documentos_vazios'
        ],
        'valor': [
            total_docs,
            total_chars,
            min(lengths) if lengths else 0,
            max(lengths) if lengths else 0,
            round(sum(lengths)/len(lengths), 2) if lengths else 0,
            sorted(lengths)[len(lengths)//2] if lengths else 0,
            empty_count
        ]
    })

    return stats
```

---

## 6. Interface CLI (Novos Argumentos)

Adicionar ao `argparse` em `main()`:

```python
# Grupo de argumentos de entrada
input_group = parser.add_argument_group('Entrada de dados')
input_group.add_argument(
    '--input-format',
    type=str,
    choices=['txt', 'csv', 'json', 'auto'],
    default='auto',
    help='Formato do arquivo de entrada (padrão: auto-detectar)'
)
input_group.add_argument(
    '--text-column',
    type=str,
    default=None,
    dest='text_column',
    help='Nome da coluna com texto (CSV/JSON/DataFrame)'
)
input_group.add_argument(
    '--batch-size',
    type=int,
    default=50000,
    dest='batch_size',
    help='Tamanho do batch para processar arquivos grandes'
)

# Grupo de pré-processamento
preprocess_group = parser.add_argument_group('Pré-processamento')
preprocess_group.add_argument(
    '--no-lowercase',
    action='store_true',
    help='Não converter texto para minúsculas'
)
preprocess_group.add_argument(
    '--min-len',
    type=int,
    default=None,
    dest='min_len',
    help='Tamanho mínimo de documento (caracteres)'
)
preprocess_group.add_argument(
    '--max-len',
    type=int,
    default=None,
    dest='max_len',
    help='Tamanho máximo de documento (caracteres)'
)
preprocess_group.add_argument(
    '--deduplicate',
    action='store_true',
    help='Remover documentos duplicados'
)
preprocess_group.add_argument(
    '--remove-special',
    action='store_true',
    dest='remove_special',
    help='Remover caracteres especiais (manter apenas letras e números)'
)
preprocess_group.add_argument(
    '--remove-urls',
    action='store_true',
    dest='remove_urls',
    help='Remover URLs do texto'
)
preprocess_group.add_argument(
    '--remove-emails',
    action='store_true',
    dest='remove_emails',
    help='Remover endereços de email do texto'
)
preprocess_group.add_argument(
    '--stats',
    action='store_true',
    help='Exibir estatísticas do corpus e sair'
)
```

**Exemplos de uso**:
```bash
# CSV com coluna específica
python generate_wordcloud.py --input dados.csv --input-format csv --text-column "review_text" -o nuvem.png

# Arquivo grande com batches
python generate_wordcloud.py --input huge_corpus.txt --batch-size 100000 --deduplicate -o nuvem.png

# Remover duplicatas e URLs
python generate_wordcloud.py --input corpus.txt --deduplicate --remove-urls -o nuvem.png

# Ver estatísticas apenas
python generate_wordcloud.py --input dados.csv --text-column "text" --stats
```

---

## 7. Fluxo Integrado no main()

```python
def main():
    # ... (parser existente)

    setup_logging(args.verbose, args.log_file)

    # Carregar documentos com base no formato
    logging.info("Carregando documentos de '%s'...", args.input)

    # Detectar se é arquivo grande para usar streaming
    file_size = Path(args.input).stat().st_size if Path(args.input).exists() else 0
    use_streaming = file_size > 100 * 1024 * 1024  # > 100MB

    docs = load_documents_advanced(
        path=args.input,
        format=None if args.input_format == 'auto' else args.input_format,
        text_column=args.text_column
    )

    # Aplicar pré-processamento (com suporte a batches)
    preprocess_opts = {
        'lowercase': not args.no_lowercase,
        'min_len': args.min_len,
        'max_len': args.max_len,
        'deduplicate': args.deduplicate,
        'remove_special': args.remove_special,
        'remove_urls': args.remove_urls,
        'remove_emails': args.remove_emails,
    }

    # Verificar se devemos usar processamento em batches
    if len(docs) > args.batch_size:
        logging.info("Documentos (%d) excedem batch_size (%d). Processando em batches.",
                     len(docs), args.batch_size)
        docs = preprocess_corpus(docs, batch_size=args.batch_size, **preprocess_opts)
    else:
        docs = preprocess_corpus(docs, **preprocess_opts)

    # Estatísticas (se solicitado)
    if args.stats:
        stats = get_corpus_stats(docs)
        print(stats.to_string(index=False))
        return

    # Continuação normal...
    vectorizer, tfidf_matrix = compute_tfidf(docs, ...)
```

---

## 8. Considerações de Performance (INDISPENSÁVEL)

### 8.1 Estratégia de Detecção Automática

```python
def get_processing_strategy(path: str, doc_count_hint: int = None) -> dict:
    """Determina estratégia de processamento baseada no tamanho.

    Args:
        path: Caminho do arquivo
        doc_count_hint: Hint opcional do número de documentos (para arquivos sem metadata)

    Returns:
        Dict com estratégia: {
            'use_streaming': bool,
            'batch_size': int,
            'method': 'direct' | 'chunk' | 'sample'
        }
    """
    if not Path(path).exists():
        return {'use_streaming': False, 'batch_size': 50000, 'method': 'direct'}

    file_size = Path(path).stat().st_size

    # Mapear tamanho do arquivo para estratégia
    if file_size > 500 * 1024 * 1024:  # > 500MB
        return {
            'use_streaming': True,
            'batch_size': 20000,
            'method': 'chunk'
        }
    elif file_size > 100 * 1024 * 1024:  # > 100MB
        return {
            'use_streaming': True,
            'batch_size': 50000,
            'method': 'chunk'
        }
    elif doc_count_hint and doc_count_hint > 1000000:  # > 1M docs
        return {
            'use_streaming': True,
            'batch_size': 100000,
            'method': 'sample'
        }

    return {'use_streaming': False, 'batch_size': 50000, 'method': 'direct'}
```

### 8.2 Limites e Warnigns

```python
class ProcessingLimits:
    # Limites de segurança
    MAX_FILE_SIZE_MB = 2000  # 2GB
    MAX_DOCS_IN_MEMORY = 500000
    DEFAULT_BATCH_SIZE = 50000
    LARGE_BATCH_SIZE = 100000

    @classmethod
    def validate_input(cls, path: str = None, doc_count: int = None):
        """Valida se o input está dentro de limites seguros."""
        logger = logging.getLogger()

        if path and Path(path).exists():
            file_size_mb = Path(path).stat().st_size / (1024 * 1024)
            if file_size_mb > cls.MAX_FILE_SIZE_MB:
                logger.warning(
                    "Arquivo muito grande (%sMB). Considere usar chunks menores.",
                    round(file_size_mb, 2)
                )

        if doc_count and doc_count > cls.MAX_DOCS_IN_MEMORY:
            logger.warning(
                "Muitos documentos (%d). Processando em batches pode ser mais eficiente.",
                doc_count
            )
```

### 8.3 Pipeline Completo com Processamento em Batches

```python
def process_corpus_full_pipeline(
    path: str,
    format: str = None,
    text_column: str = None,
    preprocess_opts: dict = None,
    batch_size: int = 50000,
    return_iterator: bool = False
):
    """Pipeline completo com suporte a arquivos grandes.

    Args:
        path: Caminho do arquivo
        format: Formato ('txt', 'csv', 'json', 'auto')
        text_column: Coluna de texto
        preprocess_opts: Opções de pré-processamento
        batch_size: Tamanho do batch
        return_iterator: Se True, retorna iterator ao invés de lista

    Returns:
        Lista de documentos ou Iterator de batches processados
    """
    strategy = get_processing_strategy(path)
    logger = logging.getLogger()

    logger.info("Estratégia de processamento: %s (batch_size=%d)",
                strategy['method'], strategy['batch_size'])

    # Ajustar batch_size baseado na estratégia
    effective_batch_size = min(batch_size, strategy['batch_size'])

    # Carregar com chunks
    if format is None:
        format = detect_format(path)

    if format == 'txt':
        doc_iterator = load_corpus_txt(path, chunk_size=effective_batch_size)
    elif format == 'csv':
        doc_iterator = load_corpus_csv(path, text_column, chunk_size=effective_batch_size)
    elif format == 'json':
        doc_iterator = load_corpus_json(path, text_column or 'text', chunk_size=effective_batch_size)
    else:
        raise ValueError(f"Formato não suportado: {format}")

    # Pré-processador
    preprocessor = BatchPreprocessor(
        batch_size=effective_batch_size,
        **(preprocess_opts or {})
    )

    # Processar em stream
    processed_iterator = preprocessor.process_stream(doc_iterator)

    if return_iterator:
        return processed_iterator
    else:
        # Consumir todo o iterator
        all_docs = []
        total = 0
        for batch in processed_iterator:
            all_docs.extend(batch)
            total += len(batch)
            logger.debug("Batch processado: %d docs (total: %d)", len(batch), total)

        logger.info("Total de documentos processados: %d", len(all_docs))
        return all_docs
```

### 8.4 Logging de Performance

```python
def log_performance_stats(start_time: float, doc_count: int, file_size: int = None):
    """Log de estatísticas de performance."""
    elapsed = time.time() - start_time
    logger = logging.getLogger()

    logger.info("=" * 60)
    logger.info("ESTATÍSTICAS DE PERFORMANCE")
    logger.info("=" * 60)
    logger.info("Tempo total: %.2f segundos", elapsed)
    logger.info("Documentos processados: %d", doc_count)
    if elapsed > 0:
        logger.info("Throughput: %.2f docs/segundo", doc_count / elapsed)
    if file_size:
        logger.info("Tamanho do arquivo: %.2f MB", file_size / (1024 * 1024))
    if doc_count > 0 and file_size:
        avg_doc_size = file_size / doc_count
        logger.info("Tamanho médio por documento: %.2f bytes", avg_doc_size)
    logger.info("=" * 60)
```

---

## 9. Testes

### 9.1 Testes Unitários do Loader

```python
# tests/test_corpus_loader.py
import pytest
import pandas as pd
from pathlib import Path
from generate_wordcloud.corpus.loader import (
    detect_format,
    load_corpus_txt,
    load_corpus_csv,
    load_corpus_from_dataframe,
    load_corpus_json
)
from generate_wordcloud.corpus.preprocessor import (
    preprocess_corpus,
    BatchPreprocessor
)

@pytest.fixture
def temp_csv(tmp_path):
    df = pd.DataFrame({'text': ['doc1', 'doc2', 'doc3']})
    path = tmp_path / "test.csv"
    df.to_csv(path, index=False)
    return path

@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({'content': ['a', 'b', 'c'], 'id': [1, 2, 3]})

def test_detect_format():
    assert detect_format('data.txt') == 'txt'
    assert detect_format('data.csv') == 'csv'
    assert detect_format('data.json') == 'json'

def test_load_corpus_csv_with_column(temp_csv):
    docs = load_corpus_csv(str(temp_csv), text_column='text')
    assert docs == ['doc1', 'doc2', 'doc3']

def test_load_corpus_csv_auto_column(temp_csv):
    docs = load_corpus_csv(str(temp_csv))  # sem especificar coluna
    assert len(docs) == 3

def test_load_corpus_from_dataframe(sample_dataframe):
    docs = load_corpus_from_dataframe(sample_dataframe, 'content')
    assert docs == ['a', 'b', 'c']

def test_load_corpus_from_dataframe_no_column(sample_dataframe):
    docs = load_corpus_from_dataframe(sample_dataframe)  # usa primeira coluna
    assert docs == ['a', 'b', 'c']

def test_preprocess_lowercase():
    docs = ['Hello World', 'PYTHON TEST']
    result = preprocess_corpus(docs, lowercase=True)
    assert result == ['hello world', 'python test']

def test_preprocess_min_len():
    docs = ['a', 'abc', 'abcdef']
    result = preprocess_corpus(docs, min_len=3)
    assert result == ['abc', 'abcdef']

def test_preprocess_deduplicate():
    docs = ['unique', 'duplicate', 'duplicate']
    result = preprocess_corpus(docs, deduplicate=True)
    assert len(result) == 2

def test_preprocess_remove_urls():
    docs = ['Visit https://example.com now', 'No url here']
    result = preprocess_corpus(docs, remove_urls=True)
    assert 'https://' not in result[0]

def test_batch_preprocessor_small():
    docs = ['doc1', 'doc2', 'doc3']
    result = preprocess_corpus(docs, batch_size=2, lowercase=True)
    assert result == ['doc1', 'doc2', 'doc3']
```

### 9.2 Testes de Performance

```python
def test_large_file_chunk_processing(tmp_path):
    """Testa processamento de arquivo grande em chunks."""
    # Criar arquivo grande (> 100MB simulados com dados menores)
    large_file = tmp_path / "large.txt"
    docs_per_line = "texto de exemplo para teste de performance\n"
    # Criar arquivo com 10000 linhas
    with open(large_file, 'w') as f:
        for _ in range(10000):
            f.write(docs_per_line)

    # Processar
    result = list(load_corpus_txt(str(large_file), chunk_size=1000))
    assert len(result) > 0

def test_memory_limit_warning(tmp_path):
    """Testa warning para arquivo muito grande."""
    large_file = tmp_path / "large.csv"
    # Criar CSV grande
    df = pd.DataFrame({'text': ['doc ' + str(i) for i in range(100000)]})
    df.to_csv(large_file, index=False)

    # O teste verifica que o processamento não falha
    docs = list(load_corpus_csv(str(large_file), chunk_size=10000))
    total = sum(len(chunk) for chunk in docs)
    assert total == 100000
```

### 9.3 Testes de Integração CLI

```python
def test_cli_csv_input(tmp_path):
    df = pd.DataFrame({'review': ['good', 'bad', 'neutral']})
    csv_path = tmp_path / "reviews.csv"
    df.to_csv(csv_path, index=False)

    result = runner.invoke(main, [
        '--input', str(csv_path),
        '--input-format', 'csv',
        '--text-column', 'review',
        '--output', str(tmp_path / 'out.png'),
        '--max-features', '10'
    ])
    assert result.exit_code == 0
    assert '3 docs válidos' in result.output

def test_cli_stats(tmp_path):
    txt_path = tmp_path / "docs.txt"
    txt_path.write_text("short\nmedium length\nthis is a longer document")

    result = runner.invoke(main, [
        '--input', str(txt_path),
        '--stats'
    ])
    assert result.exit_code == 0
    assert 'total_documentos' in result.output

def test_cli_filter_by_length(tmp_path):
    txt_path = tmp_path / "docs.txt"
    txt_path.write_text("a\nabc\nabcdef\nabcdefgh")

    result = runner.invoke(main, [
        '--input', str(txt_path),
        '--min-len', '4',
        '--max-len', '8'
    ])
    assert result.exit_code == 0
```

---

## 10. Requirements.txt Atualizado

```text
scikit-learn>=1.0
wordcloud>=1.9
numpy>=1.21
pytest>=7.0
pandas>=1.5
```

---

## 11. Matriz de Formatos Suportados

| Formato | Extensões | Entrada | Suporte a Batches |
|---------|-----------|---------|-------------------|
| Texto puro | .txt | Arquivo | Sim |
| CSV | .csv | Arquivo | Sim |
| JSON | .json, .jsonl | Arquivo | Sim |
| DataFrame | - | pd.DataFrame | Sim (via API) |

---

## 12. Possíveis Extensões (AGORA COMO PASSOS DETALHADOS DE IMPLEMENTAÇÃO)

### 12.1 Suporte a Banco de Dados

Implementar conexão direta com SQLite e PostgreSQL.

```python
# Implementar: corpus/database_loader.py

def load_corpus_from_sqlite(db_path: str, query: str, text_column: str) -> Iterator[list[str]]:
    """Carrega documentos de banco SQLite."""
    import sqlite3

    conn = sqlite3.connect(db_path)
    cursor = conn.execute(query)

    batch = []
    for row in cursor:
        text = row[text_column]
        if text and text.strip():
            batch.append(text)
            if len(batch) >= 10000:
                yield batch
                batch = []

    if batch:
        yield batch

    conn.close()

def load_corpus_from_postgresql(connection_string: str, query: str, text_column: str) -> Iterator[list[str]]:
    """Carrega documentos de banco PostgreSQL."""
    import psycopg2

    conn = psycopg2.connect(connection_string)
    cursor = conn.cursor()
    cursor.execute(query)

    batch = []
    for row in cursor:
        text = row[text_column]
        if text and text.strip():
            batch.append(str(text))
            if len(batch) >= 10000:
                yield batch
                batch = []

    if batch:
        yield batch

    cursor.close()
    conn.close()
```

**CLI**:
```python
parser.add_argument('--db-connection', help='String de conexão para banco de dados')
parser.add_argument('--db-query', help='Query SQL para buscar textos')
```

---

### 12.2 Plugins de Limpeza Customizados

Permitir funções de pré-processamento definidas pelo usuário.

```python
# Implementar: corpus/custom_pipeline.py

class CustomPreprocessor:
    """Permite funções customizadas de pré-processamento."""

    def __init__(self):
        self.filters: list[Callable[[str], str]] = []

    def add_filter(self, func: Callable[[str], str]):
        """Adiciona uma função de filtro.

        Args:
            func: Função que recebe uma string e retorna string processada
        """
        self.filters.append(func)

    def apply(self, text: str) -> str:
        """Aplica todos os filtros."""
        for f in self.filters:
            text = f(text)
        return text
```

**Exemplo de uso**:
```python
def remove_brackets(text):
    return re.sub(r'\[.*?\]', '', text)

custom = CustomPreprocessor()
custom.add_filter(remove_brackets)
```

---

### 12.3 Pipeline de Transformações

Encadenar múltiplas transformações com estado.

```python
# Implementar: corpus/pipeline.py

from typing import List, Dict, Any, Optional, Callable

class TextProcessingPipeline:
    """Pipeline encadeado de transformações de texto."""

    def __init__(self):
        self.steps: List[Dict[str, Any]] = []

    def add_step(
        self,
        name: str,
        func: Callable,
        params: Optional[Dict] = None
    ):
        """Adiciona um passo ao pipeline."""
        self.steps.append({
            'name': name,
            'func': func,
            'params': params or {}
        })

    def execute(self, docs: List[str]) -> List[str]:
        """Executa todo o pipeline."""
        result = docs
        for step in self.steps:
            func = step['func']
            params = step['params']
            result = func(result, **params)
            logging.debug("Pipeline: %s -> %d docs", step['name'], len(result))
        return result

    def to_config(self) -> Dict:
        """Serializa pipeline para config."""
        return {
            'steps': [
                {'name': s['name'], 'params': s['params']}
                for s in self.steps
            ]
        }
```

---

### 12.4 Cache de Pré-processamento

Salvar resultado intermediário para reutilização.

```python
# Implementar: corpus/cache.py

import pickle
import hashlib
from datetime import datetime

class PreprocessingCache:
    """Cache de resultados de pré-processamento."""

    def __init__(self, cache_dir: str = '.cache'):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

    def _get_cache_key(self, path: str, config: dict) -> str:
        """Gera chave de cache baseada no arquivo e config."""
        content = f"{path}:{sorted(config.items())}"
        return hashlib.md5(content.encode()).hexdigest()

    def get(self, path: str, config: dict) -> Optional[List[str]]:
        """Recupera cache se válido."""
        key = self._get_cache_key(path, config)
        cache_file = self.cache_dir / f"{key}.pkl"

        if cache_file.exists():
            mtime = cache_file.stat().st_mtime
            file_mtime = Path(path).stat().st_mtime

            if mtime > file_mtime:
                with open(cache_file, 'rb') as f:
                    logging.info("Cache encontrado: %s", cache_file)
                    return pickle.load(f)

        return None

    def save(self, path: str, config: dict, docs: List[str]):
        """Salva resultado em cache."""
        key = self._get_cache_key(path, config)
        cache_file = self.cache_dir / f"{key}.pkl"

        with open(cache_file, 'wb') as f:
            pickle.dump(docs, f)

        logging.info("Cache salvo: %s (%d docs)", cache_file, len(docs))
```

**CLI**:
```python
parser.add_argument('--cache', action='store_true', help='Usar cache de pré-processamento')
```

---

### 12.5 Streaming Real (para arquivos muito grandes)

Processar sem carregar nada na memória.

```python
# Implementar: corpus/stream_processor.py

class StreamProcessor:
    """Processador de streaming que não carrega tudo em memória."""

    def __init__(self, vectorizer: TfidfVectorizer, batch_size: int = 10000):
        self.vectorizer = vectorizer
        self.batch_size = batch_size
        self.global_weights = None

    def process_stream(self, doc_iterator: Iterator[list[str]]):
        """Processa documentos em streaming.

        Args:
            doc_iterator: Iterator de batches de documentos
        """
        import numpy as np

        first_batch = True

        for batch in doc_counts:
            # Transformar batch
            tfidf_batch = self.vectorizer.transform(batch)

            if first_batch:
                # Inicializar agregação
                self.global_weights = np.asarray(tfidf_batch.sum(axis=0)).flatten()
                first_batch = False
            else:
                # Acumular
                self.global_weights += np.asarray(tfidf_batch.sum(axis=0)).flatten()

        return self.global_weights
```

---

## 13. Logging Detalhado

```python
# Exemplo de saída com estatísticas
2026-05-17 13:30:00 - INFO - Carregando documentos de 'dados.csv'...
2026-05-17 13:30:00 - INFO - Arquivo grande detectado (150MB). Processando em chunks.
2026-05-17 13:30:00 - INFO - Estratégia de processamento: chunk (batch_size=50000)
2026-05-17 13:30:00 - INFO - Batch 0: 50000 docs carregados
2026-05-17 13:30:00 - INFO - Batch 0 processado: 50000 -> 49800 docs
2026-05-17 13:30:00 - INFO - Batch 1: 50000 docs carregados
2026-05-17 13:30:00 - INFO - Batch 1 processado: 50000 -> 49750 docs
2026-05-17 13:30:00 - INFO - ...
2026-05-17 13:30:00 - INFO - Total de documentos processados: 497500
2026-05-17 13:30:00 - INFO - Pré-processamento: 500000 docs -> 497500 docs (2500 removidos)
2026-05-17 13:30:00 - INFO -   - lowercase: Aplicado
2026-05-17 13:30:00 - INFO -   - min_len: 10 (0 removidos)
2026-05-17 13:30:00 - INFO -   - max_len: 5000 (2500 removidos)
2026-05-17 13:30:00 - INFO -   - deduplicate: Removidas 0 duplicatas
2026-05-17 13:30:00 - INFO - ============================================================
2026-05-17 13:30:00 - INFO - ESTATÍSTICAS DE PERFORMANCE
2026-05-17 13:30:00 - INFO - Tempo total: 45.32 segundos
2026-05-17 13:30:00 - INFO - Documentos processados: 497500
2026-05-17 13:30:00 - INFO - Throughput: 10977.32 docs/segundo
2026-05-17 13:30:00 - INFO - Tamanho do arquivo: 150.00 MB
2026-05-17 13:30:00 - INFO - Tamanho médio por documento: 301.52 bytes
2026-05-17 13:30:00 - INFO - ============================================================
```

---

## 14. Responsabilidades de Implementação

- Atualizar README.md com novos argumentos
- Adicionar exemplos na pasta `examples/`
- Documentar formatos de entrada suportados
- Manter backwards compatibility com modo texto original
- Implementar testes de stress para arquivos grandes (> 1GB)
- Adicionar monitoring de memória durante processamento
- Documentar limites e warnings no código