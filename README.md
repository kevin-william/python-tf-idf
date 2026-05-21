# Python TF-IDF Word Cloud

Gera nuvens de palavras a partir de pesos **TF-IDF** (Term Frequency — Inverse Document Frequency) calculados sobre um corpus de documentos textuais.

O **TF-IDF** é uma métrica estatística que avalia a relevância de uma palavra em um documento dentro de um conjunto de documentos (corpus). Palavras muito frequentes em todos os documentos (como "o", "de", "que") recebem peso baixo, enquanto palavras distintivas de um documento específico recebem peso alto — ideal para destacar os termos mais significativos em uma nuvem de palavras.

## Pipeline de execução

```
[Arquivo de entrada / DataFrame]
         │
         ▼
[corpus.loader] ── detecção de formato (TXT / CSV / JSON / DataFrame)
    chunks para arquivos > 100 MB
         │
         ▼
[corpus.preprocessor] ── lowercase, strip, min/max len, deduplicação,
    remoção de URLs / e-mails / especiais   (batches de 50 000 docs)
         │
         ▼
[TfidfVectorizer] ── vetorização TF-IDF
         │
         ▼
[Agregação de pesos] ── sum ou mean
         │
         ▼
[WordCloud] ── imagem PNG
         │
    [Log duplo]
 terminal + arquivo
```

1. **Carregamento** — suporta TXT (uma linha = um documento), CSV, JSON/JSONL e `pd.DataFrame`. Arquivos maiores que 100 MB são processados em chunks para evitar estouro de memória.
2. **Pré-processamento** — limpeza e filtragem configuráveis via CLI ou API Python, com suporte a batches para grandes volumes.
3. **Vetorização TF-IDF** — o `TfidfVectorizer` do scikit-learn extrai os termos mais relevantes.
4. **Agregação** — os pesos TF-IDF de todos os documentos são combinados (`sum` ou `mean`).
5. **WordCloud** — a biblioteca `wordcloud` renderiza a imagem a partir do dicionário de pesos.
6. **Logs** — cada etapa é registrada simultaneamente no **terminal** e em **arquivo de texto**.

## Instalação

```bash
pip install -r requirements.txt
```

## Uso

### Execução básica (TXT)

```bash
python generate_wordcloud.py --input flow_baseline.txt --output wordcloud.png
```

### Entrada em CSV

```bash
python generate_wordcloud.py --input dados.csv --text-column "review_text" -o nuvem.png
```

### Entrada em JSON / JSONL

```bash
python generate_wordcloud.py --input corpus.json --text-column "body" -o nuvem.png
```

### Ver estatísticas do corpus antes de gerar a imagem

```bash
python generate_wordcloud.py --input dados.csv --text-column "text" --stats
```

### Pré-processamento avançado

```bash
# Remover duplicatas e URLs, filtrar documentos muito curtos
python generate_wordcloud.py --input corpus.txt --deduplicate --remove-urls --min-len 20 -o nuvem.png

# Arquivo grande com batch menor e sem conversão para minúsculas
python generate_wordcloud.py --input huge_corpus.txt --batch-size 20000 --no-lowercase -o nuvem.png

# Remover caracteres especiais, dígitos e e-mails
python generate_wordcloud.py --input corpus.txt --remove-special --remove-emails -o nuvem.png
```

### Com stop words, agregação por média e logs detalhados

```bash
python generate_wordcloud.py --input corpus.txt --stop-words english --method mean --verbose -o nuvem.png
```

### Logs em arquivo customizado

```bash
python generate_wordcloud.py --log-file execucao.log
```

Se `--log-file` não for informado, o log é salvo automaticamente em `<output>.log` (ex: `wordcloud.log`).

## Uso como biblioteca Python

O pacote `corpus` pode ser usado diretamente em outros pipelines:

```python
import pandas as pd
from corpus.loader import load_documents_advanced, load_from_dataframe
from corpus.preprocessor import preprocess_corpus
from corpus.stats import get_corpus_stats

# Carregar de arquivo CSV
docs = load_documents_advanced(path="dados.csv", text_column="review")

# Ou diretamente de um DataFrame
df = pd.read_parquet("dataset.parquet")
docs = load_from_dataframe(df, text_column="body")

# Pré-processar
docs = preprocess_corpus(
    docs,
    lowercase=True,
    deduplicate=True,
    remove_urls=True,
    min_len=10,
)

# Estatísticas
stats = get_corpus_stats(docs)
print(stats.to_string(index=False))
```

## Sistema de logging

O script grava logs simultaneamente em dois destinos:

| Destino | Nível padrão | Com `--verbose` |
|---------|-------------|-----------------|
| **Terminal** (stderr) | `INFO` | `DEBUG` |
| **Arquivo** (.log) | `DEBUG` (sempre) | `DEBUG` (sempre) |

## Opções da CLI

### Argumentos gerais

| Opção | Padrão | Descrição |
|-------|--------|-----------|
| `--input`, `-i` | `flow_baseline.txt` | Arquivo de entrada |
| `--output`, `-o` | `wordcloud.png` | Caminho da imagem de saída |
| `--max-features`, `-n` | `500` | Número máximo de termos do vetor TF-IDF |
| `--stop-words` | `None` | Stop words (ex: `english`) |
| `--method` | `sum` | Agregação: `sum` (soma) ou `mean` (média) |
| `--width` | `800` | Largura da imagem em pixels |
| `--height` | `400` | Altura da imagem em pixels |
| `--log-file` | `<output>.log` | Caminho do arquivo de log |
| `--verbose`, `-v` | `False` | Ativa logs DEBUG no terminal |

### Entrada de dados

| Opção | Padrão | Descrição |
|-------|--------|-----------|
| `--input-format` | `auto` | Formato do arquivo: `txt`, `csv`, `json` ou `auto` |
| `--text-column` | `None` | Nome da coluna com o texto (CSV/JSON) |
| `--batch-size` | `50000` | Tamanho do batch para arquivos grandes |

### Pré-processamento

| Opção | Padrão | Descrição |
|-------|--------|-----------|
| `--no-lowercase` | `False` | Não converter para minúsculas |
| `--min-len` | `None` | Comprimento mínimo do documento (caracteres) |
| `--max-len` | `None` | Comprimento máximo do documento (caracteres) |
| `--deduplicate` | `False` | Remover documentos duplicados |
| `--remove-special` | `False` | Remover caracteres especiais |
| `--remove-urls` | `False` | Remover URLs do texto |
| `--remove-emails` | `False` | Remover endereços de e-mail |
| `--stats` | `False` | Exibir estatísticas do corpus e sair |

## Formatos de entrada suportados

| Formato | Extensões | Chunks | Observação |
|---------|-----------|--------|------------|
| Texto puro | `.txt` | Sim | Uma linha = um documento |
| CSV | `.csv` | Sim | Delimitador auto-detectado (`,` `;` `\t`) |
| JSON | `.json` | Sim | Array de objetos: `[{"text": "..."}]` |
| JSON Lines | `.jsonl` | Sim | Um objeto JSON por linha |
| DataFrame | — | Sim | Via API Python (`load_from_dataframe`) |

## Estrutura do projeto

```
python-tf-idf/
├── generate_wordcloud.py     # Script principal
├── requirements.txt          # Dependências
├── README.md                 # Esta documentação
├── flow_baseline.txt         # Corpus de exemplo (TXT)
├── corpus/                   # Pacote de manipulação de corpus
│   ├── __init__.py
│   ├── loader.py             # Carregamento de múltiplos formatos
│   ├── preprocessor.py       # Limpeza e transformação (com batches)
│   └── stats.py              # Estatísticas descritivas
├── docs/
│   ├── plan-manipulate-corpus.md
│   └── plan-export-tfidf.md
└── tests/
    ├── __init__.py
    ├── test_wordcloud.py     # Testes do pipeline principal
    └── test_corpus_loader.py # Testes do pacote corpus (45 casos)
```

## Executar testes

```bash
pytest tests/ -v
```

## Dependências

| Biblioteca | Versão | Uso |
|-----------|--------|-----|
| scikit-learn | >= 1.0 | Vetorização TF-IDF |
| wordcloud | >= 1.9 | Renderização da nuvem |
| numpy | >= 1.21 | Manipulação de arrays |
| pandas | >= 1.5 | Carregamento e pré-processamento do corpus |
| pytest | >= 7.0 | Framework de testes |
