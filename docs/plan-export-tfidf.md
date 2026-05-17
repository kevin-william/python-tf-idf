# Plano 1 – Integrar Pandas para Analisar e Exportar Resultados do TF-IDF

## Objetivo
Gerar DataFrames com os dados do TF-IDF e permitir exportação para CSV/Excel, permitindo análise posterior dos pesos e frequências.

---

## 1. Dependências

Adicionar ao `requirements.txt`:
```text
pandas>=1.5
openpyxl>=3.0  # para Excel (.xlsx)
```

Instalar com:
```bash
pip install pandas openpyxl
```

---

## 2. Arquitetura Nova

### 2.1 Estrutura de Módulos
```
generate_wordcloud.py      # código original (inalterado)
├── new exports/
│   ├── tfidf_exporter.py  # funções de exportação
│   └── __init__.py
```

### 2.2 Novos Imports
```python
import pandas as pd
from pathlib import Path
from scipy.sparse import issparse
```

---

## 3. Funções a Criar

### 3.1 `export_tfidf_dataframe(vectorizer, tfidf_matrix, method: str) -> pd.DataFrame`

**Descrição**: Cria um DataFrame com os termos e seus pesos agregados.

**Parâmetros**:
- `vectorizer`: TfidfVectorizer já ajustado
- `tfidf_matrix`: matriz TF-IDF (sparse)
- `method`: 'sum' ou 'mean' (agregação)

**Retorno**: DataFrame com colunas:

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| term | str | Termo extraído |
| weight | float | Peso agregado (soma ou média) |
| idf | float | Score IDF original |
| doc_freq | int | Número de documentos onde o termo aparece |

**Lógica interna**:
```python
# Obter nomes dos termos
feature_names = vectorizer.get_feature_names_out()

# Scores IDF
idf_scores = vectorizer.idf_

# Frequência de documentos (non-zero count por coluna)
doc_freq = np.asarray((tfidf_matrix > 0).sum(axis=0)).flatten()

# Pesos agregados
if method == 'sum':
    weights = np.asarray(tfidf_matrix.sum(axis=0)).flatten()
else:
    weights = np.asarray(tfidf_matrix.mean(axis=0)).flatten()

# Criar DataFrame
df = pd.DataFrame({
    'term': feature_names,
    'weight': weights,
    'idf': idf_scores,
    'doc_freq': doc_freq
})

# Ordenar por weight descending
df = df.sort_values('weight', ascending=False).reset_index(drop=True)
```

**Logging**:
- INFO: "Exportando DataFrame com X termos..."
- DEBUG: "Peso total: Y.YY, IDF médio: Z.ZZ"

---

### 3.2 `export_document_matrix(tfidf_matrix, vectorizer) -> pd.DataFrame`

**Descrição**: Cria DataFrame documento-termo (matriz TF-IDF completa).

**Parâmetros**:
- `tfidf_matrix`: matriz TF-IDF
- `vectorizer`: TfidfVectorizer

**Retorno**: DataFrame sparse (ou dense se o corpus for pequeno):

| | term1 | term2 | term3 | ... |
|---|-------|-------|-------|-----|
| doc_0 | 0.12 | 0.00 | 0.45 | ... |
| doc_1 | 0.00 | 0.88 | 0.00 | ... |

**Observações**:
- Se `tfidf_matrix.shape[0] * tfidf_matrix.shape[1] > 10_000_000`, manter sparse
- Usar `pd.DataFrame.sparse` se disponível, ou `scipy.sparse`
- Adicionar coluna índice: 'doc_0', 'doc_1', ...

---

### 3.3 `export_to_csv(df, path: str) -> None`

**Descrição**: Exporta DataFrame para CSV.

**Features**:
- UTF-8 com BOM (compatibilidade Excel)
- Separador vírgula
- Header sempre incluso

---

### 3.4 `export_to_excel(df_dict: dict, path: str) -> None`

**Descrição**: Exporta múltiplos DataFrames como sheets Excel.

**Parâmetros**:
- `df_dict`: dict com `{sheet_name: DataFrame}`

**Sheets sugeridos**:
- `terms`: DataFrame de termos (similar ao CSV)
- `documents`: Document-term matrix (se solicitado)
- `summary`: Estatísticas gerais (total docs, total terms, método usado)

---

### 3.5 `generate_summary_stats(vectorizer, tfidf_matrix, word_weights) -> pd.DataFrame`

**Descrição**: Gera DataFrame com estatísticas resumidas do processamento.

**Retorno**: DataFrame 1 linha:

| Métrica | Valor |
|---------|-------|
| total_documents | 1250 |
| total_terms | 468 |
| method | sum |
| total_weight | 1245.67 |
| mean_weight | 2.66 |
| max_weight | 15.32 |
| min_weight | 0.01 |
| mean_idf | 4.12 |
| sparsity | 0.87 |

---

## 4. Interface CLI (Novos Argumentos)

Adicionar ao `argparse` em `main()`:

```python
# Grupo de argumentos de exportação
export_group = parser.add_argument_group('Exportação de dados')
export_group.add_argument(
    '--export-csv',
    type=str,
    default=None,
    help='Caminho para exportar DataFrame de termos em CSV'
)
export_group.add_argument(
    '--export-excel',
    type=str,
    default=None,
    help='Caminho para exportar resultados em Excel (.xlsx)'
)
export_group.add_argument(
    '--export-document-matrix',
    action='store_true',
    help='Incluir matriz documento-termo na exportação (Excel)'
)
export_group.add_argument(
    '--include-summary',
    action='store_true',
    help='Incluir aba de resumo estatístico no Excel'
)
```

**Exemplos de uso**:
```bash
# Exportar apenas CSV
python generate_wordcloud.py --input corpus.txt --export-csv termos.csv

# Exportar Excel completo
python generate_wordcloud.py --input corpus.txt --export-excel resultados.xlsx --export-document-matrix --include-summary

# Combinar com geração de wordcloud
python generate_wordcloud.py -i corpus.txt -o nuvem.png --export-csv pesos.csv
```

---

## 5. Integração no main()

```python
def main():
    # ... (código existente inalterado até o try)

    try:
        docs = load_documents(args.input)
        vectorizer, tfidf_matrix = compute_tfidf(
            docs,
            max_features=args.max_features,
            stop_words=args.stop_words,
        )
        word_weights = get_global_weights(vectorizer, tfidf_matrix, method=args.method)

        # --- NOVO: Exportação de dados ---
        if args.export_csv or args.export_excel:
            df_terms = export_tfidf_dataframe(
                vectorizer, tfidf_matrix, args.method
            )

            if args.export_csv:
                export_to_csv(df_terms, args.export_csv)
                logging.info("CSV exportado: %s", args.export_csv)

            if args.export_excel:
                sheets = {'terms': df_terms}
                if args.export_document_matrix:
                    df_docs = export_document_matrix(tfidf_matrix, vectorizer)
                    sheets['documents'] = df_docs
                if args.include_summary:
                    df_summary = generate_summary_stats(
                        vectorizer, tfidf_matrix, word_weights
                    )
                    sheets['summary'] = df_summary
                export_to_excel(sheets, args.export_excel)
                logging.info("Excel exportado: %s", args.export_excel)

        # Continuação normal (wordcloud)
        wc = generate_wordcloud(word_weights, width=args.width, height=args.height)
        save_wordcloud(wc, args.output)

    # ... (resto inalterado)
```

---

## 6. Testes

### 6.1 Testes Unitários

```python
# tests/test_tfidf_exporter.py
import pytest
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from generate_wordcloud.tfidf_exporter import (
    export_tfidf_dataframe,
    export_document_matrix,
    generate_summary_stats
)

@pytest.fixture
def sample_data():
    docs = ["hello world", "world of data", "data science and more"]
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(docs)
    return vectorizer, tfidf

def test_export_tfidf_dataframe(sample_data):
    vectorizer, tfidf = sample_data
    df = export_tfidf_dataframe(vectorizer, tfidf, method='sum')
    assert 'term' in df.columns
    assert 'weight' in df.columns
    assert 'idf' in df.columns
    assert 'doc_freq' in df.columns
    assert len(df) == 7  # unique terms

def test_export_document_matrix(sample_data):
    vectorizer, tfidf = sample_data
    df = export_document_matrix(tfidf, vectorizer)
    assert df.shape == (3, 7)

def test_generate_summary_stats(sample_data):
    vectorizer, tfidf = sample_data
    stats = generate_summary_stats(vectorizer, tfidf, {})
    assert 'total_documents' in stats.columns
    assert stats['total_documents'].iloc[0] == 3
```

### 6.2 Testes de Integração

```python
def test_cli_export_csv(tmp_path, capsys):
    output_csv = tmp_path / "terms.csv"
    result = runner.invoke(main, [
        '--input', 'tests/fixtures/sample.txt',
        '--export-csv', str(output_csv),
        '--max-features', '10'
    ])
    assert result.exit_code == 0
    assert output_csv.exists()
    df = pd.read_csv(output_csv)
    assert len(df) <= 10

def test_cli_export_excel_with_docs(tmp_path):
    output_xlsx = tmp_path / "result.xlsx"
    result = runner.invoke(main, [
        '--input', 'tests/fixtures/sample.txt',
        '--export-excel', str(output_xlsx),
        '--export-document-matrix',
        '--include-summary'
    ])
    assert result.exit_code == 0
    # Verificar sheets
    wb = load_workbook(output_xlsx)
    assert 'terms' in wb.sheetnames
    assert 'documents' in wb.sheetnames
    assert 'summary' in wb.sheetnames
```

---

## 7. Requirements.txt Atualizado

```text
scikit-learn>=1.0
wordcloud>=1.9
numpy>=1.21
pytest>=7.0
pandas>=1.5
openpyxl>=3.0
```

---

## 8. Considerações de Performance

| Cenário | Recomendação |
|---------|--------------|
| Corpus < 10K docs, < 5K terms | DataFrame dense (sem problema) |
| Corpus > 10K docs | Manter TF-IDF sparse, exportar parcialmente |
| Excel com > 100K linhas | Warning + sugerir CSV |
| Memória insuficiente | Exportar em chunks (batch) |

**Logging de advertência**:
```python
if len(df) > 100000:
    logging.warning("DataFrame muito grande para Excel. Considere usar CSV.")
```

---

## 9. Possíveis Extensões Futuras

1. **Export JSON**: para integração com web apps
2. **Plot direto**: gerar gráficos (barplot top terms) via matplotlib
3. **Export to SQL**: persistir em banco de dados
4. **Histórico**: manter log de todas as exportações em arquivo
5. **Filtros de exportação**: permitir filtrar por threshold de peso mínimo

---

## 10. Responsabilidades Futuras

- Manter compatibilidade com Python 3.8+
- Atualizar versionamento em `__init__.py`
- Documentar novos args no README.md
- Adicionar exemplos no diretório `examples/`