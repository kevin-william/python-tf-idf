# Python TF-IDF Word Cloud

Gera nuvens de palavras a partir de pesos **TF-IDF** (Term Frequency — Inverse Document Frequency) calculados sobre um corpus de documentos textuais.

O **TF-IDF** é uma métrica estatística que avalia a relevância de uma palavra em um documento dentro de um conjunto de documentos (corpus). Palavras muito frequentes em todos os documentos (como "o", "de", "que") recebem peso baixo, enquanto palavras distintivas de um documento específico recebem peso alto — ideal para destacar os termos mais significativos em uma nuvem de palavras.

## Pipeline de execução

```
[Arquivo de entrada] → [Leitura do corpus] → [Vetorização TF-IDF] → [Agregação de pesos] → [WordCloud] → [Imagem PNG]
                          │                      │                      │
                          └──────────────────────┴──────────────────────┘
                                              │
                                        [Log duplo]
                                     terminal + arquivo
```

1. **Leitura** — cada linha do arquivo de entrada é tratada como um documento independente.
2. **Vetorização TF-IDF** — o `TfidfVectorizer` do scikit-learn extrai os termos mais relevantes.
3. **Agregação** — os pesos TF-IDF de todos os documentos são combinados (`sum` ou `mean`).
4. **WordCloud** — a biblioteca `wordcloud` renderiza a imagem a partir do dicionário de pesos.
5. **Logs** — cada etapa é registrada simultaneamente no **terminal** e em **arquivo de texto**.

## Instalação

```bash
pip install -r requirements.txt
```

## Uso

### Execução básica

```bash
python generate_wordcloud.py --input flow_baseline.txt --output wordcloud.png
```

### Com stop words e agregação por média

```bash
python generate_wordcloud.py --input corpus.txt --stop-words english --method mean -o nuvem.png
```

### Com logs detalhados no terminal

```bash
python generate_wordcloud.py --verbose
```

### Logs em arquivo customizado

```bash
python generate_wordcloud.py --log-file execucao.log
```

Se `--log-file` não for informado, o log é salvo automaticamente em `<output>.log` (ex: `wordcloud.log`).

## Sistema de logging

O script grava logs simultaneamente em dois destinos:

| Destino | Nível padrão | Com `--verbose` |
|---------|-------------|-----------------|
| **Terminal** (stderr) | `INFO` | `DEBUG` |
| **Arquivo** (.log) | `DEBUG` (sempre) | `DEBUG` (sempre) |

O arquivo de log contém **todas** as mensagens (nível DEBUG completo) independentemente da flag `--verbose`, garantindo rastreabilidade total da execução.

### Exemplo de saída no terminal

```
2026-05-17 14:30:01 - INFO - ============================================================
2026-05-17 14:30:01 - INFO - NOVA EXECUCAO — WordCloud com TF-IDF
2026-05-17 14:30:01 - INFO - ============================================================
2026-05-17 14:30:01 - INFO - Python    : 3.12.4
2026-05-17 14:30:01 - INFO - Plataforma: Windows — DESKTOP-ABC123
2026-05-17 14:30:01 - INFO - Timestamp : 2026-05-17 14:30:01
2026-05-17 14:30:01 - INFO - Diretorio : C:\workspace\python\python-tf-idf
2026-05-17 14:30:01 - INFO - ------------------------------------------------------------
2026-05-17 14:30:01 - INFO - Parametros da execucao:
2026-05-17 14:30:01 - INFO -   --input        : C:\...\flow_baseline.txt
2026-05-17 14:30:01 - INFO -   --output       : C:\...\wordcloud.png
2026-05-17 14:30:01 - INFO -   --log-file     : C:\...\wordcloud.log
2026-05-17 14:30:01 - INFO -   --max-features : 500
2026-05-17 14:30:01 - INFO -   --stop-words   : nenhuma
2026-05-17 14:30:01 - INFO -   --method       : sum
2026-05-17 14:30:01 - INFO -   --width        : 800
2026-05-17 14:30:01 - INFO -   --height       : 400
2026-05-17 14:30:01 - INFO -   --verbose      : False
2026-05-17 14:30:01 - INFO - ------------------------------------------------------------
2026-05-17 14:30:01 - INFO - Lendo documentos do arquivo 'flow_baseline.txt'...
2026-05-17 14:30:01 - INFO - Carregados 1250 documentos validos (linhas ignoradas: 3)
2026-05-17 14:30:01 - INFO - Calculando TF-IDF com max_features=500, stop_words=None...
2026-05-17 14:30:02 - INFO - Matriz TF-IDF gerada: 1250 documentos x 468 termos
2026-05-17 14:30:02 - INFO - Agregando pesos pelo metodo 'sum'...
2026-05-17 14:30:02 - INFO - Gerando nuvem de palavras com dimensoes 800x400...
2026-05-17 14:30:02 - INFO - Nuvem salva em 'wordcloud.png'
2026-05-17 14:30:02 - INFO - ------------------------------------------------------------
2026-05-17 14:30:02 - INFO - Processamento concluido em 1.23s. Imagem: wordcloud.png
2026-05-17 14:30:02 - INFO - Log gravado em: wordcloud.log
2026-05-17 14:30:02 - INFO - ============================================================
```

## Opções da CLI

| Opção | Padrão | Descrição |
|-------|--------|------------|
| `--input`, `-i` | `flow_baseline.txt` | Arquivo de entrada (um documento por linha) |
| `--output`, `-o` | `wordcloud.png` | Caminho da imagem de saída |
| `--max-features`, `-n` | `500` | Número máximo de termos do vetor TF-IDF |
| `--stop-words` | `None` | Stop words (ex: `english`) |
| `--method` | `sum` | Agregação: `sum` (soma) ou `mean` (média) |
| `--width` | `800` | Largura da imagem em pixels |
| `--height` | `400` | Altura da imagem em pixels |
| `--log-file` | `<output>.log` | Caminho do arquivo de log |
| `--verbose`, `-v` | `False` | Ativa logs DEBUG no terminal |

## Estrutura do projeto

```
python-tf-idf/
├── flow_baseline.txt         # Corpus de entrada (um documento por linha)
├── generate_wordcloud.py     # Script principal
├── requirements.txt          # Dependências
├── README.md                 # Esta documentação
├── plan.md                   # Plano de desenvolvimento
├── wordcloud.png             # Exemplo de saída gerada
└── tests/
    ├── __init__.py
    └── test_wordcloud.py     # Testes unitários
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
| pytest | >= 7.0 | Framework de testes |
