
## 📋 Plano Atualizado – Script de Nuvem de Palavras com TF‑IDF (com logging)

### 1. Objetivo
Criar um script Python que:
- Leia um arquivo `flow_baseline.txt` (uma linha por documento)
- Calcule a matriz TF‑IDF de todo o corpus
- Construa uma nuvem de palavras com base nos pesos TF‑IDF agregados
- Gere e salve a imagem resultante
- **Exiba logs claros e informativos em cada etapa** para monitoramento

### 2. Tecnologias adicionadas ao plano original
- `logging` (biblioteca padrão do Python) – para emissão de logs estruturados
- `argparse` – já previsto, agora com opção de controle do nível de log (ex.: `--verbose`)

### 3. Estrutura de diretórios (inalterada)
```
projeto-wordcloud-tfidf/
├── flow_baseline.txt
├── generate_wordcloud.py
├── tests/
│   ├── __init__.py
│   └── test_wordcloud.py
├── requirements.txt
└── README.md
```

### 4. Etapas do script principal (com pontos de log)

#### 4.1 Configuração do logging
- Configurar o logger no início do script (formato: timestamp, nível, mensagem).
- Por padrão, nível `INFO`. Se `--verbose`, muda para `DEBUG`.
- Exemplo de formato:
  ```
  2025-01-22 14:30:05 - INFO - Iniciando processamento...
  ```

#### 4.2 Leitura e pré‑processamento do corpus
- **Log**: `INFO` – "Lendo documentos do arquivo 'flow_baseline.txt'…"
- Após leitura: `INFO` – "Carregados 1.250 documentos válidos (linhas ignoradas: 3)"
- Se arquivo não encontrado: `ERROR` e encerramento.

#### 4.3 Cálculo do TF‑IDF
- **Log**: `INFO` – "Calculando TF‑IDF com max_features=500, stop_words='english'…"
- `DEBUG` – parâmetros completos do `TfidfVectorizer`.
- Após o fit: `INFO` – "Matriz TF‑IDF gerada: 1.250 documentos × 468 termos"
- Exibição das top 5 palavras com maior IDF (para depuração): `DEBUG`.

#### 4.4 Agregação dos pesos TF‑IDF
- **Log**: `INFO` – "Agregando pesos pelo método 'sum'…"
- `DEBUG` – "Exemplo: 'data' → peso=12.34, 'model' → peso=8.76, …"
- Se algum termo tiver peso zero (não esperado), emitir `WARNING`.

#### 4.5 Geração da nuvem
- **Log**: `INFO` – "Gerando nuvem de palavras com dimensões 800×400…"
- `DEBUG` – "Total de palavras com peso > 0: 468"
- Ao salvar: `INFO` – "Nuvem salva em 'wordcloud.png'"
- Se exceção: `ERROR` com traceback (se debug) e `CRITICAL` resumindo o erro.

#### 4.6 Finalização
- `INFO` – "Processamento concluído em 2.35 segundos."

### 5. Exemplo de esqueleto do script com logging (apenas os trechos novos)

```python
import logging
import time
import argparse
import sys

# ... (outras importações)

def setup_logging(verbose=False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def main():
    parser = argparse.ArgumentParser(...)
    parser.add_argument('--verbose', '-v', action='store_true', help='Logs detalhados (DEBUG)')
    # ... outros argumentos
    args = parser.parse_args()

    setup_logging(args.verbose)
    start_time = time.time()

    logging.info("Iniciando processamento...")
    docs = load_documents(args.input)  # dentro da função, loga contagem
    logging.info("Calculando TF-IDF...")
    vectorizer, tfidf = compute_tfidf(docs, ...)  # loga parâmetros e forma da matriz
    logging.info("Agregando pesos...")
    word_weights = get_global_weights(vectorizer, tfidf, ...)
    logging.info("Gerando nuvem de palavras...")
    wc = generate_wordcloud(word_weights, ...)
    elapsed = time.time() - start_time
    logging.info(f"Processamento concluído em {elapsed:.2f}s. Imagem: {args.output}")
```

### 6. Testes (ajustes para logs)
- Capturar saída do logger nos testes, por exemplo usando `caplog` do pytest:
  ```python
  def test_log_output(caplog):
      with caplog.at_level(logging.INFO):
          load_documents(sample_path)
      assert "Carregados 3 documentos" in caplog.text
  ```
- Testar também o comportamento com arquivo inexistente (deve logar erro e levantar exceção ou encerrar graciosamente).

### 7. README – adição sobre logs
- Explicar a opção `--verbose` para logs detalhados.
- Exemplo de saída esperada.

### 8. Observações finais
- O logging não impacta a performance para corpora grandes; usaremos `logging.debug` para informações que só aparecem com `--verbose`.
- Todos os logs são direcionados ao `stderr` (padrão), preservando a saída padrão para eventual redirecionamento.

---

Se precisar que eu monte o código completo já seguindo este plano, posso fazer isso em seguida. É só pedir!