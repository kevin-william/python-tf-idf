"""
Exemplo de uso: receber DataFrame diretamente para gerar wordcloud.
"""

import pandas as pd
from corpus.loader import load_from_dataframe
from corpus.preprocessor import preprocess_corpus
from generate_wordcloud import compute_tfidf, get_global_weights, generate_wordcloud, save_wordcloud


def generate_wordcloud_from_dataframe(
    df: pd.DataFrame,
    text_column: str,
    output: str = "wordcloud.png",
    preprocess: bool = True,
    lowercase: bool = True,
    min_len: int = 3,
    **tfidf_kwargs
):
    """Gera wordcloud a partir de um DataFrame.

    Args:
        df: DataFrame do pandas.
        text_column: Nome da coluna com o texto.
        output: Caminho de saída da imagem.
        preprocess: Se True, aplica pré-processamento.
        lowercase: Converter para minúsculas.
        min_len: Tamanho mínimo de documento.
        **tfidf_kwargs: Argumentos para compute_tfidf.
    """
    # Carregar documentos
    print(f"Carregando documentos da coluna '{text_column}'...")
    docs = load_from_dataframe(df, text_column=text_column)
    print(f"  -> {len(docs)} documentos carregados")

    # Pré-processar
    if preprocess:
        print("Pré-processando...")
        docs = preprocess_corpus(docs, lowercase=lowercase, min_len=min_len)
        print(f"  -> {len(docs)} documentos após pré-processamento")

    # TF-IDF
    print("Calculando TF-IDF...")
    vectorizer, tfidf_matrix = compute_tfidf(docs, **tfidf_kwargs)
    print(f"  -> {tfidf_matrix.shape[0]} documentos x {tfidf_matrix.shape[1]} termos")

    # Agregar
    print("Agregando pesos...")
    weights = get_global_weights(vectorizer, tfidf_matrix, method='sum')

    # Gerar nuvem
    print(f"Gerando wordcloud: {output}")
    wc = generate_wordcloud(weights)
    save_wordcloud(wc, output)
    print(f"  -> Salvo em: {output}")


if __name__ == "__main__":
    # Criar DataFrame de exemplo
    data = {
        'text': [
            'Machine learning is a subset of artificial intelligence',
            'Deep learning uses neural networks with many layers',
            'Natural language processing deals with text data',
            'Computer vision enables machines to see images',
            'Reinforcement learning trains agents through rewards',
            'Data science combines statistics and programming',
            'Python is a popular language for data analysis',
            'TensorFlow and PyTorch are deep learning frameworks',
            'Transformers revolutionized natural language tasks',
            'GPT models generate human-like text'
        ],
        'category': ['AI', 'DL', 'NLP', 'CV', 'RL', 'DS', 'DL', 'DL', 'NLP', 'NLP']
    }

    df = pd.DataFrame(data)

    print("=" * 60)
    print("Exemplo: WordCloud a partir de DataFrame")
    print("=" * 60)

    generate_wordcloud_from_dataframe(
        df=df,
        text_column='text',
        output='wordcloud_from_df.png',
        max_features=50,
        stop_words='english'
    )

    print("\n" + "=" * 60)
    print("Concluído!")
    print("=" * 60)