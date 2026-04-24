import re
import numpy as np
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

nltk.download('stopwords', quiet=True)

def vectorizar_archivo(ruta_entrada, ruta_salida_tfidf, ruta_salida_count):
    # Leer archivo
    with open(ruta_entrada, 'r', encoding='utf-8') as f:
        texto = f.read()

    # Normalizar
    texto = re.sub(r'\s+', ' ', texto.lower()).strip()

    # Dividir en oraciones para vectorizar
    documentos = [sent.strip() for sent in texto.split('.') if sent.strip()]

    print(f"Total de documentos: {len(documentos)}")
    print(f"Caracteres totales: {len(texto)}\n")

    # Obtener stop words en español
    stop_words_espanol = stopwords.words('spanish')

    # TF-IDF Vectorizer
    tfidf = TfidfVectorizer(max_features=50, stop_words=stop_words_espanol)
    matriz_tfidf = tfidf.fit_transform(documentos)

    print(f"TF-IDF - Matriz shape: {matriz_tfidf.shape}")
    print(f"Palabras extraídas: {len(tfidf.get_feature_names_out())}")
    print(f"Primeras palabras: {', '.join(tfidf.get_feature_names_out()[:10])}\n")

    # Guardar matriz TF-IDF
    np.save(ruta_salida_tfidf, matriz_tfidf.toarray())

    # Count Vectorizer
    count = CountVectorizer(max_features=50, stop_words=stop_words_espanol)
    matriz_count = count.fit_transform(documentos)

    print(f"Count Vector - Matriz shape: {matriz_count.shape}")
    print(f"Total de tokens únicos: {len(count.get_feature_names_out())}\n")

    # Guardar matriz Count
    np.save(ruta_salida_count, matriz_count.toarray())

    print(f"Vectorizaciones guardadas:")
    print(f"  TF-IDF: {ruta_salida_tfidf}")
    print(f"  Count: {ruta_salida_count}")

    print(f"\nPrimeras 3 filas de TF-IDF (primeras 5 palabras):")
    print(matriz_tfidf[:3, :5].toarray())

if __name__ == "__main__":
    vectorizar_archivo(
        "jurassic_park_limpio.txt",
        "vectores_tfidf.npy",
        "vectores_count.npy"
    )