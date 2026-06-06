import re
from pathlib import Path

import numpy as np


def simple_tokenize(text: str) -> list[str]:
    """
    01_tokenizer.py dosyasındaki basit tokenizer ile aynı mantık.
    """
    text = text.lower()
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    return tokens


def build_vocab(tokens: list[str]) -> dict[str, int]:
    """
    Token listesinden vocabulary oluşturur.
    """
    vocab = {
        "<PAD>": 0,
        "<UNK>": 1,
    }

    for token in tokens:
        if token not in vocab:
            vocab[token] = len(vocab)

    return vocab


def encode(tokens: list[str], vocab: dict[str, int]) -> list[int]:
    """
    Tokenları ID değerlerine dönüştürür.
    """
    return [vocab.get(token, vocab["<UNK>"]) for token in tokens]


def create_embedding_table(
    vocab_size: int,
    embedding_dim: int,
    seed: int = 42
) -> np.ndarray:
    """
    Rastgele embedding tablosu oluşturur.

    Satır sayısı = vocab_size
    Sütun sayısı = embedding_dim

    Her token ID, bu tablodaki bir satıra karşılık gelir.
    """
    rng = np.random.default_rng(seed)
    embedding_table = rng.normal(
        loc=0.0,
        scale=0.1,
        size=(vocab_size, embedding_dim)
    )
    return embedding_table


def get_embeddings(token_ids: list[int], embedding_table: np.ndarray) -> np.ndarray:
    """
    Token ID listesini embedding vektörlerine dönüştürür.
    """
    return embedding_table[token_ids]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    İki vektör arasındaki kosinüs benzerliğini hesaplar.
    """
    numerator = np.dot(a, b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


def main():
    corpus_path = Path("data/mini_corpus.txt")

    if not corpus_path.exists():
        raise FileNotFoundError(
            "data/mini_corpus.txt bulunamadı. Komutu proje ana klasöründen çalıştırın."
        )

    text = corpus_path.read_text(encoding="utf-8")
    tokens = simple_tokenize(text)
    vocab = build_vocab(tokens)

    print("\n--- Vocabulary Boyutu ---")
    print(len(vocab))

    print("\n--- İlk 15 Token ve ID ---")
    for token, idx in list(vocab.items())[:15]:
        print(f"{token:15s} -> {idx}")

    embedding_dim = 5
    embedding_table = create_embedding_table(
        vocab_size=len(vocab),
        embedding_dim=embedding_dim
    )

    print("\n--- Embedding Tablosu Boyutu ---")
    print(embedding_table.shape)
    print("Yorum: satır sayısı vocabulary boyutu, sütun sayısı embedding boyutudur.")

    example_sentence = "Bugün hava çok güzel."
    example_tokens = simple_tokenize(example_sentence)
    example_ids = encode(example_tokens, vocab)
    example_embeddings = get_embeddings(example_ids, embedding_table)

    print("\n--- Örnek Cümle ---")
    print(example_sentence)

    print("\n--- Tokenlar ---")
    print(example_tokens)

    print("\n--- Token ID'leri ---")
    print(example_ids)

    print("\n--- Embedding Vektörleri ---")
    for token, token_id, vector in zip(example_tokens, example_ids, example_embeddings):
        print(f"{token:10s} | ID={token_id:2d} | vektör={np.round(vector, 4)}")

    print("\n--- İki Token Arasında Kosinüs Benzerliği ---")
    token_a = "bugün"
    token_b = "hava"

    if token_a in vocab and token_b in vocab:
        vec_a = embedding_table[vocab[token_a]]
        vec_b = embedding_table[vocab[token_b]]
        sim = cosine_similarity(vec_a, vec_b)

        print(f"{token_a!r} ve {token_b!r} benzerliği: {sim:.4f}")

    print(
        "\nÖnemli not: Bu embeddingler henüz eğitilmediği için rastgeledir. "
        "Gerçek LLM eğitiminde bu vektörler backpropagation ile anlamlı hale gelir."
    )


if __name__ == "__main__":
    main()
