import re
from pathlib import Path

import numpy as np


def simple_tokenize(text: str) -> list[str]:
    """
    Basit tokenizer.
    """
    text = text.lower()
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    return tokens


def build_vocab(tokens: list[str]) -> dict[str, int]:
    """
    Tokenlardan vocabulary oluşturur.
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
    """
    rng = np.random.default_rng(seed)
    return rng.normal(
        loc=0.0,
        scale=0.1,
        size=(vocab_size, embedding_dim)
    )


def positional_encoding(seq_len: int, embedding_dim: int) -> np.ndarray:
    """
    Sinüs-kosinüs positional encoding üretir.

    seq_len:
        Cümledeki token sayısı.

    embedding_dim:
        Embedding vektörünün boyutu.

    Çıktı:
        (seq_len, embedding_dim) boyutunda pozisyon matrisi.
    """
    pe = np.zeros((seq_len, embedding_dim))

    for pos in range(seq_len):
        for i in range(0, embedding_dim, 2):
            denominator = np.power(10000, i / embedding_dim)

            pe[pos, i] = np.sin(pos / denominator)

            if i + 1 < embedding_dim:
                pe[pos, i + 1] = np.cos(pos / denominator)

    return pe


def main():
    corpus_path = Path("data/mini_corpus.txt")

    if not corpus_path.exists():
        raise FileNotFoundError(
            "data/mini_corpus.txt bulunamadı. Komutu proje ana klasöründen çalıştırın."
        )

    text = corpus_path.read_text(encoding="utf-8")
    all_tokens = simple_tokenize(text)
    vocab = build_vocab(all_tokens)

    example_sentence = "Ali kitabı okudu."
    tokens = simple_tokenize(example_sentence)
    token_ids = encode(tokens, vocab)

    embedding_dim = 6
    embedding_table = create_embedding_table(
        vocab_size=len(vocab),
        embedding_dim=embedding_dim
    )

    token_embeddings = embedding_table[token_ids]
    position_vectors = positional_encoding(
        seq_len=len(tokens),
        embedding_dim=embedding_dim
    )

    final_input = token_embeddings + position_vectors

    print("\n--- Örnek Cümle ---")
    print(example_sentence)

    print("\n--- Tokenlar ---")
    print(tokens)

    print("\n--- Token ID'leri ---")
    print(token_ids)

    print("\n--- Token Embedding Vektörleri ---")
    for token, vector in zip(tokens, token_embeddings):
        print(f"{token:10s} -> {np.round(vector, 4)}")

    print("\n--- Positional Encoding Vektörleri ---")
    for position, vector in enumerate(position_vectors):
        print(f"pozisyon {position:2d} -> {np.round(vector, 4)}")

    print("\n--- Modele Giren Son Vektörler: Embedding + Pozisyon ---")
    for token, vector in zip(tokens, final_input):
        print(f"{token:10s} -> {np.round(vector, 4)}")

    print("\n--- Yorum ---")
    print(
        "Aynı token farklı pozisyonda yer alırsa embedding vektörü aynı kalır; "
        "ancak eklenen pozisyon vektörü değişir. Böylece model sıra bilgisini alır."
    )

    print("\n--- Sıra Farkı Örneği ---")
    sentence_1 = "Ali Ayşe'yi sevdi."
    sentence_2 = "Ayşe Ali'yi sevdi."

    for sentence in [sentence_1, sentence_2]:
        tks = simple_tokenize(sentence)
        ids = encode(tks, vocab)
        emb = embedding_table[ids]
        pe = positional_encoding(len(tks), embedding_dim)
        x = emb + pe

        print(f"\nCümle: {sentence}")
        print("Tokenlar:", tks)
        print("ID'ler:", ids)
        print("İlk tokenın modele giren vektörü:", np.round(x[0], 4))
        print("İkinci tokenın modele giren vektörü:", np.round(x[1], 4))


if __name__ == "__main__":
    main()
