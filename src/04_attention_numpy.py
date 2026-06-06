import re
from pathlib import Path

import numpy as np


def simple_tokenize(text: str) -> list[str]:
    text = text.lower()
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def build_vocab(tokens: list[str]) -> dict[str, int]:
    vocab = {
        "<PAD>": 0,
        "<UNK>": 1,
    }

    for token in tokens:
        if token not in vocab:
            vocab[token] = len(vocab)

    return vocab


def encode(tokens: list[str], vocab: dict[str, int]) -> list[int]:
    return [vocab.get(token, vocab["<UNK>"]) for token in tokens]


def create_embedding_table(
    vocab_size: int,
    embedding_dim: int,
    seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(
        loc=0.0,
        scale=0.1,
        size=(vocab_size, embedding_dim)
    )


def positional_encoding(seq_len: int, embedding_dim: int) -> np.ndarray:
    pe = np.zeros((seq_len, embedding_dim))

    for pos in range(seq_len):
        for i in range(0, embedding_dim, 2):
            denominator = np.power(10000, i / embedding_dim)
            pe[pos, i] = np.sin(pos / denominator)

            if i + 1 < embedding_dim:
                pe[pos, i + 1] = np.cos(pos / denominator)

    return pe


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Sayısal kararlılık için max çıkarılarak softmax hesaplanır.
    """
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def self_attention(x: np.ndarray, seed: int = 123):
    """
    Basit self-attention hesaplar.

    x:
        (seq_len, d_model) boyutunda giriş matrisi.

    Dönenler:
        output: attention sonucu
        attention_weights: her tokenın diğer tokenlara dikkat ağırlıkları
        Q, K, V: Query, Key, Value matrisleri
        scores: softmax öncesi ham skorlar
    """
    rng = np.random.default_rng(seed)

    seq_len, d_model = x.shape
    d_k = d_model

    W_Q = rng.normal(0, 0.1, size=(d_model, d_k))
    W_K = rng.normal(0, 0.1, size=(d_model, d_k))
    W_V = rng.normal(0, 0.1, size=(d_model, d_k))

    Q = x @ W_Q
    K = x @ W_K
    V = x @ W_V

    scores = (Q @ K.T) / np.sqrt(d_k)
    attention_weights = softmax(scores, axis=-1)
    output = attention_weights @ V

    return output, attention_weights, Q, K, V, scores


def print_matrix(title: str, matrix: np.ndarray, row_labels: list[str] | None = None):
    print(f"\n--- {title} ---")
    rounded = np.round(matrix, 4)

    if row_labels is None:
        print(rounded)
        return

    for label, row in zip(row_labels, rounded):
        print(f"{label:10s} -> {row}")


def main():
    corpus_path = Path("data/mini_corpus.txt")

    if not corpus_path.exists():
        raise FileNotFoundError(
            "data/mini_corpus.txt bulunamadı. Komutu proje ana klasöründen çalıştırın."
        )

    corpus = corpus_path.read_text(encoding="utf-8")
    vocab = build_vocab(simple_tokenize(corpus))

    sentence = "Ali kitabı okudu."
    tokens = simple_tokenize(sentence)
    token_ids = encode(tokens, vocab)

    embedding_dim = 6
    embedding_table = create_embedding_table(len(vocab), embedding_dim)

    token_embeddings = embedding_table[token_ids]
    pos_vectors = positional_encoding(len(tokens), embedding_dim)

    # Transformer'a girecek temsil:
    x = token_embeddings + pos_vectors

    output, attention_weights, Q, K, V, scores = self_attention(x)

    print("\n--- Cümle ---")
    print(sentence)

    print("\n--- Tokenlar ---")
    print(tokens)

    print("\n--- Token ID'leri ---")
    print(token_ids)

    print_matrix("Modele Giren X = Embedding + Pozisyon", x, tokens)

    print_matrix("Query Matrisi Q", Q, tokens)
    print_matrix("Key Matrisi K", K, tokens)
    print_matrix("Value Matrisi V", V, tokens)

    print_matrix("Ham Attention Skorları: QK^T / sqrt(d_k)", scores, tokens)

    print_matrix("Attention Ağırlıkları / Softmax Sonrası", attention_weights, tokens)

    print_matrix("Attention Çıktısı", output, tokens)

    print("\n--- Attention Ağırlıkları Tablo Yorumu ---")
    print("Satır: dikkati veren token")
    print("Sütun: dikkat edilen token")

    header = " " * 12 + "".join([f"{tok:>10s}" for tok in tokens])
    print(header)

    for token, row in zip(tokens, attention_weights):
        values = "".join([f"{value:10.3f}" for value in row])
        print(f"{token:10s}  {values}")

    print("\n--- Önemli Yorum ---")
    print(
        "Her satırın toplamı 1'dir. Örneğin 'okudu' satırı, 'okudu' tokenının "
        "Ali, kitabı, okudu ve nokta tokenlarına ne kadar dikkat ettiğini gösterir."
    )

    print(
        "\nBu örnekte ağırlıklar rastgele başlatılmış matrislerden geldiği için "
        "dilsel olarak mükemmel anlamlı değildir. Gerçek eğitimde W_Q, W_K ve W_V "
        "matrisleri loss azaltılarak öğrenilir."
    )


if __name__ == "__main__":
    main()
