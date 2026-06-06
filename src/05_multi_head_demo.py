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
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def attention_one_head(
    x: np.ndarray,
    d_head: int,
    rng: np.random.Generator
):
    """
    Tek bir attention head'i hesaplar.

    x:
        (seq_len, d_model)

    d_head:
        Her head'in çalıştığı alt boyut.

    Çıktı:
        head_output: (seq_len, d_head)
        attention_weights: (seq_len, seq_len)
    """
    seq_len, d_model = x.shape

    W_Q = rng.normal(0, 0.1, size=(d_model, d_head))
    W_K = rng.normal(0, 0.1, size=(d_model, d_head))
    W_V = rng.normal(0, 0.1, size=(d_model, d_head))

    Q = x @ W_Q
    K = x @ W_K
    V = x @ W_V

    scores = (Q @ K.T) / np.sqrt(d_head)
    attention_weights = softmax(scores, axis=-1)
    head_output = attention_weights @ V

    return head_output, attention_weights


def multi_head_attention(
    x: np.ndarray,
    num_heads: int,
    seed: int = 123
):
    """
    Multi-head attention hesaplar.

    1. Her head için ayrı Q, K, V projeksiyonu yapılır.
    2. Her head kendi attention çıktısını üretir.
    3. Head çıktıları yan yana birleştirilir.
    4. Son bir W_O matrisi ile tekrar d_model boyutuna dönüştürülür.
    """
    seq_len, d_model = x.shape

    if d_model % num_heads != 0:
        raise ValueError("d_model, num_heads değerine tam bölünmelidir.")

    d_head = d_model // num_heads

    rng = np.random.default_rng(seed)

    head_outputs = []
    attention_maps = []

    for _ in range(num_heads):
        head_output, attention_weights = attention_one_head(
            x=x,
            d_head=d_head,
            rng=rng
        )
        head_outputs.append(head_output)
        attention_maps.append(attention_weights)

    concatenated = np.concatenate(head_outputs, axis=-1)

    W_O = rng.normal(0, 0.1, size=(d_model, d_model))
    output = concatenated @ W_O

    return output, concatenated, attention_maps


def print_attention_table(tokens: list[str], weights: np.ndarray, title: str):
    print(f"\n--- {title} ---")
    print("Satır: dikkati veren token | Sütun: dikkat edilen token")

    header = " " * 12 + "".join([f"{tok:>10s}" for tok in tokens])
    print(header)

    for token, row in zip(tokens, weights):
        values = "".join([f"{value:10.3f}" for value in row])
        print(f"{token:10s}  {values}")


def main():
    corpus_path = Path("data/mini_corpus.txt")

    if not corpus_path.exists():
        raise FileNotFoundError(
            "data/mini_corpus.txt bulunamadı. Komutu proje ana klasöründen çalıştırın."
        )

    corpus = corpus_path.read_text(encoding="utf-8")
    vocab = build_vocab(simple_tokenize(corpus))

    sentence = "Öğrenci sınavı geçti çünkü çok çalıştı."
    tokens = simple_tokenize(sentence)
    token_ids = encode(tokens, vocab)

    # d_model num_heads'a tam bölünmeli.
    d_model = 8
    num_heads = 4

    embedding_table = create_embedding_table(
        vocab_size=len(vocab),
        embedding_dim=d_model
    )

    token_embeddings = embedding_table[token_ids]
    pos_vectors = positional_encoding(len(tokens), d_model)
    x = token_embeddings + pos_vectors

    output, concatenated, attention_maps = multi_head_attention(
        x=x,
        num_heads=num_heads
    )

    print("\n--- Cümle ---")
    print(sentence)

    print("\n--- Tokenlar ---")
    print(tokens)

    print("\n--- Token ID'leri ---")
    print(token_ids)

    print("\n--- Boyut Bilgileri ---")
    print(f"X boyutu                 : {x.shape}")
    print(f"Head sayısı              : {num_heads}")
    print(f"Her head boyutu d_head   : {d_model // num_heads}")
    print(f"Birleştirilmiş çıktı     : {concatenated.shape}")
    print(f"Final multi-head çıktısı : {output.shape}")

    for i, weights in enumerate(attention_maps, start=1):
        print_attention_table(tokens, weights, title=f"Head {i} Attention Ağırlıkları")

    print("\n--- Multi-Head Çıktısı ---")
    for token, vector in zip(tokens, output):
        print(f"{token:10s} -> {np.round(vector, 4)}")

    print("\n--- Yorum ---")
    print(
        "Her head aynı cümleye farklı rastgele Q, K, V dönüşümleriyle bakar. "
        "Gerçek eğitimde bu head'ler farklı ilişki türlerini öğrenebilir: özne, nesne, "
        "neden-sonuç, zamir ilişkisi gibi."
    )


if __name__ == "__main__":
    main()
