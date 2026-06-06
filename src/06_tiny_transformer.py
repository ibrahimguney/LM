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


def layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Her token vektörünü kendi içinde normalize eder.

    x boyutu:
        (seq_len, d_model)
    """
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + eps)


def attention_one_head(
    x: np.ndarray,
    d_head: int,
    rng: np.random.Generator
):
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
    rng: np.random.Generator
):
    seq_len, d_model = x.shape

    if d_model % num_heads != 0:
        raise ValueError("d_model, num_heads değerine tam bölünmelidir.")

    d_head = d_model // num_heads

    head_outputs = []
    attention_maps = []

    for _ in range(num_heads):
        head_output, weights = attention_one_head(
            x=x,
            d_head=d_head,
            rng=rng
        )
        head_outputs.append(head_output)
        attention_maps.append(weights)

    concatenated = np.concatenate(head_outputs, axis=-1)

    W_O = rng.normal(0, 0.1, size=(d_model, d_model))
    output = concatenated @ W_O

    return output, attention_maps


def feed_forward(
    x: np.ndarray,
    hidden_dim: int,
    rng: np.random.Generator
):
    """
    Transformer bloğundaki position-wise feed-forward network.

    Her token vektörüne aynı küçük sinir ağı uygulanır.
    """
    seq_len, d_model = x.shape

    W1 = rng.normal(0, 0.1, size=(d_model, hidden_dim))
    b1 = np.zeros(hidden_dim)

    W2 = rng.normal(0, 0.1, size=(hidden_dim, d_model))
    b2 = np.zeros(d_model)

    hidden = x @ W1 + b1

    # ReLU aktivasyon
    hidden = np.maximum(0, hidden)

    output = hidden @ W2 + b2

    return output


def transformer_block(
    x: np.ndarray,
    num_heads: int,
    ff_hidden_dim: int,
    seed: int = 123
):
    """
    Küçük Transformer bloğu:

    1. Multi-head attention
    2. Residual connection + LayerNorm
    3. Feed-forward network
    4. Residual connection + LayerNorm
    """
    rng = np.random.default_rng(seed)

    attention_output, attention_maps = multi_head_attention(
        x=x,
        num_heads=num_heads,
        rng=rng
    )

    # Add & Norm 1
    x_after_attention = layer_norm(x + attention_output)

    ff_output = feed_forward(
        x=x_after_attention,
        hidden_dim=ff_hidden_dim,
        rng=rng
    )

    # Add & Norm 2
    y = layer_norm(x_after_attention + ff_output)

    return y, attention_output, x_after_attention, ff_output, attention_maps


def print_shape(title: str, arr: np.ndarray):
    print(f"{title:35s}: {arr.shape}")


def print_vectors(title: str, tokens: list[str], matrix: np.ndarray):
    print(f"\n--- {title} ---")
    for token, vector in zip(tokens, matrix):
        print(f"{token:10s} -> {np.round(vector, 4)}")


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

    d_model = 8
    num_heads = 4
    ff_hidden_dim = 16

    embedding_table = create_embedding_table(
        vocab_size=len(vocab),
        embedding_dim=d_model
    )

    token_embeddings = embedding_table[token_ids]
    pos_vectors = positional_encoding(len(tokens), d_model)

    # Transformer bloğuna giren X
    x = token_embeddings + pos_vectors

    y, attention_output, x_after_attention, ff_output, attention_maps = transformer_block(
        x=x,
        num_heads=num_heads,
        ff_hidden_dim=ff_hidden_dim
    )

    print("\n--- Cümle ---")
    print(sentence)

    print("\n--- Tokenlar ---")
    print(tokens)

    print("\n--- Boyutlar ---")
    print_shape("Giriş X", x)
    print_shape("Attention çıktısı", attention_output)
    print_shape("Add & Norm 1 sonrası", x_after_attention)
    print_shape("Feed-forward çıktısı", ff_output)
    print_shape("Transformer bloğu final çıktısı", y)

    print_vectors("Giriş X = Embedding + Pozisyon", tokens, x)
    print_vectors("Attention Çıktısı", tokens, attention_output)
    print_vectors("Add & Norm 1 Sonrası", tokens, x_after_attention)
    print_vectors("Feed Forward Çıktısı", tokens, ff_output)
    print_vectors("Transformer Bloğu Final Çıktısı", tokens, y)

    print("\n--- Attention Head Özetleri ---")
    for i, weights in enumerate(attention_maps, start=1):
        print(f"Head {i} ağırlık matrisi boyutu: {weights.shape}")
        print(np.round(weights, 3))

    print("\n--- Yorum ---")
    print(
        "Bu dosya tek bir Transformer bloğunu göstermektedir. Gerçek LLM'lerde "
        "bu bloklardan onlarca veya yüzlerce katman üst üste bulunabilir."
    )
    print(
        "Buradaki ağırlıklar rastgele olduğu için model henüz öğrenmiş değildir. "
        "Bir sonraki aşamalarda çıktı katmanı, loss ve eğitim döngüsüne geçeceğiz."
    )


if __name__ == "__main__":
    main()
