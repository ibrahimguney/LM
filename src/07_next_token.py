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


def decode_id(token_id: int, vocab: dict[str, int]) -> str:
    id_to_token = {idx: token for token, idx in vocab.items()}
    return id_to_token.get(token_id, "<UNK>")


def create_embedding_table(
    vocab_size: int,
    embedding_dim: int,
    seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.1, size=(vocab_size, embedding_dim))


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
        head_output, weights = attention_one_head(x, d_head, rng)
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
    seq_len, d_model = x.shape

    W1 = rng.normal(0, 0.1, size=(d_model, hidden_dim))
    b1 = np.zeros(hidden_dim)

    W2 = rng.normal(0, 0.1, size=(hidden_dim, d_model))
    b2 = np.zeros(d_model)

    hidden = x @ W1 + b1
    hidden = np.maximum(0, hidden)  # ReLU

    output = hidden @ W2 + b2

    return output


def transformer_block(
    x: np.ndarray,
    num_heads: int,
    ff_hidden_dim: int,
    seed: int = 123
):
    rng = np.random.default_rng(seed)

    attention_output, attention_maps = multi_head_attention(
        x=x,
        num_heads=num_heads,
        rng=rng
    )

    x_after_attention = layer_norm(x + attention_output)

    ff_output = feed_forward(
        x=x_after_attention,
        hidden_dim=ff_hidden_dim,
        rng=rng
    )

    y = layer_norm(x_after_attention + ff_output)

    return y, attention_maps


def output_layer(
    last_hidden_state: np.ndarray,
    vocab_size: int,
    seed: int = 999
):
    """
    Transformer'ın son token çıktısını vocabulary boyutunda logitlere dönüştürür.

    last_hidden_state:
        Son tokenın d_model boyutlu vektörü.

    logits:
        Her vocabulary tokenı için ham skor.
    """
    rng = np.random.default_rng(seed)
    d_model = last_hidden_state.shape[0]

    W_out = rng.normal(0, 0.1, size=(d_model, vocab_size))
    b_out = np.zeros(vocab_size)

    logits = last_hidden_state @ W_out + b_out
    probabilities = softmax(logits)

    return logits, probabilities


def top_k_tokens(probabilities: np.ndarray, vocab: dict[str, int], k: int = 10):
    id_to_token = {idx: token for token, idx in vocab.items()}
    top_ids = np.argsort(probabilities)[::-1][:k]

    results = []
    for token_id in top_ids:
        results.append(
            (
                int(token_id),
                id_to_token.get(int(token_id), "<UNK>"),
                float(probabilities[token_id])
            )
        )

    return results


def greedy_generate_one_token(prompt: str, vocab: dict[str, int], d_model: int = 8):
    """
    Basit tek-token üretim örneği.

    Not:
    Buradaki model eğitilmediği için sonuçlar anlamlı olmak zorunda değildir.
    Ama LLM'in üretim boru hattını gösterir.
    """
    tokens = simple_tokenize(prompt)
    token_ids = encode(tokens, vocab)

    embedding_table = create_embedding_table(len(vocab), d_model)
    token_embeddings = embedding_table[token_ids]
    pos_vectors = positional_encoding(len(tokens), d_model)

    x = token_embeddings + pos_vectors

    y, attention_maps = transformer_block(
        x=x,
        num_heads=4,
        ff_hidden_dim=16
    )

    # Sonraki token tahmini için son tokenın çıktısını kullanıyoruz.
    last_hidden_state = y[-1]

    logits, probabilities = output_layer(
        last_hidden_state=last_hidden_state,
        vocab_size=len(vocab)
    )

    selected_id = int(np.argmax(probabilities))
    selected_token = decode_id(selected_id, vocab)

    return selected_id, selected_token, logits, probabilities


def main():
    corpus_path = Path("data/mini_corpus.txt")

    if not corpus_path.exists():
        raise FileNotFoundError(
            "data/mini_corpus.txt bulunamadı. Komutu proje ana klasöründen çalıştırın."
        )

    corpus = corpus_path.read_text(encoding="utf-8")
    all_tokens = simple_tokenize(corpus)
    vocab = build_vocab(all_tokens)

    prompt = "Bugün hava çok"

    selected_id, selected_token, logits, probabilities = greedy_generate_one_token(
        prompt=prompt,
        vocab=vocab
    )

    print("\n--- Prompt / Girdi ---")
    print(prompt)

    print("\n--- Vocabulary Boyutu ---")
    print(len(vocab))

    print("\n--- Linear Layer Çıktısı: Logits ---")
    print("Logits, her token için ham skordur. İlk 10 logit:")
    print(np.round(logits[:10], 4))

    print("\n--- Softmax Sonrası Olasılıklar ---")
    print("İlk 10 olasılık:")
    print(np.round(probabilities[:10], 4))
    print("Olasılıkların toplamı:", round(float(np.sum(probabilities)), 6))

    print("\n--- En Olası 10 Token ---")
    top_results = top_k_tokens(probabilities, vocab, k=10)

    for token_id, token, prob in top_results:
        print(f"ID={token_id:2d} | token={token:15s} | olasılık={prob:.4f}")

    print("\n--- Greedy Seçim ---")
    print(f"Seçilen token ID    : {selected_id}")
    print(f"Seçilen token       : {selected_token}")
    print(f"Tamamlanan ifade    : {prompt} {selected_token}")

    print("\n--- Önemli Not ---")
    print(
        "Bu model henüz eğitilmediği için seçtiği token dilsel olarak doğru olmayabilir. "
        "Bu dosyanın amacı, Transformer çıktısının linear layer ve softmax ile "
        "token olasılıklarına nasıl dönüştüğünü göstermektir."
    )

    print("\nGerçek LLM üretim akışı:")
    print("1. Prompt tokenlara ayrılır.")
    print("2. Embedding + positional encoding oluşturulur.")
    print("3. Transformer bloklarından geçirilir.")
    print("4. Son token çıktısı vocabulary skorlarına çevrilir.")
    print("5. Softmax ile olasılıklar hesaplanır.")
    print("6. Greedy, sampling, top-k veya top-p ile yeni token seçilir.")


if __name__ == "__main__":
    main()
