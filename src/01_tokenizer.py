import re
from pathlib import Path


def simple_tokenize(text: str) -> list[str]:
    """
    Basit tokenizer:
    - Metni küçük harfe çevirir.
    - Kelimeleri, sayıları ve noktalama işaretlerini ayrı token yapar.
    """
    text = text.lower()
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    return tokens


def build_vocab(tokens: list[str]) -> dict[str, int]:
    """
    Token listesinden sözlük oluşturur.
    Özel tokenlar:
    <PAD>: boşluk/doldurma
    <UNK>: bilinmeyen token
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
    Tokenları sayı kimliklerine dönüştürür.
    Sözlükte olmayan tokenlar <UNK> olarak kodlanır.
    """
    return [vocab.get(token, vocab["<UNK>"]) for token in tokens]


def decode(ids: list[int], vocab: dict[str, int]) -> list[str]:
    """
    Sayı kimliklerini tekrar tokenlara dönüştürür.
    """
    id_to_token = {idx: token for token, idx in vocab.items()}
    return [id_to_token.get(i, "<UNK>") for i in ids]


def main():
    corpus_path = Path("data/mini_corpus.txt")

    if not corpus_path.exists():
        raise FileNotFoundError(
            "data/mini_corpus.txt bulunamadı. Komutu proje ana klasöründen çalıştırın."
        )

    text = corpus_path.read_text(encoding="utf-8")

    print("\n--- Ham Metin ---")
    print(text)

    tokens = simple_tokenize(text)

    print("\n--- Tokenlar ---")
    print(tokens)

    vocab = build_vocab(tokens)

    print("\n--- Sözlük / Vocabulary ---")
    for token, idx in vocab.items():
        print(f"{token:15s} -> {idx}")

    ids = encode(tokens, vocab)

    print("\n--- Token ID Dizisi ---")
    print(ids)

    recovered_tokens = decode(ids, vocab)

    print("\n--- ID'den Tekrar Tokenlara Dönüş ---")
    print(recovered_tokens)

    example = "Bugün hava çok sıcak."
    example_tokens = simple_tokenize(example)
    example_ids = encode(example_tokens, vocab)

    print("\n--- Yeni Örnek Cümle ---")
    print(example)
    print("Tokenlar:", example_tokens)
    print("ID'ler:", example_ids)
    print(
        "\nNot: 'sıcak' kelimesi eğitim metninde yoksa <UNK> yani bilinmeyen token olarak kodlanır."
    )


if __name__ == "__main__":
    main()
