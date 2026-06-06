import re
from pathlib import Path

import numpy as np


def simple_tokenize(text: str) -> list[str]:
    """
    Metni küçük harfe çevirir ve tokenlara ayırır.
    """
    text = text.lower()
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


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


def decode_id(token_id: int, vocab: dict[str, int]) -> str:
    """
    Token ID değerini tekrar tokena dönüştürür.
    """
    id_to_token = {idx: token for token, idx in vocab.items()}
    return id_to_token.get(token_id, "<UNK>")


def make_training_pairs(token_ids: list[int]) -> list[tuple[int, int]]:
    """
    Basit bigram eğitimi için çiftler üretir.

    Örnek:
        [bugün, hava, çok, güzel]

    Eğitim çiftleri:
        bugün -> hava
        hava -> çok
        çok -> güzel

    Bu tam Transformer eğitimi değildir.
    Ama LLM eğitimindeki "sonraki token tahmini" fikrini en sade haliyle gösterir.
    """
    pairs = []

    for current_id, next_id in zip(token_ids[:-1], token_ids[1:]):
        pairs.append((current_id, next_id))

    return pairs


def softmax(logits: np.ndarray) -> np.ndarray:
    """
    Tek vektör için softmax.
    """
    shifted = logits - np.max(logits)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values)


def cross_entropy_loss(probabilities: np.ndarray, target_id: int) -> float:
    """
    Doğru token olasılığına göre cross-entropy loss.
    """
    eps = 1e-12
    return -float(np.log(probabilities[target_id] + eps))


class BigramLanguageModel:
    """
    En sade dil modeli:

    Girdi:
        mevcut token ID

    Çıktı:
        bir sonraki token için vocabulary olasılıkları

    Parametre:
        W matrisi

    W[current_token_id] satırı, sonraki tokenlar için logit değerlerini üretir.
    """

    def __init__(self, vocab_size: int, seed: int = 42):
        rng = np.random.default_rng(seed)

        # W boyutu: vocab_size x vocab_size
        # Her satır: mevcut token
        # Her sütun: sonraki token adayı
        self.W = rng.normal(0.0, 0.01, size=(vocab_size, vocab_size))

    def forward(self, current_id: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Mevcut token için logit ve olasılık üretir.
        """
        logits = self.W[current_id]
        probabilities = softmax(logits)
        return logits, probabilities

    def train_step(
        self,
        current_id: int,
        target_id: int,
        learning_rate: float
    ) -> float:
        """
        Tek örnek için eğitim adımı.

        Cross-entropy + softmax türevi:
            gradient = probabilities - one_hot(target)

        Sadece current_id satırı güncellenir.
        """
        logits, probabilities = self.forward(current_id)
        loss = cross_entropy_loss(probabilities, target_id)

        gradient = probabilities.copy()
        gradient[target_id] -= 1.0

        # Gradient descent:
        # W_new = W_old - learning_rate * gradient
        self.W[current_id] -= learning_rate * gradient

        return loss

    def predict_next(self, current_id: int) -> tuple[int, np.ndarray]:
        """
        En yüksek olasılıklı sonraki tokenı seçer.
        """
        _, probabilities = self.forward(current_id)
        predicted_id = int(np.argmax(probabilities))
        return predicted_id, probabilities


def train_model(
    model: BigramLanguageModel,
    pairs: list[tuple[int, int]],
    epochs: int,
    learning_rate: float
) -> list[float]:
    """
    Modeli eğitim çiftleri üzerinde eğitir.
    """
    losses = []

    for epoch in range(1, epochs + 1):
        total_loss = 0.0

        for current_id, target_id in pairs:
            loss = model.train_step(
                current_id=current_id,
                target_id=target_id,
                learning_rate=learning_rate
            )
            total_loss += loss

        avg_loss = total_loss / len(pairs)
        losses.append(avg_loss)

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d} | Ortalama loss: {avg_loss:.4f}")

    return losses


def show_predictions(
    model: BigramLanguageModel,
    vocab: dict[str, int],
    test_tokens: list[str]
):
    """
    Bazı tokenlardan sonra modelin ne tahmin ettiğini gösterir.
    """
    print("\n--- Tahmin Örnekleri ---")

    for token in test_tokens:
        token_id = vocab.get(token, vocab["<UNK>"])
        predicted_id, probabilities = model.predict_next(token_id)
        predicted_token = decode_id(predicted_id, vocab)

        print(f"{token:15s} -> {predicted_token:15s} | olasılık={probabilities[predicted_id]:.4f}")


def show_top_k(
    model: BigramLanguageModel,
    vocab: dict[str, int],
    token: str,
    k: int = 5
):
    """
    Bir token sonrası en olası k tokenı gösterir.
    """
    token_id = vocab.get(token, vocab["<UNK>"])
    _, probabilities = model.forward(token_id)

    id_to_token = {idx: tok for tok, idx in vocab.items()}
    top_ids = np.argsort(probabilities)[::-1][:k]

    print(f"\n--- '{token}' Tokenından Sonra En Olası {k} Token ---")
    for rank, token_id in enumerate(top_ids, start=1):
        print(
            f"{rank}. {id_to_token[int(token_id)]:15s} "
            f"olasılık={probabilities[int(token_id)]:.4f}"
        )


def main():
    corpus_path = Path("data/mini_corpus.txt")

    if not corpus_path.exists():
        raise FileNotFoundError(
            "data/mini_corpus.txt bulunamadı. Komutu proje ana klasöründen çalıştırın."
        )

    text = corpus_path.read_text(encoding="utf-8")
    tokens = simple_tokenize(text)
    vocab = build_vocab(tokens)
    token_ids = encode(tokens, vocab)

    pairs = make_training_pairs(token_ids)

    print("\n--- Veri Özeti ---")
    print(f"Toplam token sayısı       : {len(tokens)}")
    print(f"Vocabulary boyutu         : {len(vocab)}")
    print(f"Eğitim çifti sayısı       : {len(pairs)}")

    print("\n--- İlk 10 Eğitim Çifti ---")
    for current_id, target_id in pairs[:10]:
        print(
            f"{decode_id(current_id, vocab):15s} -> "
            f"{decode_id(target_id, vocab):15s}"
        )

    model = BigramLanguageModel(vocab_size=len(vocab))

    print("\n--- Eğitim Öncesi Tahminler ---")
    show_predictions(
        model=model,
        vocab=vocab,
        test_tokens=["bugün", "hava", "ali", "kitabı", "çok"]
    )

    print("\n--- Eğitim Başlıyor ---")
    losses = train_model(
        model=model,
        pairs=pairs,
        epochs=120,
        learning_rate=0.2
    )

    print("\n--- Eğitim Sonrası Tahminler ---")
    show_predictions(
        model=model,
        vocab=vocab,
        test_tokens=["bugün", "hava", "ali", "kitabı", "çok"]
    )

    show_top_k(model, vocab, token="bugün", k=5)
    show_top_k(model, vocab, token="hava", k=5)
    show_top_k(model, vocab, token="ali", k=5)

    print("\n--- Loss Değişimi ---")
    print(f"İlk loss : {losses[0]:.4f}")
    print(f"Son loss : {losses[-1]:.4f}")

    print("\n--- Yorum ---")
    print(
        "Bu dosyada tam Transformer eğitimi yapmadık. Bunun yerine en basit "
        "sonraki-token modeli olan bigram modelini eğittik. Ama eğitim mantığı "
        "LLM ile aynıdır: tahmin yap, gerçek tokenla karşılaştır, cross-entropy "
        "loss hesapla, gradient descent ile ağırlıkları güncelle."
    )

    print(
        "\nBir sonraki adımda bu eğitim mantığını PyTorch ile daha gerçekçi bir "
        "mini sinir ağına taşıyabiliriz."
    )


if __name__ == "__main__":
    main()
