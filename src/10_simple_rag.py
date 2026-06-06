import re
from pathlib import Path
from collections import Counter

import numpy as np


def simple_tokenize(text: str) -> list[str]:
    """
    Türkçe karakterleri de destekleyen basit tokenizer.
    """
    text = text.lower()
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def clean_tokens(tokens: list[str]) -> list[str]:
    """
    Noktalama ve çok kısa parçaları çıkarır.
    """
    cleaned = []

    for token in tokens:
        if re.fullmatch(r"\w+", token, flags=re.UNICODE):
            cleaned.append(token)

    return cleaned


def split_into_chunks(text: str, max_words: int = 45) -> list[str]:
    """
    Metni yaklaşık max_words kelimelik parçalara ayırır.
    Önce paragraflara bakar, sonra gerekirse daha küçük parçalara böler.
    """
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []

    for paragraph in paragraphs:
        words = paragraph.split()

        if len(words) <= max_words:
            chunks.append(paragraph)
        else:
            for i in range(0, len(words), max_words):
                chunk = " ".join(words[i:i + max_words])
                chunks.append(chunk)

    return chunks


def build_vocabulary(texts: list[str]) -> dict[str, int]:
    """
    Tüm chunklar ve sorudan vocabulary oluşturur.
    """
    vocab = {}

    for text in texts:
        tokens = clean_tokens(simple_tokenize(text))

        for token in tokens:
            if token not in vocab:
                vocab[token] = len(vocab)

    return vocab


def text_to_bow_vector(text: str, vocab: dict[str, int]) -> np.ndarray:
    """
    Metni basit bag-of-words vektörüne dönüştürür.
    """
    vector = np.zeros(len(vocab))
    tokens = clean_tokens(simple_tokenize(text))
    counts = Counter(tokens)

    for token, count in counts.items():
        if token in vocab:
            vector[vocab[token]] = count

    return vector


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    İki vektör arasında kosinüs benzerliği.
    """
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def retrieve(question: str, chunks: list[str], top_k: int = 3):
    """
    Soruya en yakın chunkları getirir.

    Bu örnekte gerçek embedding modeli yerine basit bag-of-words vektörü kullanıyoruz.
    Mantık aynıdır:
        soru -> vektör
        belge parçası -> vektör
        benzerlik hesapla
        en yakın parçaları getir
    """
    all_texts = chunks + [question]
    vocab = build_vocabulary(all_texts)

    question_vector = text_to_bow_vector(question, vocab)

    scored_chunks = []

    for i, chunk in enumerate(chunks):
        chunk_vector = text_to_bow_vector(chunk, vocab)
        score = cosine_similarity(question_vector, chunk_vector)

        scored_chunks.append(
            {
                "chunk_id": i + 1,
                "score": score,
                "text": chunk,
            }
        )

    scored_chunks.sort(key=lambda item: item["score"], reverse=True)

    return scored_chunks[:top_k]


def generate_answer(question: str, retrieved_chunks: list[dict]) -> str:
    """
    Mini cevap üretici.

    Gerçek RAG sisteminde burada LLM kullanılır.
    Biz eğitim amacıyla bulunan chunkları kaynaklı özet halinde döndürüyoruz.
    """
    if not retrieved_chunks or retrieved_chunks[0]["score"] == 0:
        return (
            "Belge içinde soruyla doğrudan ilişkili bir parça bulunamadı. "
            "Daha açık bir soru sormayı veya belge havuzunu genişletmeyi deneyiniz."
        )

    answer_lines = [
        "Soruya en yakın belge parçalarına göre cevap:",
        "",
    ]

    for item in retrieved_chunks:
        if item["score"] > 0:
            answer_lines.append(
                f"[Kaynak: Chunk {item['chunk_id']} | Benzerlik: {item['score']:.3f}]"
            )
            answer_lines.append(item["text"])
            answer_lines.append("")

    answer_lines.append(
        "Not: Bu mini örnek gerçek LLM kullanmaz. Gerçek RAG sisteminde bu kaynak parçaları "
        "bir LLM'e bağlam olarak verilir ve model bu parçalara dayanarak doğal dilde cevap üretir."
    )

    return "\n".join(answer_lines)


def main():
    doc_path = Path("data/ders_notu_ornek.txt")

    if not doc_path.exists():
        raise FileNotFoundError(
            "data/ders_notu_ornek.txt bulunamadı. Komutu proje ana klasöründen çalıştırın."
        )

    document_text = doc_path.read_text(encoding="utf-8")
    chunks = split_into_chunks(document_text, max_words=45)

    print("\n--- Belge Parçaları / Chunks ---")
    for i, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {i}:")
        print(chunk)

    questions = [
        "RAG nedir ve ne işe yarar?",
        "Attention mekanizması ne yapar?",
        "Cross-entropy loss ne demektir?",
        "KİDR belgeleri için hangi yöntem faydalıdır?",
    ]

    for question in questions:
        print("\n" + "=" * 70)
        print("SORU:", question)

        retrieved_chunks = retrieve(
            question=question,
            chunks=chunks,
            top_k=3
        )

        print("\n--- Retriever Sonuçları ---")
        for item in retrieved_chunks:
            print(
                f"Chunk {item['chunk_id']:2d} | Benzerlik={item['score']:.3f} | "
                f"{item['text'][:80]}..."
            )

        print("\n--- Mini RAG Cevabı ---")
        print(generate_answer(question, retrieved_chunks))

    print("\n" + "=" * 70)
    print("RAG Akışı Özeti:")
    print("1. Belge oku")
    print("2. Chunklara ayır")
    print("3. Soru ve chunkları vektöre dönüştür")
    print("4. Benzerlik hesapla")
    print("5. En yakın chunkları getir")
    print("6. Kaynaklı cevap üret")


if __name__ == "__main__":
    main()
