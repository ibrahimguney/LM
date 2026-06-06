from pathlib import Path


def detect_task(prompt: str) -> str:
    """
    Kullanıcı promptundaki anahtar kelimelere bakarak görevi belirler.

    Bu gerçek bir LLM değildir.
    Ama instruction tuning mantığını sezgisel olarak göstermek için
    küçük bir kural tabanlı yönlendiricidir.
    """
    p = prompt.lower()

    if "özetle" in p or "özet" in p:
        return "summarize"

    if "madde" in p or "liste" in p:
        return "bullet_points"

    if "açıkla" in p or "nedir" in p or "anlat" in p:
        return "explain"

    if "soru" in p or "test" in p:
        return "quiz"

    return "general"


def summarize(text: str, max_words: int = 25) -> str:
    """
    Çok basit özetleme:
    İlk belirli sayıda kelimeyi alır.
    """
    words = text.split()

    if len(words) <= max_words:
        return text

    return " ".join(words[:max_words]) + "..."


def bullet_points(text: str) -> str:
    """
    Virgül veya nokta ayrımlarından basit madde listesi üretir.
    """
    normalized = text.replace(".", ",")
    parts = [part.strip() for part in normalized.split(",") if part.strip()]

    if not parts:
        return "- " + text

    return "\n".join(f"- {part}" for part in parts)


def explain(topic: str) -> str:
    """
    Bazı LLM kavramları için mini açıklama döndürür.
    """
    topic_lower = topic.lower()

    explanations = {
        "tokenization": (
            "Tokenization, metni modelin işleyebileceği küçük parçalara ayırma işlemidir. "
            "Bu parçalar kelime, ek, harf grubu veya noktalama işareti olabilir."
        ),
        "embedding": (
            "Embedding, tokenların sayısal vektörlerle temsil edilmesidir. "
            "Bu vektörler eğitim sürecinde anlam ilişkilerini taşımayı öğrenir."
        ),
        "attention": (
            "Attention, modelin bir tokenı işlerken cümledeki diğer tokenlara "
            "ne kadar dikkat edeceğini hesaplayan mekanizmadır."
        ),
        "transformer": (
            "Transformer, attention, feed-forward ağ, residual bağlantı ve normalization "
            "bileşenlerinden oluşan modern dil modeli mimarisidir."
        ),
        "rag": (
            "RAG, Retrieval-Augmented Generation anlamına gelir. Model, cevabı üretmeden önce "
            "dış belgelerden ilgili parçaları getirir ve cevabı bu bağlama dayandırır."
        ),
    }

    for key, value in explanations.items():
        if key in topic_lower:
            return value

    return (
        "Bu konu büyük dil modelleri bağlamında ele alınabilir. "
        "Daha iyi cevap için kavramı tokenization, embedding, attention, transformer veya RAG gibi belirtiniz."
    )


def make_quiz(topic: str) -> str:
    """
    Basit test sorusu üretir.
    """
    return f"""Konu: {topic}

1. Büyük dil modellerinde tokenization ne işe yarar?
A) Modeli hızlandırmak için interneti kapatır
B) Metni küçük parçalara ayırır
C) Sadece görselleri işler
D) Veritabanı oluşturur

Doğru cevap: B
"""


def instruction_response(prompt: str, content: str = "") -> str:
    """
    Prompta göre uygun mini görev fonksiyonunu çalıştırır.
    """
    task = detect_task(prompt)

    if task == "summarize":
        return summarize(content or prompt)

    if task == "bullet_points":
        return bullet_points(content or prompt)

    if task == "explain":
        return explain(prompt)

    if task == "quiz":
        return make_quiz(prompt)

    return (
        "Genel cevap: Bu mini sistem prompttaki görevi tanımaya çalışır. "
        "Örneğin 'özetle', 'madde madde yaz', 'attention nedir?' veya 'test sorusu hazırla' yazabilirsiniz."
    )


def build_prompt(system_message: str, user_message: str, context: str = "") -> str:
    """
    LLM'lerde sık kullanılan prompt şablonunu gösterir.
    """
    return f"""SİSTEM:
{system_message}

BAĞLAM:
{context}

KULLANICI:
{user_message}

ASİSTAN:
"""


def main():
    system_message = (
        "Sen büyük dil modellerini sade ve öğretici biçimde anlatan bir eğitim asistanısın."
    )

    context = (
        "LLM mimarisinde tokenization, embedding, positional encoding, attention, "
        "multi-head attention, transformer bloğu, softmax ve eğitim döngüsü bulunur."
    )

    examples = [
        {
            "user": "Bu metni özetle.",
            "content": context,
        },
        {
            "user": "Konuları madde madde yaz.",
            "content": "Tokenization, Embedding, Positional Encoding, Attention, Transformer, Softmax",
        },
        {
            "user": "Attention nedir?",
            "content": "",
        },
        {
            "user": "RAG konusundan bir test sorusu hazırla.",
            "content": "",
        },
    ]

    print("\n--- Prompt Şablonu Örneği ---")
    print(build_prompt(system_message, examples[0]["user"], context))

    print("\n--- Mini Instruction Sistemi ---")

    for i, ex in enumerate(examples, start=1):
        user_message = ex["user"]
        content = ex["content"]

        response = instruction_response(
            prompt=user_message,
            content=content
        )

        print(f"\n### Örnek {i}")
        print("Kullanıcı:", user_message)
        print("Algılanan görev:", detect_task(user_message))
        print("Cevap:")
        print(response)

    print("\n--- Yorum ---")
    print(
        "Bu dosya gerçek LLM değildir. Ancak instruction tuning mantığını öğretir: "
        "model, kullanıcının 'özetle', 'açıkla', 'madde madde yaz', 'test hazırla' gibi "
        "talimatlarını ayırt edip uygun cevap biçimini üretmelidir."
    )

    print(
        "\nGerçek instruction-tuned modeller bu davranışı kurallarla değil, çok sayıda "
        "talimat-cevap örneği üzerinde eğitilerek öğrenir."
    )


if __name__ == "__main__":
    main()
