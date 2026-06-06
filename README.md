# Büyük Dil Modellerini Python ile Öğrenme Projesi

Bu proje, büyük dil modellerinin temel yapı taşlarını adım adım Python ile öğrenmek için hazırlanmıştır.

## Çalıştırma Komutları

```bash
python src/01_tokenizer.py
python src/02_embedding.py
python src/03_positional_encoding.py
python src/04_attention_numpy.py
python src/05_multi_head_demo.py
python src/06_tiny_transformer.py
python src/07_next_token.py
python src/08_training_loop.py
python src/09_prompt_and_instruction.py
python src/10_simple_rag.py
```

## 10. Ders: Basit RAG Uygulaması

`10_simple_rag.py` dosyası şunları gösterir:

1. Belge okuma
2. Chunking
3. Basit bag-of-words vektörleştirme
4. Kosinüs benzerliği
5. Retriever
6. Kaynaklı mini cevap üretimi

## Klasör Yapısı

```text
llm_ogrenme_projesi/
  data/
    mini_corpus.txt
    ders_notu_ornek.txt
    instruction_examples.txt
    10_simple_rag_output.txt
  src/
    01_tokenizer.py
    02_embedding.py
    03_positional_encoding.py
    04_attention_numpy.py
    05_multi_head_demo.py
    06_tiny_transformer.py
    07_next_token.py
    08_training_loop.py
    09_prompt_and_instruction.py
    10_simple_rag.py
  requirements.txt
  README.md
```
