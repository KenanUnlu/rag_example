# ☕ AeroBrew Pro X9 - RAG (Retrieval-Augmented Generation) Örnek Uygulaması

Bu proje, açık kaynak embedding modelleri ve OpenRouter LLM API'si kullanarak sıfırdan oluşturulmuş, pratik ve öğrenme amaçlı bir **RAG (Bilgi Getirmeyle Güçlendirilmiş Üretim)** uygulamasıdır.

---

## 🎯 Senaryo ve Problem Tanımı
* **Veri:** Hayali bir akıllı espresso makinesinin (`AeroBrew Pro X9`) resmi kullanım, teknik servis ve hata kodları kılavuzu (`data/aerobrew_manual.txt`).
* **Amaç:** Genel LLM'lerin asla bilemeyeceği cihaza özel hata kodlarını (`E-04`, `E-12`), parça numaralarını ve garanti koşullarını (örn. sirke kullanımının garantiyi bozması) yerel veritabanından getirerek doğru ve kanıtlı yanıtlar üretmek.

---

## 🛠️ Mimari & Kullanılan Teknolojiler

```
[data/aerobrew_manual.txt]
          │
          ▼  (Chunking: RecursiveCharacterTextSplitter)
[Metin Parçaları (Chunks)]
          │
          ▼  (Açık Kaynak Embedding: FastEmbed / BAAI BGE)
[Vektörler (Embeddings)]
          │
          ▼
    [ChromaDB] (Yerel Vektör Veritabanı - chroma_db/)
          │
          ├─────── Soru: "E-04 hatası aldım, ne yapmalıyım?"
          │
          ▼  (Kosinüs Benzerliği Araması - Retrieval)
[İlgili En Yakın 3 Parça]
          │
          ▼  (Prompt Şablonu: Soru + İlgili Parçalar)
    [OpenRouter LLM] (Gemini, Llama 3, DeepSeek vb.)
          │
          ▼
   [Nihai Cevap]
```

* **Orkestrasyon:** LangChain
* **Vektör Veritabanı:** ChromaDB (Yerel, ek sunucu gerektirmez)
* **Embedding (Açık Kaynak):** FastEmbed (`BAAI/bge-small-en-v1.5` - ONNX tabanlı, PyTorch gerektirmeyen hafif ve hızlı model)
* **LLM:** OpenRouter API (`google/gemini-2.0-flash-exp:free`, `meta-llama/llama-3.3-70b-instruct:free` vb.)

---

## 🚀 Hızlı Başlangıç

### 1. Bağımlılıkları Yükleyin
```bash
pip install -r requirements.txt
```

### 2. API Anahtarınızı Tanımlayın
`.env` dosyasını açıp [OpenRouter](https://openrouter.ai/keys) API anahtarınızı girin:
```env
OPENROUTER_API_KEY=sk-or-v1-xxxxxx
OPENROUTER_MODEL=google/gemini-2.0-flash-exp:free
```

### 3. Verileri Vektör Veritabanına Yükleyin (Ingestion)
```bash
python ingest.py
```
Bu adım kılavuzu okur, küçük parçalara böler, açık kaynak model ile vektörleştirir ve `chroma_db/` klasörüne kaydeder.

### 4. Soru Sorun

#### Seçenek A: Modern Web Arayüzü (Flask)
```bash
python app.py
```
Tarayıcınızda [http://127.0.0.1:5000](http://127.0.0.1:5000) adresine giderek şık web arayüzünden sorularınızı sorabilirsiniz.

#### Seçenek B: Konsol / Terminal
```bash
python query.py
```
Veya doğrudan tek bir soru sormak için:
```bash
python query.py "E-04 hatası aldım ne yapmam gerekiyor?"
```

---

## 🧪 Deneyebileceğiniz Örnek Sorular
1. *"E-12 hatası çıktı, demleme ünitesini nasıl temizlemeliyim?"*
2. *"Makineyi temizlemek için beyaz sirke kullanabilir miyim?"* (Garanti kuralını test eder)
3. *"Wi-Fi kurulumunda neden 5 GHz ağı göremiyorum?"*
4. *"Cihazın pompa basıncı ve su haznesi kapasitesi nedir?"*
