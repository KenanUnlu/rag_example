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
          ▼  (Chunking: RecursiveCharacterTextSplitter + FastEmbed)
    [ChromaDB] (Yerel Vektör Veritabanı - chroma_db/)
          │
          ▼
   [mcp_server.py]  (Standart MCP Server - search_manual aracı)
          ▲
          │  (MCP stdio protokolü)
          ▼
[agent.py / app.py / query.py]  (MCP Client + Ajan Döngüsü)
          │
          ├──► Genel sohbet (ör. "Merhaba") ──► [OpenRouter LLM] ──► [Doğrudan Cevap]
          │
          └──► Teknik soru (ör. "E-04 hatası?")
                     │
                     ▼  (LLM tool_call: search_manual)
               [MCP üzerinden DB araması] ──► [OpenRouter LLM] ──► [Nihai Cevap]
```

* **Web / API Katmanı:** FastAPI, Uvicorn, Jinja2
* **MCP Katmanı:** Resmi Python `mcp` SDK (`mcp_server.py` + `agent.py` MCP Client)
* **Orkestrasyon:** LangChain (`ChatOpenAI` tool-calling döngüsü)
* **Prompt Versiyonlama:** YAML tabanlı şablonlar (`prompts/qa_v1.yaml`, `prompts/qa_v2.yaml`, `prompts/qa_v3.yaml` ve `prompt_loader.py`)
* **Vektör Veritabanı:** ChromaDB (Yerel, ek sunucu gerektirmez)
* **Embedding (Açık Kaynak):** FastEmbed (`BAAI/bge-small-en-v1.5` - ONNX tabanlı, PyTorch gerektirmeyen hafif ve hızlı model)
* **LLM:** OpenRouter API (`google/gemini-2.0-flash-exp:free`, `meta-llama/llama-3.3-70b-instruct:free` vb.)

---

## 🚀 Hızlı Başlangıç

### 1. Bağımlılıkları Yükleyin
```bash
pip install -r requirements.txt
```

### 2. API Anahtarınızı ve Ayarlarınızı Tanımlayın
`.env.example` dosyasını `.env` olarak kopyalayıp [OpenRouter](https://openrouter.ai/keys) API anahtarınızı ve kullanmak istediğiniz model/prompt ayarlarını girin:
```bash
cp .env.example .env
```
```env
OPENROUTER_API_KEY=sk-or-v1-xxxxxx
OPENROUTER_MODEL=google/gemini-2.0-flash-exp:free
PROMPT_VERSION=v3
```

### 3. Verileri Vektör Veritabanına Yükleyin (Ingestion)
```bash
python ingest.py
```
Bu adım kılavuzu okur, küçük parçalara böler, açık kaynak model ile vektörleştirir ve `chroma_db/` klasörüne kaydeder.

### 4. Soru Sorun

#### Seçenek A: Modern Web Arayüzü (FastAPI)
```bash
python app.py
```
Veya doğrudan Uvicorn ile başlatmak için:
```bash
uvicorn app:app --reload --port 5000
```
Tarayıcınızda [http://127.0.0.1:5000](http://127.0.0.1:5000) adresine giderek şık web arayüzünden sorularınızı sorabilir, [http://127.0.0.1:5000/docs](http://127.0.0.1:5000/docs) üzerinden Swagger API dokümantasyonunu inceleyebilirsiniz.

#### Seçenek B: Konsol / Terminal
```bash
python query.py
```
Veya doğrudan tek bir soru sormak için:
```bash
python query.py "E-04 hatası aldım ne yapmam gerekiyor?"
```

#### Seçenek C: Docker ile Çalıştırma
```bash
docker compose up --build
```
Yereldeki `chroma_db/` klasörü imajın içine dahil edilir (yoksa ilk açılışta `ingest.py` otomatik çalışır) ve ardından uygulama [http://127.0.0.1:5000](http://127.0.0.1:5000) adresinde ayağa kalkar.

---

## 🧪 Deneyebileceğiniz Örnek Sorular
1. *"E-12 hatası çıktı, demleme ünitesini nasıl temizlemeliyim?"*
2. *"Makineyi temizlemek için beyaz sirke kullanabilir miyim?"* (Garanti kuralını test eder)
3. *"Wi-Fi kurulumunda neden 5 GHz ağı göremiyorum?"*
4. *"Cihazın pompa basıncı ve su haznesi kapasitesi nedir?"*
