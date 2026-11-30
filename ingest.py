import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import Chroma

# .env dosyasındaki değişkenleri yükle
load_dotenv()

# Dizin yolları
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "aerobrew_manual.txt"
CHROMA_DIR = BASE_DIR / "chroma_db"

def run_ingestion():
    print("=" * 60)
    print("🚀 RAG Veri Hazırlama & Vektörleştirme (Ingestion) Başlıyor...")
    print("=" * 60)

    # 1. Adım: Belgeyi Yükle
    print(f"\n[1/4] Belge yükleniyor: {DATA_PATH.name}")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {DATA_PATH}")
    
    loader = TextLoader(str(DATA_PATH), encoding="utf-8")
    raw_documents = loader.load()
    total_chars = len(raw_documents[0].page_content)
    print(f"  ✓ Belge başarıyla okundu. Toplam karakter sayısı: {total_chars}")

    # 2. Adım: Metni Mantıksal Parçalara Böl (Chunking)
    # Neden chunking yapıyoruz?
    # - LLM'in bağlam penceresini gereksiz yere şişirmemek,
    # - Soruyla doğrudan alakalı spesifik paragrafı nokta atışı bulabilmek.
    # Neden chunk_overlap?
    # - Bir cümlenin veya kuralın tam sınırda ikiye bölünmesini ve anlam kaybını önlemek.
    print("\n[2/4] Metin parçalanıyor (Chunking)...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,          # Her parçada yaklaşık karakter sayısı
        chunk_overlap=80,        # Bir önceki parçayla kesişim payı
        separators=["\n\n", "\n", " ", ""]  # Öncelikli bölme noktaları
    )
    chunks = text_splitter.split_documents(raw_documents)
    print(f"  ✓ Toplam {len(chunks)} adet chunk (metin parçası) oluşturuldu.")
    
    # İlk chunk örneğini ekrana basalım
    print("\n--- Örnek İlk Chunk ---")
    print(chunks[0].page_content.strip())
    print("-" * 30)

    # 3. Adım: Açık Kaynak Embedding Modeli Başlat
    # FastEmbed: CPU üzerinde hızlı, PyTorch indirme zorunluluğu olmayan ONNX tabanlı model
    # Varsayılan model: BAAI/bge-small-en-v1.5 veya sentence-transformers
    print("\n[3/4] Açık kaynak embedding modeli yükleniyor (FastEmbed / BAAI)...")
    embeddings = FastEmbedEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )
    print("  ✓ Embedding modeli hazır.")

    # 4. Adım: Vektörleri ChromaDB'ye Kaydet
    print(f"\n[4/4] Parçalar vektörleştirilip ChromaDB'ye yazılıyor: {CHROMA_DIR.name}/")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR)
    )
    print(f"  ✓ Başarılı! {len(chunks)} parça yerel vektör veritabanına indekslendi.")
    print("=" * 60)
    print("🎉 Ingestion tamamlandı! Artık 'python query.py' ile soru sorabilirsiniz.")
    print("=" * 60)

if __name__ == "__main__":
    run_ingestion()
