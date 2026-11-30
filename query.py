import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# .env dosyasını oku
load_dotenv()

BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "chroma_db"

def get_vector_store():
    if not CHROMA_DIR.exists():
        print("❌ HATA: 'chroma_db' dizini bulunamadı! Lütfen önce 'python ingest.py' çalıştırın.")
        sys.exit(1)
        
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings
    )

def ask_question(question: str):
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or api_key == "your_openrouter_api_key_here":
        print("\n⚠️  UYARI: .env dosyasında geçerli bir 'OPENROUTER_API_KEY' bulunamadı.")
        print("Lütfen .env dosyasını açıp API anahtarınızı ekleyin.\n")
        return

    model_name = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-exp:free")

    # 1. ChromaDB'den benzer parçaları getir (RETRIEVAL)
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})  # En alakalı 3 parça
    retrieved_docs = retriever.invoke(question)

    print("\n" + "=" * 65)
    print(f"🔍 SORU: {question}")
    print("=" * 65)

    print("\n📚 [RETRIEVAL] ChromaDB'den Getirilen İlgili Metin Parçaları:")
    print("-" * 65)
    context_text = ""
    for i, doc in enumerate(retrieved_docs, start=1):
        content = doc.page_content.strip()
        context_text += f"\n--- Kaynak Parça {i} ---\n{content}\n"
        print(f"[{i}] {content[:180]}...")
    print("-" * 65)

    # 2. LLM Promptunu Oluştur (AUGMENTATION)
    prompt_template = ChatPromptTemplate.from_template("""
Sen AeroBrew Pro X9 akıllı kahve makinesi için resmi bir teknik destek uzmanısın.
Aşağıda verilen BİLGİ KAYNAĞI metinlerini dikkatle oku ve kullanıcının sorusunu YALNIZCA bu belgedeki bilgilere dayanarak yanıtla.

Belgede yer almayan hiçbir bilgiyi tahmin etme veya uydurma. Eğer bilgi metinde yoksa "Bu konu hakkında kullanım kılavuzunda bilgi yer almamaktadır." de.

BİLGİ KAYNAĞI:
{context}

KULLANICI SORUSU:
{question}

DETAYLI VE YARDIMSEVER YANIT:
""")

    formatted_prompt = prompt_template.format_messages(
        context=context_text,
        question=question
    )

    # 3. OpenRouter üzerinden LLM'e Gönder (GENERATION)
    print(f"\n🤖 [GENERATION] OpenRouter ({model_name}) Yanıtı Üretiyor...\n")
    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.2  # Düşük temperature halüsinasyonu azaltır
    )

    response = llm.invoke(formatted_prompt)
    print("💡 CEVAP:")
    print(response.content)
    print("=" * 65)

def main():
    if len(sys.argv) > 1:
        # Komut satırından tek bir soru sorulduğunda
        question = " ".join(sys.argv[1:])
        ask_question(question)
    else:
        # Etkileşimli konsol modu
        print("☕ AeroBrew Pro X9 RAG Asistanına Hoş Geldiniz!")
        print("Çıkmak için 'q' veya 'exit' yazabilirsiniz.\n")
        while True:
            try:
                user_input = input("\nSorunuzu girin (Örn: E-04 hatası aldım ne yapmalıyım?): ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ["q", "exit", "quit", "cikis"]:
                    print("Görüşmek üzere!")
                    break
                ask_question(user_input)
            except KeyboardInterrupt:
                print("\nÇıkış yapıldı.")
                break

if __name__ == "__main__":
    main()
