import os
import sys
from pathlib import Path
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

app = Flask(__name__)

BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "chroma_db"

# Vektör veritabanını ve embedding modelini önceden belleğe al
vector_store = None
if CHROMA_DIR.exists():
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vector_store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings
    )

@app.route("/")
def index():
    model_name = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-exp:free")
    has_db = vector_store is not None
    return render_template("index.html", model_name=model_name, has_db=has_db)

@app.route("/api/ask", methods=["POST"])
def ask():
    global vector_store
    data = request.get_json() or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Lütfen bir soru girin."}), 400

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or api_key == "your_openrouter_api_key_here":
        return jsonify({
            "error": ".env dosyasında geçerli bir OPENROUTER_API_KEY bulunamadı. Lütfen ekleyip uygulamayı yeniden başlatın."
        }), 500

    if vector_store is None:
        if CHROMA_DIR.exists():
            embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
            vector_store = Chroma(
                persist_directory=str(CHROMA_DIR),
                embedding_function=embeddings
            )
        else:
            return jsonify({
                "error": "ChromaDB veritabanı bulunamadı. Lütfen önce 'python ingest.py' çalıştırın."
            }), 500

    model_name = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-exp:free")

    try:
        # 1. RETRIEVAL (En alakalı 3 parça)
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})
        retrieved_docs = retriever.invoke(question)

        sources = []
        context_text = ""
        for i, doc in enumerate(retrieved_docs, start=1):
            content = doc.page_content.strip()
            sources.append({
                "id": i,
                "content": content
            })
            context_text += f"\n--- Kaynak Parça {i} ---\n{content}\n"

        # 2. PROMPT AUGMENTATION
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

        # 3. GENERATION
        llm = ChatOpenAI(
            model=model_name,
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0.2
        )
        response = llm.invoke(formatted_prompt)

        return jsonify({
            "answer": response.content,
            "sources": sources,
            "model": model_name
        })

    except Exception as e:
        return jsonify({"error": f"Bir hata oluştu: {str(e)}"}), 500

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚀 AeroBrew Pro X9 Web Arayüzü Başlatılıyor...")
    print("👉 Tarayıcınızda açın: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(host="127.0.0.1", port=5000, debug=True)
