import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from prompt_loader import load_prompt

load_dotenv()

BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "chroma_db"
DEFAULT_MODEL = "google/gemini-2.0-flash-exp:free"


def _load_vector_store() -> Chroma | None:
    """ChromaDB dizini mevcutsa embedding modeli ve vektör veritabanını yükler."""
    if not CHROMA_DIR.exists():
        return None
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Uygulama başlangıcında vektör veritabanını belleğe alır."""
    app.state.vector_store = _load_vector_store()
    yield


app = FastAPI(
    title="AeroBrew Pro X9 RAG Asistanı",
    description="FastAPI tabanlı RAG (Retrieval-Augmented Generation) web uygulaması ve API.",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class AskRequest(BaseModel):
    question: str = Field("", description="Kullanıcının asistanı sorgulamak için gönderdiği soru")


class SourceItem(BaseModel):
    id: int
    content: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    model: str


class ErrorResponse(BaseModel):
    error: str


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Frontend ile uyumlu olması için doğrulama hatalarını {'error': ...} formatında döndürür."""
    return JSONResponse(
        status_code=422,
        content={"error": "Geçersiz istek formatı. Lütfen JSON içinde metin tipinde 'question' alanı gönderin."},
    )


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    model_name = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
    prompt_ver = os.getenv("PROMPT_VERSION", "v2")
    prompt_data = load_prompt(prompt_ver)
    has_db = getattr(request.app.state, "vector_store", None) is not None
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "model_name": model_name,
            "prompt_version": prompt_data["version"],
            "prompt_desc": prompt_data["description"],
            "has_db": has_db,
        },
    )


@app.post(
    "/api/ask",
    response_model=AskResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def ask(payload: AskRequest, request: Request):
    question = payload.question.strip()
    if not question:
        return JSONResponse(status_code=400, content={"error": "Lütfen bir soru girin."})

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or api_key == "your_openrouter_api_key_here":
        return JSONResponse(
            status_code=500,
            content={
                "error": ".env dosyasında geçerli bir OPENROUTER_API_KEY bulunamadı. Lütfen ekleyip uygulamayı yeniden başlatın."
            },
        )

    vector_store = getattr(request.app.state, "vector_store", None)
    if vector_store is None:
        vector_store = _load_vector_store()
        request.app.state.vector_store = vector_store
        if vector_store is None:
            return JSONResponse(
                status_code=500,
                content={
                    "error": "ChromaDB veritabanı bulunamadı. Lütfen önce 'python ingest.py' çalıştırın."
                },
            )

    model_name = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)

    try:
        # 1. RETRIEVAL (En alakalı 3 parça)
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})
        retrieved_docs = await retriever.ainvoke(question)

        sources: list[SourceItem] = []
        context_text = ""
        for i, doc in enumerate(retrieved_docs, start=1):
            content = doc.page_content.strip()
            sources.append(SourceItem(id=i, content=content))
            context_text += f"\n--- Kaynak Parça {i} ---\n{content}\n"

        # 2. PROMPT AUGMENTATION (YAML'dan Yüklenen Versiyon)
        prompt_ver = os.getenv("PROMPT_VERSION", "v2")
        prompt_data = load_prompt(prompt_ver)
        prompt_template = prompt_data["template"]

        formatted_prompt = prompt_template.format_messages(
            context=context_text,
            question=question,
        )

        # 3. GENERATION
        llm = ChatOpenAI(
            model=model_name,
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0.2,
        )
        response = await llm.ainvoke(formatted_prompt)

        return AskResponse(
            answer=response.content,
            sources=sources,
            model=model_name,
        )

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Bir hata oluştu: {str(e)}"})


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚀 AeroBrew Pro X9 Web Arayüzü Başlatılıyor (FastAPI)...")
    print("👉 Tarayıcınızda açın: http://127.0.0.1:5000")
    print("📘 API Dokümantasyonu: http://127.0.0.1:5000/docs")
    print("=" * 60 + "\n")
    uvicorn.run("app:app", host="127.0.0.1", port=5000, reload=True)
