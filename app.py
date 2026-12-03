import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from agent import DEFAULT_MODEL, MCPAgentClient
from prompt_loader import load_prompt

load_dotenv()

BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "chroma_db"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Uygulama ömrü boyunca MCP Sunucusu bağlantısını yönetir."""
    async with MCPAgentClient() as mcp_agent:
        app.state.mcp_agent = mcp_agent
        yield
    app.state.mcp_agent = None


app = FastAPI(
    title="AeroBrew Pro X9 MCP Agentic RAG Asistanı",
    description="FastAPI + MCP (Model Context Protocol) tabanlı Agentic RAG web uygulaması ve API.",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class AskRequest(BaseModel):
    question: str = Field("", description="Kullanıcının asistanı sorgulamak için gönderdiği soru")


class SourceItem(BaseModel):
    id: int
    content: str


class ToolCallItem(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    result_count: int = 0


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    tool_calls: list[ToolCallItem] = Field(default_factory=list)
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
    prompt_ver = os.getenv("PROMPT_VERSION", "v3")
    prompt_data = load_prompt(prompt_ver)
    has_db = CHROMA_DIR.exists()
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

    if not CHROMA_DIR.exists():
        return JSONResponse(
            status_code=500,
            content={
                "error": "ChromaDB veritabanı bulunamadı. Lütfen önce 'python ingest.py' çalıştırın."
            },
        )

    mcp_agent: MCPAgentClient | None = getattr(request.app.state, "mcp_agent", None)
    if mcp_agent is None:
        return JSONResponse(
            status_code=500,
            content={"error": "MCP istemcisi henüz hazır değil."},
        )

    try:
        result = await mcp_agent.ask(question)
        return AskResponse(
            answer=result.answer,
            sources=[SourceItem(**src) for src in result.sources],
            tool_calls=[ToolCallItem(**tc) for tc in result.tool_calls],
            model=result.model,
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Bir hata oluştu: {str(e)}"})


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚀 AeroBrew Pro X9 MCP Agentic RAG Web Arayüzü Başlatılıyor...")
    print("👉 Tarayıcınızda açın: http://127.0.0.1:5000")
    print("📘 API Dokümantasyonu: http://127.0.0.1:5000/docs")
    print("=" * 60 + "\n")
    uvicorn.run("app:app", host="127.0.0.1", port=5000, reload=True)
