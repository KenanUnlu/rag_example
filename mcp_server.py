import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import Chroma
from mcp.server import MCPServer

load_dotenv()

BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "chroma_db"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

_vector_store: Chroma | None = None

mcp = MCPServer(
    name="AeroBrew Manual MCP Server",
    description="AeroBrew Pro X9 resmi kullanım kılavuzu için ChromaDB tabanlı MCP sunucusu.",
)


def _get_vector_store() -> Chroma | None:
    """ChromaDB vektör deposunu tek sefer yükleyip önbellekte tutar."""
    global _vector_store
    if _vector_store is not None:
        return _vector_store
    if not CHROMA_DIR.exists():
        return None
    embeddings = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
    _vector_store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    return _vector_store


@mcp.tool(
    description=(
        "AeroBrew Pro X9 resmi kullanım kılavuzunda anlamsal arama yapar. "
        "Hata kodları (ör. E-04, E-12), kurulum, Wi-Fi, temizlik/bakım, "
        "parça numaraları, teknik özellikler ve garanti koşulları hakkında bilgi almak için kullanın."
    )
)
def search_manual(query: str, k: int = 3) -> str:
    """Kullanım kılavuzunda verilen sorguya en yakın metin parçalarını getirir."""
    vector_store = _get_vector_store()
    if vector_store is None:
        return json.dumps(
            {
                "error": "ChromaDB veritabanı bulunamadı. Lütfen önce 'python ingest.py' çalıştırın.",
                "query": query,
                "results": [],
            },
            ensure_ascii=False,
        )

    safe_k = max(1, min(int(k), 10))
    docs = vector_store.similarity_search(query, k=safe_k)
    results = [
        {"rank": idx, "content": doc.page_content.strip()}
        for idx, doc in enumerate(docs, start=1)
    ]
    return json.dumps(
        {"query": query, "count": len(results), "results": results},
        ensure_ascii=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroBrew Pro X9 ChromaDB MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP iletişim protokolü (varsayılan: stdio)",
    )
    args = parser.parse_args()

    # stdio modunda stdout yalnızca JSON-RPC mesajları için kullanılmalıdır.
    if args.transport != "stdio":
        print(f"MCP Server başlatılıyor ({args.transport})...", file=sys.stderr)

    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
