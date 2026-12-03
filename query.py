import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from agent import MCPAgentClient

load_dotenv()

BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "chroma_db"


def _print_result(question: str, result) -> None:
    print("\n" + "=" * 65)
    print(f"🔍 SORU: {question}")
    print("=" * 65)
    print(f"🤖 [MODEL] {result.model} | 📝 [PROMPT] {result.prompt_version}")

    if result.tool_calls:
        print("\n🔌 [MCP TOOL ÇAĞRILARI]:")
        for idx, tc in enumerate(result.tool_calls, start=1):
            print(f"  [{idx}] {tc['name']}({tc['args']}) -> {tc['result_count']} parça")
    else:
        print("\n💬 [DOĞRUDAN YANIT] MCP aracı çağrılmadı (genel mesaj).")

    if result.sources:
        print("\n📚 [MCP / CHROMADB] Getirilen İlgili Metin Parçaları:")
        print("-" * 65)
        for src in result.sources:
            print(f"[{src['id']}] {src['content'][:180]}...")
        print("-" * 65)

    print("\n💡 CEVAP:")
    print(result.answer)
    print("=" * 65)


def _check_prerequisites() -> bool:
    if not CHROMA_DIR.exists():
        print("❌ HATA: 'chroma_db' dizini bulunamadı! Lütfen önce 'python ingest.py' çalıştırın.")
        return False

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or api_key == "your_openrouter_api_key_here":
        print("\n⚠️  UYARI: .env dosyasında geçerli bir 'OPENROUTER_API_KEY' bulunamadı.")
        print("Lütfen .env dosyasını açıp API anahtarınızı ekleyin.\n")
        return False

    return True


async def run_cli() -> None:
    if not _check_prerequisites():
        sys.exit(1)

    async with MCPAgentClient() as agent:
        if len(sys.argv) > 1:
            question = " ".join(sys.argv[1:])
            result = await agent.ask(question)
            _print_result(question, result)
            return

        print("☕ AeroBrew Pro X9 MCP Agentic RAG Asistanına Hoş Geldiniz!")
        print("Çıkmak için 'q' veya 'exit' yazabilirsiniz.\n")
        while True:
            try:
                user_input = input("\nSorunuzu girin (Örn: E-04 hatası aldım ne yapmalıyım?): ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ["q", "exit", "quit", "cikis"]:
                    print("Görüşmek üzere!")
                    break
                result = await agent.ask(user_input)
                _print_result(user_input, result)
            except KeyboardInterrupt:
                print("\nÇıkış yapıldı.")
                break


def main() -> None:
    asyncio.run(run_cli())


if __name__ == "__main__":
    main()
