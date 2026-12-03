from pathlib import Path
import yaml
from langchain_core.prompts import ChatPromptTemplate

PROMPTS_DIR = Path(__file__).parent / "prompts"

def load_prompt(version: str = "v3"):
    """
    İstenen versiyondaki YAML prompt dosyasını yükler.
    Örnek: load_prompt("v1"), load_prompt("v2") veya load_prompt("v3")
    """
    file_path = PROMPTS_DIR / f"qa_{version}.yaml"

    if not file_path.exists():
        # Varsayılan olarak v3'e dön
        file_path = PROMPTS_DIR / "qa_v3.yaml"

    with open(file_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    system_prompt = data.get("system_prompt", "")
    user_template = data.get("template", "")
    full_prompt_text = f"{system_prompt}\n\n{user_template}".strip()

    prompt_template = ChatPromptTemplate.from_template(full_prompt_text)

    return {
        "template": prompt_template,
        "system_prompt": system_prompt.strip(),
        "version": data.get("version", version),
        "description": data.get("description", ""),
    }
