from pathlib import Path
import yaml
from langchain_core.prompts import ChatPromptTemplate

PROMPTS_DIR = Path(__file__).parent / "prompts"

def load_prompt(version: str = "v2"):
    """
    İstenen versiyondaki YAML prompt dosyasını yükler.
    Örnek: load_prompt("v1") veya load_prompt("v2")
    """
    file_path = PROMPTS_DIR / f"qa_{version}.yaml"
    
    if not file_path.exists():
        # Varsayılan olarak v2'ye dön
        file_path = PROMPTS_DIR / "qa_v2.yaml"
    
    with open(file_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
        
    full_prompt_text = f"{data.get('system_prompt', '')}\n\n{data.get('template', '')}"
    
    prompt_template = ChatPromptTemplate.from_template(full_prompt_text)
    
    return {
        "template": prompt_template,
        "version": data.get("version", version),
        "description": data.get("description", "")
    }
