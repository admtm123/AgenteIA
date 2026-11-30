"""Leitura e validação das configurações locais do agente."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Configuracao:
    """Valores necessários para conectar o LLM e a API de estoque."""

    google_api_key: str
    modelo_google: str
    url_api_estoque: str
    timeout_api_segundos: float


def carregar_configuracao() -> Configuracao:
    """Carrega o arquivo `.env` do projeto e valida os valores obrigatórios.

    O arquivo fica ao lado de `requirements.txt`, em `agente-ia/src`. Valores que
    já estejam definidos no ambiente do sistema têm precedência sobre o `.env`.
    """
    caminho_env = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(dotenv_path=caminho_env, override=False)

    chave_google = os.getenv("GOOGLE_API_KEY", "").strip()
    if not chave_google:
        raise ValueError(
            "GOOGLE_API_KEY não foi definida. Copie .env.example para .env "
            "e configure uma chave do Google AI Studio."
        )

    url_api = os.getenv("API_ESTOQUE_URL", "http://127.0.0.1:8000").strip().rstrip("/")
    if not url_api:
        raise ValueError("API_ESTOQUE_URL não pode ficar vazia.")

    try:
        timeout = float(os.getenv("API_TIMEOUT_SECONDS", "5"))
    except ValueError as erro:
        raise ValueError("API_TIMEOUT_SECONDS deve ser um número positivo.") from erro
    if timeout <= 0:
        raise ValueError("API_TIMEOUT_SECONDS deve ser um número positivo.")

    modelo = os.getenv("GOOGLE_MODEL", "gemini-4-hydrogen").strip()
    if not modelo:
        raise ValueError("GOOGLE_MODEL não pode ficar vazio.")

    return Configuracao(
        google_api_key=chave_google,
        modelo_google=modelo,
        url_api_estoque=url_api,
        timeout_api_segundos=timeout,
    )
