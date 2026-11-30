"""Testes para a configuração segura do provedor Google Gemini."""

import pytest

from agente_estoque.config import carregar_configuracao


def test_configuracao_exige_google_api_key(monkeypatch):
    # Uma variável vazia impede que uma chave do ambiente local ou do .env
    # interfira no cenário que verifica a ausência de credenciais.
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "chave-openai-antiga-de-teste")

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        carregar_configuracao()


def test_configuracao_carrega_chave_e_modelo_google(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "chave-google-de-teste")
    monkeypatch.setenv("GOOGLE_MODEL", "gemini-modelo-de-teste")

    configuracao = carregar_configuracao()

    assert configuracao.google_api_key == "chave-google-de-teste"
    assert configuracao.modelo_google == "gemini-modelo-de-teste"
