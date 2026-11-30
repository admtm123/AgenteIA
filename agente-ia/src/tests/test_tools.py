"""Testes unitários da ferramenta, sem depender de uma API em execução."""

import json

import requests

from agente_estoque.formatting import classificar_estoque
from agente_estoque.schemas import ProdutoEstoque
from agente_estoque.tools import consultar_estoque


class RespostaHTTPFalsa:
    """Resposta mínima que simula o contrato usado pela ferramenta."""

    def __init__(self, status_code: int, corpo: dict):
        self.status_code = status_code
        self._corpo = corpo

    def json(self) -> dict:
        return self._corpo

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


def produto(codigo: str = "PRD-001", nome: str = "Mouse sem fio") -> dict:
    """Retorna um exemplo compatível com o modelo de saída real da API."""
    return {
        "codigo": codigo,
        "nome": nome,
        "categoria": "Periféricos",
        "quantidade_atual": 5,
        "estoque_minimo": 10,
        "unidade": "un",
    }


def invocar(codigo: str | None = None) -> dict:
    """Invoca a ferramenta LangChain e converte o JSON normalizado para teste."""
    retorno = consultar_estoque.invoke({"codigo": codigo})
    return json.loads(retorno)


def test_consulta_por_codigo_valida_e_retorna_produto(monkeypatch):
    chamadas = []

    def get_falso(url, **kwargs):
        chamadas.append((url, kwargs))
        return RespostaHTTPFalsa(200, produto())

    monkeypatch.setenv("API_ESTOQUE_URL", "http://estoque-teste")
    monkeypatch.setattr("agente_estoque.tools.requests.get", get_falso)

    resultado = invocar("PRD-001")

    assert resultado["sucesso"] is True
    assert resultado["produtos"][0]["codigo"] == "PRD-001"
    assert chamadas[0][0] == "http://estoque-teste/produtos/PRD-001"
    assert chamadas[0][1]["timeout"] > 0


def test_codigo_invalido_nao_dispara_requisicao(monkeypatch):
    def get_proibido(*args, **kwargs):
        raise AssertionError("A API não deve ser chamada para um código inválido.")

    monkeypatch.setattr("agente_estoque.tools.requests.get", get_proibido)

    resultado = invocar("ABC-001")

    assert resultado["sucesso"] is False
    assert resultado["erro"] == "parametro_invalido"


def test_produto_inexistente_e_convertido_em_erro_controlado(monkeypatch):
    monkeypatch.setattr(
        "agente_estoque.tools.requests.get",
        lambda *args, **kwargs: RespostaHTTPFalsa(
            404,
            {"erro": "produto_nao_encontrado", "mensagem": "Produto não encontrado."},
        ),
    )

    resultado = invocar("PRD-999")

    assert resultado["sucesso"] is False
    assert resultado["erro"] == "produto_nao_encontrado"


def test_api_indisponivel_e_tratada_sem_excecao_para_o_usuario(monkeypatch):
    def get_indisponivel(*args, **kwargs):
        raise requests.ConnectionError("servidor offline")

    monkeypatch.setattr("agente_estoque.tools.requests.get", get_indisponivel)

    resultado = invocar()

    assert resultado["sucesso"] is False
    assert resultado["erro"] == "api_indisponivel"
    assert "Confirme se ela está em execução" in resultado["mensagem"]


def test_timeout_da_api_e_tratado_como_falha_previsivel(monkeypatch):
    def get_com_timeout(*args, **kwargs):
        raise requests.Timeout("tempo excedido")

    monkeypatch.setattr("agente_estoque.tools.requests.get", get_com_timeout)

    resultado = invocar()

    assert resultado["sucesso"] is False
    assert resultado["erro"] == "api_timeout"


def test_resposta_da_api_com_formato_invalido_nao_gera_dados_inventados(monkeypatch):
    monkeypatch.setattr(
        "agente_estoque.tools.requests.get",
        lambda *args, **kwargs: RespostaHTTPFalsa(200, {"total": 1, "produtos": []}),
    )

    resultado = invocar()

    assert resultado["sucesso"] is False
    assert resultado["erro"] == "resposta_api_invalida"


def test_busca_por_nome_ambiguo_retorna_sugestoes(monkeypatch):
    monkeypatch.setattr(
        "agente_estoque.tools.requests.get",
        lambda *args, **kwargs: RespostaHTTPFalsa(
            200,
            {
                "total": 2,
                "produtos": [
                    produto("PRD-001", "Mouse sem fio"),
                    produto("PRD-002", "Mouse gamer"),
                ],
            },
        ),
    )

    retorno = consultar_estoque.invoke({"nome": "mouse"})
    resultado = json.loads(retorno)

    assert resultado["sucesso"] is False
    assert resultado["erro"] == "produto_ambiguo"
    assert {item["codigo"] for item in resultado["sugestoes"]} == {"PRD-001", "PRD-002"}


def test_classificacao_respeita_zero_abaixo_no_limite_e_acima():
    casos = [
        (0, "esgotado"),
        (9, "baixo"),
        (10, "no limite mínimo"),
        (11, "disponível"),
    ]

    for quantidade, esperado in casos:
        item = ProdutoEstoque(**{**produto(), "quantidade_atual": quantidade, "estoque_minimo": 10})
        assert classificar_estoque(item) == esperado
