"""Cenários acadêmicos ponta a ponta com LLM e transporte HTTP simulados.

Os testes executam o LangGraph e a ferramenta real; apenas o provedor do LLM e
a resposta HTTP são substituídos para que os resultados sejam reproduzíveis.
"""

from agente_estoque import graph
from agente_estoque.config import Configuracao
from agente_estoque.schemas import InterpretacaoSolicitacao


class LLMDeCenario:
    """Devolve a decisão fixa que representa a interpretação do pedido no cenário."""

    def __init__(self, decisao: InterpretacaoSolicitacao):
        self.decisao = decisao

    def with_structured_output(self, esquema):
        return self

    def invoke(self, mensagens):
        return self.decisao


class RespostaHTTPDeCenario:
    """Resposta mínima compatível com os métodos usados pela ferramenta."""

    def __init__(self, status_code: int, corpo: dict):
        self.status_code = status_code
        self.corpo = corpo

    def json(self) -> dict:
        return self.corpo

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"Status HTTP inesperado no cenário: {self.status_code}")


def configuracao_de_cenario() -> Configuracao:
    """Usa valores fictícios para garantir que nenhum segredo real seja necessário."""
    return Configuracao(
        google_api_key="chave-de-teste",
        modelo_google="modelo-falso",
        url_api_estoque="http://estoque-teste",
        timeout_api_segundos=1,
    )


def montar_agente(monkeypatch, decisao: InterpretacaoSolicitacao):
    """Injeta a interpretação previsível e compila o grafo real."""
    monkeypatch.setattr(
        graph,
        "ChatGoogleGenerativeAI",
        lambda **kwargs: LLMDeCenario(decisao),
    )
    return graph.construir_agente(configuracao=configuracao_de_cenario())


def test_cenario_1_analisa_estoque_de_produto_existente(monkeypatch):
    """Entrada, ferramenta HTTP, classificação e resposta observável."""
    chamadas_http = []
    dados_produto = {
        "codigo": "PRD-001",
        "nome": "Mouse sem fio",
        "categoria": "Periféricos",
        "quantidade_atual": 5,
        "estoque_minimo": 10,
        "unidade": "un",
    }

    def get_falso(url, **kwargs):
        chamadas_http.append((url, kwargs))
        return RespostaHTTPDeCenario(200, dados_produto)

    monkeypatch.setenv("API_ESTOQUE_URL", "http://estoque-teste")
    monkeypatch.setattr("agente_estoque.tools.requests.get", get_falso)
    agente = montar_agente(
        monkeypatch,
        InterpretacaoSolicitacao(acao="consultar", codigo="PRD-001"),
    )

    resultado = agente.invoke({"solicitacao": "Como está o estoque do PRD-001?"})

    assert resultado["resposta"] == (
        "Consultei a API e encontrei este produto:\n"
        "- Mouse sem fio (PRD-001): baixo; 5 un disponíveis; nível mínimo: 10 un."
    )
    assert len(chamadas_http) == 1
    assert chamadas_http[0][0] == "http://estoque-teste/produtos/PRD-001"


def test_cenario_2_trata_codigo_de_produto_inexistente(monkeypatch):
    """A API simulada retorna 404 e o agente não inventa dados para o produto."""
    chamadas_http = []

    def get_falso(url, **kwargs):
        chamadas_http.append(url)
        return RespostaHTTPDeCenario(
            404,
            {"erro": "produto_nao_encontrado", "mensagem": "Produto não encontrado."},
        )

    monkeypatch.setenv("API_ESTOQUE_URL", "http://estoque-teste")
    monkeypatch.setattr("agente_estoque.tools.requests.get", get_falso)
    agente = montar_agente(
        monkeypatch,
        InterpretacaoSolicitacao(acao="consultar", codigo="PRD-999"),
    )

    resultado = agente.invoke({"solicitacao": "Consulte o produto PRD-999."})

    assert resultado["resposta"] == "Não encontrei produto cadastrado com o código PRD-999."
    assert chamadas_http == ["http://estoque-teste/produtos/PRD-999"]


def test_cenario_3_responde_conceito_sem_consultar_api(monkeypatch):
    """Uma definição geral é respondida sem fazer uma chamada HTTP desnecessária."""
    decisao = InterpretacaoSolicitacao(
        acao="explicar_conceito",
        mensagem=(
            "Estoque mínimo é o limite usado como alerta para reposição. "
            "Ao atingir ou ficar abaixo dele, o estoque precisa de atenção."
        ),
    )
    agente = montar_agente(monkeypatch, decisao)

    def get_proibido(*args, **kwargs):
        raise AssertionError("Uma pergunta conceitual não deve consultar a API.")

    monkeypatch.setattr("agente_estoque.tools.requests.get", get_proibido)

    resultado = agente.invoke({"solicitacao": "O que significa estoque mínimo?"})

    assert resultado["resposta"] == decisao.mensagem
