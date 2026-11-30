"""Testes do fluxo do LangGraph usando um LLM e uma ferramenta simulados."""

from agente_estoque import graph
from agente_estoque.config import Configuracao
from agente_estoque.schemas import InterpretacaoSolicitacao, ResultadoConsulta


class LLMFalso:
    """Substitui a chamada externa ao provedor por uma interpretação fixa."""

    def __init__(self, interpretacao: InterpretacaoSolicitacao):
        self.interpretacao = interpretacao
        self.chamadas = 0

    def with_structured_output(self, esquema):
        return self

    def invoke(self, mensagens):
        self.chamadas += 1
        return self.interpretacao


class FerramentaFalsa:
    """Registra se o caminho condicional do grafo consultou a ferramenta."""

    def __init__(self, resposta: str = ""):
        self.resposta = resposta
        self.chamadas = []

    def invoke(self, argumentos):
        self.chamadas.append(argumentos)
        return self.resposta


def configuracao_teste() -> Configuracao:
    """Configuração descartável: nenhum segredo real é necessário nos testes."""
    return Configuracao(
        google_api_key="chave-de-teste",
        modelo_google="modelo-falso",
        url_api_estoque="http://estoque-teste",
        timeout_api_segundos=1,
    )


def test_solicitacao_ambigua_termina_sem_chamar_ferramenta(monkeypatch):
    interpretacao = InterpretacaoSolicitacao(
        acao="esclarecer",
        mensagem="Qual produto você deseja consultar?",
    )
    ferramenta = FerramentaFalsa()
    monkeypatch.setattr(graph, "ChatGoogleGenerativeAI", lambda **kwargs: LLMFalso(interpretacao))
    monkeypatch.setattr(graph, "consultar_estoque", ferramenta)

    agente = graph.construir_agente(configuracao=configuracao_teste())
    resultado = agente.invoke({"solicitacao": "Quanto tem dele?"})

    assert resultado["resposta"] == "Qual produto você deseja consultar?"
    assert ferramenta.chamadas == []


def test_entrada_vazia_nao_chama_llm_nem_ferramenta(monkeypatch):
    interpretacao = InterpretacaoSolicitacao(acao="consultar", codigo="PRD-001")
    llm = LLMFalso(interpretacao)
    ferramenta = FerramentaFalsa()
    monkeypatch.setattr(graph, "ChatGoogleGenerativeAI", lambda **kwargs: llm)
    monkeypatch.setattr(graph, "consultar_estoque", ferramenta)

    agente = graph.construir_agente(configuracao=configuracao_teste())
    resultado = agente.invoke({"solicitacao": "   "})

    assert "Digite uma solicitação" in resultado["resposta"]
    assert llm.chamadas == 0
    assert ferramenta.chamadas == []


def test_entrada_longa_e_rejeitada_antes_do_llm(monkeypatch):
    interpretacao = InterpretacaoSolicitacao(acao="consultar", codigo="PRD-001")
    llm = LLMFalso(interpretacao)
    ferramenta = FerramentaFalsa()
    monkeypatch.setattr(graph, "ChatGoogleGenerativeAI", lambda **kwargs: llm)
    monkeypatch.setattr(graph, "consultar_estoque", ferramenta)

    agente = graph.construir_agente(configuracao=configuracao_teste())
    resultado = agente.invoke({"solicitacao": "x" * (graph.LIMITE_SOLICITACAO_CARACTERES + 1)})

    assert "excede o limite" in resultado["resposta"]
    assert llm.chamadas == 0
    assert ferramenta.chamadas == []


def test_pedido_de_alteracao_e_recusado_sem_chamar_ferramenta(monkeypatch):
    interpretacao = InterpretacaoSolicitacao(acao="modificacao_nao_suportada")
    ferramenta = FerramentaFalsa()
    monkeypatch.setattr(graph, "ChatGoogleGenerativeAI", lambda **kwargs: LLMFalso(interpretacao))
    monkeypatch.setattr(graph, "consultar_estoque", ferramenta)

    agente = graph.construir_agente(configuracao=configuracao_teste())
    resultado = agente.invoke({"solicitacao": "Cadastre mais 10 unidades do PRD-001."})

    assert "não pode cadastrar, alterar ou excluir" in resultado["resposta"]
    assert "Nenhuma alteração foi executada" in resultado["resposta"]
    assert ferramenta.chamadas == []


def test_consulta_clara_percorre_ferramenta_e_formata_dados(monkeypatch):
    interpretacao = InterpretacaoSolicitacao(acao="consultar", codigo="PRD-001")
    dados = {
        "codigo": "PRD-001",
        "nome": "Mouse sem fio",
        "categoria": "Periféricos",
        "quantidade_atual": 5,
        "estoque_minimo": 10,
        "unidade": "un",
    }
    resultado_ferramenta = ResultadoConsulta.model_validate(
        {"sucesso": True, "produtos": [dados]}
    ).model_dump_json(exclude_none=True)
    ferramenta = FerramentaFalsa(resultado_ferramenta)
    monkeypatch.setattr(graph, "ChatGoogleGenerativeAI", lambda **kwargs: LLMFalso(interpretacao))
    monkeypatch.setattr(graph, "consultar_estoque", ferramenta)

    agente = graph.construir_agente(configuracao=configuracao_teste())
    resultado = agente.invoke({"solicitacao": "Como está o PRD-001?"})

    assert ferramenta.chamadas == [
        {"codigo": "PRD-001", "nome": None, "categoria": None}
    ]
    assert "Mouse sem fio (PRD-001): baixo" in resultado["resposta"]
    assert "5 un disponíveis; nível mínimo: 10 un" in resultado["resposta"]
