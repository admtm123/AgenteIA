"""Modelos para validar dados da API e saídas estruturadas do agente."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ProdutoEstoque(BaseModel):
    """Representação validada de um produto retornado pela API existente."""

    model_config = ConfigDict(strict=True, extra="forbid")

    codigo: str = Field(pattern=r"^PRD-[0-9]{3}$")
    nome: str = Field(min_length=1)
    categoria: str = Field(min_length=1)
    quantidade_atual: int = Field(ge=0)
    estoque_minimo: int = Field(ge=0)
    unidade: str = Field(min_length=1)


class ListaProdutosAPI(BaseModel):
    """Formato de resposta de `GET /produtos`."""

    model_config = ConfigDict(strict=True, extra="forbid")

    total: int = Field(ge=0)
    produtos: list[ProdutoEstoque]


class ResultadoConsulta(BaseModel):
    """Resultado normalizado da ferramenta de consulta HTTP."""

    model_config = ConfigDict(strict=True, extra="forbid")

    sucesso: bool
    produtos: list[ProdutoEstoque] = Field(default_factory=list)
    erro: str | None = None
    mensagem: str | None = None
    sugestoes: list[ProdutoEstoque] = Field(default_factory=list)


class InterpretacaoSolicitacao(BaseModel):
    """Decisão estruturada do LLM; não autoriza operações de escrita."""

    model_config = ConfigDict(extra="forbid")

    acao: Literal[
        "consultar",
        "esclarecer",
        "explicar_conceito",
        "fora_escopo",
        "entrada_invalida",
        "modificacao_nao_suportada",
    ]
    codigo: str | None = Field(
        default=None,
        description="Código PRD-XXX mencionado explicitamente pelo usuário.",
    )
    nome: str | None = Field(
        default=None,
        description="Nome do produto mencionado, sem inventar nomes.",
    )
    categoria: str | None = Field(
        default=None,
        description="Categoria mencionada explicitamente pelo usuário.",
    )
    mensagem: str | None = Field(
        default=None,
        description=(
            "Pergunta breve para esclarecer uma consulta ambígua ou resposta conceitual "
            "geral que não dependa de consultar dados atuais."
        ),
    )
