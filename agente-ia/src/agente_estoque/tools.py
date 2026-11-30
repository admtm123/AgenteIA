"""Ferramenta de consulta somente leitura para a API simulada de estoque."""

import json
import os
import re
import unicodedata
from typing import Any

import requests
from langchain_core.tools import tool
from pydantic import ValidationError

from agente_estoque.schemas import ListaProdutosAPI, ProdutoEstoque, ResultadoConsulta

PADRAO_CODIGO = re.compile(r"^PRD-[0-9]{3}$")
URL_PADRAO_API = "http://127.0.0.1:8000"
TIMEOUT_PADRAO_SEGUNDOS = 5.0


def _resposta(
    *,
    sucesso: bool,
    produtos: list[ProdutoEstoque] | None = None,
    erro: str | None = None,
    mensagem: str | None = None,
    sugestoes: list[ProdutoEstoque] | None = None,
) -> str:
    """Serializa uma resposta tipada para que o nó do grafo possa validá-la."""
    resultado = ResultadoConsulta(
        sucesso=sucesso,
        produtos=produtos or [],
        erro=erro,
        mensagem=mensagem,
        sugestoes=sugestoes or [],
    )
    return resultado.model_dump_json(exclude_none=True)


def _normalizar_texto(valor: str) -> str:
    """Compara nomes ignorando caixa e acentos, sem alterar os dados originais."""
    sem_acentos = unicodedata.normalize("NFKD", valor.casefold())
    return "".join(caractere for caractere in sem_acentos if not unicodedata.combining(caractere))


def _timeout_configurado() -> float:
    """Lê o timeout usado na chamada HTTP e rejeita valores inválidos."""
    valor = os.getenv("API_TIMEOUT_SECONDS", str(TIMEOUT_PADRAO_SEGUNDOS))
    try:
        timeout = float(valor)
    except ValueError as erro:
        raise ValueError("API_TIMEOUT_SECONDS deve ser um número positivo.") from erro
    if timeout <= 0:
        raise ValueError("API_TIMEOUT_SECONDS deve ser um número positivo.")
    return timeout


def _selecionar_por_nome(
    produtos: list[ProdutoEstoque],
    nome: str,
) -> tuple[list[ProdutoEstoque], list[ProdutoEstoque]]:
    """Retorna resultados exatos ou parciais, permitindo detectar ambiguidade."""
    consulta = _normalizar_texto(nome)
    exatos = [produto for produto in produtos if _normalizar_texto(produto.nome) == consulta]
    if exatos:
        return exatos, []

    parciais = [produto for produto in produtos if consulta in _normalizar_texto(produto.nome)]
    return parciais, parciais


@tool
def consultar_estoque(
    codigo: str | None = None,
    nome: str | None = None,
    categoria: str | None = None,
) -> str:
    """Consulta produtos na API de estoque, sem cadastrar ou alterar dados.

    Informe `codigo` para consultar um produto PRD-XXX. Use `nome` para localizar
    um produto pelo nome; o filtro `categoria` pode ser combinado com `nome`.
    Sem filtros, lista todos os produtos; apenas `categoria` lista essa categoria.
    O retorno é um JSON com sucesso, produtos ou um erro previsível da consulta.
    """
    codigo = codigo.strip() if codigo else None
    nome = nome.strip() if nome else None
    categoria = categoria.strip() if categoria else None

    # Um código identifica um único filtro. Nome e categoria podem ser combinados
    # para restringir uma busca sem precisar baixar produtos de outras categorias.
    if codigo and (nome or categoria):
        return _resposta(
            sucesso=False,
            erro="parametro_invalido",
            mensagem="Informe o código sozinho ou use nome e categoria como filtros.",
        )
    if codigo and not PADRAO_CODIGO.fullmatch(codigo):
        return _resposta(
            sucesso=False,
            erro="parametro_invalido",
            mensagem="Código inválido. Use o formato PRD-XXX, por exemplo PRD-001.",
        )
    if nome == "" or categoria == "":
        return _resposta(
            sucesso=False,
            erro="parametro_invalido",
            mensagem="Nome e categoria, quando informados, não podem ficar vazios.",
        )

    url_base = os.getenv("API_ESTOQUE_URL", URL_PADRAO_API).strip().rstrip("/")
    if not url_base:
        return _resposta(
            sucesso=False,
            erro="configuracao_invalida",
            mensagem="API_ESTOQUE_URL não pode ficar vazia.",
        )
    try:
        timeout = _timeout_configurado()
    except ValueError as erro:
        return _resposta(
            sucesso=False,
            erro="configuracao_invalida",
            mensagem=str(erro),
        )

    try:
        if codigo:
            resposta_http = requests.get(
                f"{url_base}/produtos/{codigo}",
                timeout=timeout,
            )
            if resposta_http.status_code == 404:
                return _resposta(
                    sucesso=False,
                    erro="produto_nao_encontrado",
                    mensagem=f"Não encontrei produto cadastrado com o código {codigo}.",
                )
            if resposta_http.status_code == 503:
                return _resposta(
                    sucesso=False,
                    erro="api_indisponivel",
                    mensagem="A API de estoque informou que o serviço está temporariamente indisponível.",
                )
            resposta_http.raise_for_status()
            produto = ProdutoEstoque.model_validate(resposta_http.json())
            return _resposta(sucesso=True, produtos=[produto])

        parametros = {"categoria": categoria} if categoria else None
        resposta_http = requests.get(
            f"{url_base}/produtos",
            params=parametros,
            timeout=timeout,
        )
        resposta_http.raise_for_status()
        lista = ListaProdutosAPI.model_validate(resposta_http.json())
        if lista.total != len(lista.produtos):
            return _resposta(
                sucesso=False,
                erro="resposta_api_invalida",
                mensagem="A API informou um total de produtos inconsistente com a lista retornada.",
            )
        produtos = lista.produtos

    except requests.Timeout:
        return _resposta(
            sucesso=False,
            erro="api_timeout",
            mensagem="A API de estoque não respondeu dentro do tempo limite.",
        )
    except requests.ConnectionError:
        return _resposta(
            sucesso=False,
            erro="api_indisponivel",
            mensagem="Não foi possível conectar à API de estoque. Confirme se ela está em execução.",
        )
    except requests.RequestException as erro:
        status = erro.response.status_code if erro.response is not None else "desconhecido"
        return _resposta(
            sucesso=False,
            erro="falha_http",
            mensagem=f"A API de estoque retornou uma falha HTTP ({status}).",
        )
    except (ValueError, ValidationError):
        return _resposta(
            sucesso=False,
            erro="resposta_api_invalida",
            mensagem="A resposta da API não contém os dados de produto esperados.",
        )

    if nome:
        correspondencias, sugestoes = _selecionar_por_nome(produtos, nome)
        if not correspondencias:
            return _resposta(
                sucesso=False,
                erro="produto_nao_encontrado",
                mensagem=f"Não encontrei produto com nome correspondente a “{nome}”.",
            )
        if len(correspondencias) > 1:
            return _resposta(
                sucesso=False,
                erro="produto_ambiguo",
                mensagem="Encontrei mais de um produto compatível. Informe um código ou nome mais específico.",
                sugestoes=sugestoes,
            )
        produtos = correspondencias

    return _resposta(sucesso=True, produtos=produtos)
