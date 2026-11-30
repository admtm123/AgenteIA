"""Classificação determinística e apresentação dos dados consultados."""

from agente_estoque.schemas import ProdutoEstoque, ResultadoConsulta


def classificar_estoque(produto: ProdutoEstoque) -> str:
    """Classifica o estoque usando exclusivamente quantidade e nível mínimo.

    Estoque zero é esgotado; abaixo do mínimo é baixo; igual ao mínimo está
    exatamente no limite; acima do mínimo é considerado disponível.
    """
    quantidade = produto.quantidade_atual
    minimo = produto.estoque_minimo

    if quantidade == 0:
        return "esgotado"
    if quantidade < minimo:
        return "baixo"
    if quantidade == minimo:
        return "no limite mínimo"
    return "disponível"


def formatar_resposta(resultado: ResultadoConsulta) -> str:
    """Gera uma resposta verificável sem pedir ao LLM que invente dados."""
    if not resultado.sucesso:
        if resultado.erro == "produto_ambiguo":
            opcoes = "; ".join(
                f"{produto.nome} ({produto.codigo})" for produto in resultado.sugestoes
            )
            return f"{resultado.mensagem} Opções: {opcoes}."
        return resultado.mensagem or "Não foi possível concluir a consulta ao estoque."

    if not resultado.produtos:
        return "A consulta à API foi concluída, mas não encontrei produtos correspondentes."

    total = len(resultado.produtos)
    abertura = (
        "Consultei a API e encontrei este produto:"
        if total == 1
        else f"Consultei a API e encontrei {total} produtos:"
    )
    linhas = [abertura]

    for produto in resultado.produtos:
        situacao = classificar_estoque(produto)
        linhas.append(
            f"- {produto.nome} ({produto.codigo}): {situacao}; "
            f"{produto.quantidade_atual} {produto.unidade} disponíveis; "
            f"nível mínimo: {produto.estoque_minimo} {produto.unidade}."
        )
    return "\n".join(linhas)
