"""Interface de terminal para demonstrar o agente acadêmico."""

from agente_estoque.config import carregar_configuracao
from agente_estoque.graph import construir_agente


def main() -> None:
    """Executa consultas em sequência até o usuário encerrar a demonstração."""
    configuracao = carregar_configuracao()
    agente = construir_agente(configuracao=configuracao)

    print("Agente de estoque pronto. Digite 'sair' para encerrar.")
    while True:
        try:
            solicitacao = input("\nVocê: ").strip()
        except EOFError:
            print("\nEncerrando a demonstração.")
            break

        if solicitacao.casefold() in {"sair", "exit", "quit"}:
            print("Encerrando a demonstração.")
            break
        if not solicitacao:
            continue

        # Cada invocação cria um estado novo: não há histórico oculto entre pedidos.
        resultado = agente.invoke({"solicitacao": solicitacao})
        print(f"Agente: {resultado['resposta']}")


if __name__ == "__main__":
    main()
