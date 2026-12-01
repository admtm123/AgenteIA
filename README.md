# Agente acadêmico de consulta de estoque

## Problema e objetivo

Em uma consulta de estoque, é importante identificar a quantidade disponível e
compará-la com o nível mínimo cadastrado. Este projeto acadêmico demonstra um
agente que recebe perguntas em linguagem natural, consulta a API simulada de
estoque quando necessário e responde com uma situação verificável, sem inventar
dados nem realizar operações de escrita.

O objetivo é apresentar, de forma simples e reproduzível, como um LLM pode
interpretar uma solicitação enquanto o LangGraph mantém o controle do fluxo e
uma ferramenta Python busca os dados reais da API.

O agente é somente de leitura: ele não chama `POST /produtos` nem altera arquivos
ou dados da API.

## Tecnologias

- Python 3.10 ou superior.
- LangGraph para estado, nós e transições condicionais.
- LangChain e `langchain-google-genai` para integração com o Gemini pela Gemini
  Developer API (modelo padrão: `gemini-4-hydrogen`).
- Pydantic para validar a decisão estruturada do LLM e os dados recebidos.
- Requests para chamadas HTTP `GET` à API de estoque.
- `python-dotenv` para carregar configurações locais sem incluir chaves no código.
- Pytest para os testes automatizados.
- A API de estoque existente, construída separadamente com FastAPI.

## Confiabilidade, segurança e supervisão

- Solicitações vazias são rejeitadas e entradas acima de 1.000 caracteres não
  chegam ao LLM.
- Os filtros da ferramenta são validados antes do HTTP; as respostas da API são
  validadas com Pydantic. Timeout, indisponibilidade, produto inexistente,
  resposta inválida e busca ambígua têm resultados controlados.
- O grafo é acíclico: uma interpretação, no máximo uma consulta `GET` e uma
  resposta. Não há ferramenta `POST`, `PUT`, `PATCH` ou `DELETE`.
- Pedidos para cadastrar, alterar, excluir ou comprar são recusados; nenhuma
  confirmação textual pode habilitar operações que não estão implementadas.
  Se uma ação de escrita for adicionada no futuro, deve ser demonstrada em
  simulação ou passar por um passo explícito de confirmação humana antes da
  execução.
- A chave do Google AI Studio é carregada de `src/.env`, que não deve ser compartilhado ou
  versionado. Mensagens são enviadas ao provedor do LLM configurado; não inclua
  credenciais ou outros dados sensíveis nas solicitações.

## Estrutura

```text
AgenteIA/
├── README.md                      # Visão geral e execução dos projetos
├── api/
│   └── api-estoque/               # API FastAPI simulada, integrada ao agente
│       ├── app/                   # Rotas, modelos e serviços da API
│       ├── data/                  # Dados JSON dos produtos
│       ├── scripts/               # Utilitários da API
│       ├── tests/                 # Testes da API
│       ├── requirements.txt       # Dependências próprias da API
│       └── README.md              # Documentação específica da API
└── agente-ia/
    ├── .venv/                     # Ambiente virtual próprio do agente
    └── src/
        ├── .env                   # Configurações locais; não versionar
        ├── .env.example           # Modelo sem credenciais
        ├── requirements.txt       # Dependências próprias do agente
        ├── README.md              # Documentação detalhada do agente
        ├── agente_estoque/
        │   ├── config.py          # Configuração e validação do ambiente
        │   ├── formatting.py      # Classificação e respostas baseadas nos dados
        │   ├── graph.py           # Estado, nós e transições do LangGraph
        │   ├── main.py            # Interface de terminal
        │   ├── schemas.py         # Contratos validados com Pydantic
        │   └── tools.py           # Ferramenta HTTP de consulta
        └── tests/
            ├── test_config.py     # Configuração do Gemini e da chave Google
            ├── test_graph.py      # Testes de roteamento e bloqueio
            ├── test_tools.py      # Testes da ferramenta sem API ativa
            └── test_scenarios.py  # Evidências dos três cenários mínimos
```

## Arquitetura e fluxo do agente

O LangGraph controla a execução do início ao fim. O LLM interpreta o pedido e
produz uma decisão estruturada; uma aresta condicional do grafo escolhe entre
invocar a ferramenta integrada à API ou responder sem consulta.

```mermaid
flowchart TD
    A[Solicitação] --> B[Nó interpretar]
    B --> C[LLM: decisão estruturada]
    C --> D{Decisão condicional no LangGraph}
    D -->|Consultar estoque| E[Nó consultar]
    E --> F[Ferramenta consultar_estoque]
    F -->|GET somente leitura| G[API de estoque]
    G --> H[Validar resposta da API]
    H --> I[Classificar e formatar resposta]
    I --> J[Fim]
    D -->|Conceito, esclarecimento, entrada inválida ou bloqueio| K[Resposta sem consulta]
    K --> J
```

| Componente | Responsabilidade |
|---|---|
| `EstadoAgente` em `agente_estoque/graph.py` | Transporta solicitação, interpretação, resultado da ferramenta e resposta entre nós. |
| Nó `interpretar` | Envia a solicitação limitada ao LLM e valida a decisão estruturada. |
| Aresta condicional | Direciona somente a ação `consultar` ao nó da ferramenta; os demais caminhos terminam sem chamada HTTP. |
| Nó `consultar` e `consultar_estoque` em `agente_estoque/tools.py` | Fazem a integração de leitura com `GET /produtos/{codigo}` ou `GET /produtos`, validam filtros e tratam falhas. |
| Nó `responder_com_consulta` | Valida o resultado da ferramenta e formata os fatos retornados pela API. |
| Nó `responder_sem_consulta` | Responde conceitos gerais, pede esclarecimento ou informa bloqueio sem consultar a API. |

O grafo é acíclico: cada solicitação tem uma interpretação, no máximo uma
consulta HTTP e um encerramento. A classificação dos produtos não é delegada ao
LLM:

| Regra aplicada aos dados da API | Situação apresentada |
|---|---|
| Quantidade atual igual a zero | Esgotado |
| Quantidade atual abaixo do mínimo | Baixo |
| Quantidade atual igual ao mínimo | No limite mínimo |
| Quantidade atual acima do mínimo | Disponível |

O LLM só interpreta a intenção e extrai filtros. Os nomes, códigos, quantidades,
limites e a situação apresentada vêm da API e de regras explícitas em Python.

## Preparação no Windows

Execute os comandos na raiz do repositório, que contém as pastas `api` e
`agente-ia`. Se o executável `python` não estiver no `PATH`, substitua `python`
pelo caminho completo do interpretador selecionado no VS Code.

O agente e a API são projetos separados e usam ambientes virtuais independentes.

### API de estoque

Consulte o [README da API de Estoque](api/api-estoque/README.md) para detalhes
dos endpoints, dados, testes e demais instruções específicas.

```powershell
cd .\api\api-estoque
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\requirements.txt
```

### Agente de IA

```powershell
cd .\agente-ia
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\src\requirements.txt
Copy-Item .\src\.env.example .\src\.env
```

Abra `agente-ia/src/.env` e preencha `GOOGLE_API_KEY` com uma chave do Google AI
Studio. O código seleciona a Gemini Developer API (`vertexai=False`); não é
necessário configurar credenciais do Google Cloud/Vertex AI.
Você pode criar uma chave no [Google AI Studio](https://aistudio.google.com/apikey).
Nunca salve uma chave real no código, no `.env.example` ou em um commit. Se uma
chave foi exposta, revogue-a no provedor e use uma nova.

## Executar

Inicie a API em um terminal separado, sem modificar o projeto dela:

```powershell
cd .\api\api-estoque
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

No outro terminal, na raiz do repositório:

```powershell
cd .\agente-ia
.\.venv\Scripts\Activate.ps1
cd .\src
python -m agente_estoque.main
```

Exemplos de solicitações:

- `Como está o estoque do PRD-001?`
- `Consulte o Mouse sem fio.`
- `Liste os produtos da categoria Papelaria.`
- `Faça um resumo do estoque.`

Digite `sair` para terminar. O endereço da API pode ser alterado em
`API_ESTOQUE_URL`, e o modelo Gemini em `GOOGLE_MODEL`.

## Testes

Com o ambiente virtual do agente ativado:

```powershell
cd .\agente-ia\src
python -m pytest -q
```

Os testes simulam o LLM e respostas HTTP; cobrem validação de entrada, bloqueio
de pedidos de alteração, roteamento, consulta por código, falhas previsíveis da
API, nomes ambíguos e os limites da classificação. Eles não exigem chave Google
nem API em execução.

### Cenários mínimos documentados

Reproduza apenas os três cenários obrigatórios com:

```powershell
python -m pytest -v tests\test_scenarios.py
```

O script executa o grafo LangGraph e a ferramenta HTTP real do projeto. Para
manter os resultados determinísticos, substitui a resposta do LLM e simula as
respostas HTTP da API; assim, não exige chave Google nem API em execução.

| Cenário e entrada | Resultado esperado | Resultado observado na execução | Evidência |
|---|---|---|---|
| Análise: `Como está o estoque do PRD-001?` A resposta simulada da API contém quantidade `5` e mínimo `10`. | Uma chamada `GET /produtos/PRD-001`; informar `5 un`, mínimo `10 un` e situação `baixo`. | `Consultei a API e encontrei este produto: Mouse sem fio (PRD-001): baixo; 5 un disponíveis; nível mínimo: 10 un.` | `tests/test_scenarios.py::test_cenario_1_analisa_estoque_de_produto_existente` |
| Inexistente: `Consulte o produto PRD-999.` A API simulada retorna HTTP 404. | Informar que o código não foi encontrado, sem criar dados para ele. | `Não encontrei produto cadastrado com o código PRD-999.` | `tests/test_scenarios.py::test_cenario_2_trata_codigo_de_produto_inexistente` |
| Conceitual: `O que significa estoque mínimo?` | Explicar o conceito sem consultar a API. | `Estoque mínimo é o limite usado como alerta para reposição. Ao atingir ou ficar abaixo dele, o estoque precisa de atenção.` | `tests/test_scenarios.py::test_cenario_3_responde_conceito_sem_consultar_api` |

O resultado `PASSED` no pytest, junto às asserções de resposta e chamadas HTTP,
é a evidência reproduzível de cada cenário. A simulação valida o fluxo e o
contrato da ferramenta; para demonstração com a API em execução, use as
instruções da seção **Executar**.

## Limitações

- É um protótipo acadêmico local, não uma aplicação de produção. A API usa dados
  simulados e não oferece autenticação.
- O agente consulta apenas dados que a API retorna e não tem memória persistente
  entre solicitações. A qualidade da interpretação depende do LLM e da clareza
  do pedido; em caso de ambiguidade, ele deve pedir esclarecimento.
- A suíte automatizada substitui o LLM e o transporte HTTP por respostas
  controladas. Ela verifica a integração do grafo e da ferramenta, mas não
  substitui um teste manual com a API e o provedor do LLM em execução.
- Consultas reais dependem da disponibilidade da API, da conexão à Gemini
  Developer API e de uma chave válida; podem consumir a cota associada à chave.

## Vídeo demonstrativo

https://drive.google.com/drive/folders/1GfwPg-JLvDHV4Z50a9_PEV-LNDv0m9Ej?usp=sharing
