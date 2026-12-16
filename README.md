# Código e resultados agregados do artigo

Código e resultados que sustentam o artigo sobre alocação de turnos de equipes do Consultório na Rua
(cobertura, equidade e segurança), submetido à *Socio-Economic Planning Sciences*.

- `codigo/`: gerador das instâncias, modelo de alocação, regras de envio, análises e figuras. Instruções de reprodução em `codigo/README.md`.
- `resultados/`: saídas agregadas por instância e por família, registros do solver e números citados no texto (`numeros.txt`).

## Dados

Este depósito não contém as bases brutas. As bases de São Paulo são públicas e devem ser obtidas nas fontes
oficiais e colocadas em `dados_reais/`, como indicado em `codigo/README.md`:

- Censo da População em Situação de Rua de São Paulo (2021), Prefeitura de São Paulo (SMADS).
- Boletins de ocorrência da Secretaria da Segurança Pública de São Paulo (SSP-SP), 2022.

As saídas de São Paulo são agregadas por célula de 500 m e turno. Células com menos de cinco registros
não são divulgadas. Por isso, o arquivo de pares de célula da família de São Paulo não está neste depósito.

## Licença

Código sob licença MIT (ver `LICENSE`). Resultados agregados sob CC BY 4.0.
