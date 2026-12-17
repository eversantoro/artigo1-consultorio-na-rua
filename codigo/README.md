# Código do manuscrito

Reproduz todos os números, tabelas e figuras do manuscrito e aplica o método a uma base municipal.

## Requisitos

Python 3.11 ou superior e os pacotes de `requirements.txt`.

```
pip install -r requirements.txt
```

## Reprodução

```
mkdir ../resultados
python sp_censo.py               # censo de rua de São Paulo (2021) -> dados_reais/censo_rua_sp_2021_rua.csv
python sp_ocorrencias.py 2022    # ocorrências da capital (SSP) -> dados_reais/ssp/ocorrencias_capital_2022.csv
python experimentos.py           # famílias sintéticas (focos fixos e três com gamma) -> ../resultados/
python rodada4.py                # arrependimento do plano (100 pesos) e certificação MILP x exato
python experimentos.py 30 sp     # família São Paulo -> ../resultados/parcial_sp/
python rodada4.py 30 sp
python mesclar_sp.py             # junta os resultados de São Paulo aos CSVs de ../resultados/
python sp_robustez.py            # variantes de São Paulo
python sensibilidade.py          # banda do núcleo e lado do microterritório
python numeros.py                # números do texto e das Tabelas S2 e S3 -> ../resultados/numeros.txt
python fig_valor_cobertura.py    # Figura 1
python sup_sp_tabela.py          # tabela das variantes de São Paulo
python fig_mapa_sp.py            # Figura 2 (territórios de São Paulo)

# reanálises de 19/11/2026 (cada família pode rodar em paralelo: FAMILIAS=sad python reanalise.py)
python reanalise.py              # certificação completa, limite de duplas (E=1 e 3), retorno saturante
python reanalise_cruzada.py      # plano do artigo avaliado pelo retorno saturante (exige FAMILIAS=...)
python resumo_reanalise.py       # -> ../resultados/reanalise_numeros.txt
```

`resultados/solver.csv` é o registro de todas as resoluções (status, tempo, variáveis, restrições).

## Aplicação a dados municipais

```
python aplicar.py registros.csv --dias 20 --equipes 2 --piso 1 [--reforco] --saida saida_aplicacao
```

O CSV precisa das colunas `turno` (MANHA, TARDE, NOITE), `longitude`, `latitude` (WGS 84),
`nivel_vulnerabilidade` e `nivel_periculosidade` (1 a 5, conforme o Apêndice A do manuscrito).
Saídas: `zonas.csv` (macrozonas e aceitabilidade de primeira posição por agregação), `plano.csv`
(visitas por microterritório e turno) e `metricas.csv`. Se o piso for inviável, o programa informa
`B_min` e resolve sem piso.

Proteção de dados: as coordenadas são usadas só localmente. Antes de publicar ou compartilhar
`plano.csv`, suprima microterritórios com menos de cinco registros (coluna `n`).

## Arquivos

| Arquivo | Conteúdo |
| --- | --- |
| `gerador.py` | Família de focos fixos (`sad` no código) e `gerar_estrutural(seed, gamma)`, com locais aleatórios e correlação `gamma` entre concentração e perigo. |
| `modelo.py` | Critérios (EPSG:31982, densidade absoluta normalizada entre turnos), macrozonas, aceitabilidade (média, soma, rendimento), microterritórios, modelo inteiro (SciPy/HiGHS), regras de envio e métricas. |
| `experimentos.py` | Todas as instâncias, planos, pisos de equidade, sensibilidade a `p*` e ao número de equipes, aceitabilidade do plano. |
| `sensibilidade.py` | Banda do núcleo e lado do microterritório. |
| `resumir.py` | Tabelas agregadas e comparações pareadas. |
| `figuras.py` | Mapa das zonas e triângulo de pesos (material suplementar). |
| `fig_valor_cobertura.py` | Figura 1 do artigo. |
| `rodada4.py` | Arrependimento do plano e certificação do algoritmo exato contra o MILP. |
| `reanalise.py`, `reanalise_cruzada.py`, `resumo_reanalise.py` | Certificação exato x MILP em todas as instâncias, limite de duplas H·⌊E/κ⌋ e retorno saturante. |
| `fig_mapa_sp.py` | Figura 2: células de São Paulo acima do limiar de perigo. |
| `numeros.py` | Gera `resultados/numeros.txt`, com todos os números citados no texto. |
| `sp_censo.py`, `sp_ocorrencias.py`, `sp_familia.py`, `mesclar_sp.py`, `sp_robustez.py`, `sup_sp_tabela.py` | Família de São Paulo: extração das bases públicas, territórios, resultados e variantes. |
| `aplicar.py` | Ferramenta de aplicação a um CSV municipal. |
| `bib_*.py`, `zotero_*.py` | Montagem da bibliografia e conferência no Zotero (uso único; não fazem parte da reprodução). |
