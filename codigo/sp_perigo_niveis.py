"""Distribuição dos níveis de perigo de São Paulo por medida (base e só contra a pessoa).

Grava resultados/sp_perigo_niveis.txt; é a fonte da fração de pares sem ocorrência citada
no material suplementar (variante sem roubos).
"""
from pathlib import Path

import sp_familia as s

SAIDA = Path(__file__).resolve().parent.parent / "resultados" / "sp_perigo_niveis.txt"
linhas = []
for medida in ("violentos", "pessoa"):
    t = s.taxa(medida)
    dist = s.nivel(t).value_counts(normalize=True).sort_index().round(3).to_dict()
    linhas.append(f"{medida}: pares célula x turno {len(t)} | sem ocorrência {(t == 0).mean():.3f} | níveis {dist}")
SAIDA.write_text("\n".join(linhas) + "\n", encoding="utf8")
print("\n".join(linhas))
