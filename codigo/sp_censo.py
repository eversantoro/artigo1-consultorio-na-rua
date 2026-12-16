"""Extrai do Censo da População em Situação de Rua de São Paulo (2021) quem estava na rua.

Entrada: dados_reais/censo_rua_sp_2021.xlsx (Prefeitura de São Paulo, SMADS).
Saída: dados_reais/censo_rua_sp_2021_rua.csv com latitude, longitude, criança junto e distrito.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "dados_reais" / "censo_rua_sp_2021.xlsx"
SAIDA = RAIZ / "dados_reais" / "censo_rua_sp_2021_rua.csv"


def ler_xlsx(caminho: Path) -> pd.DataFrame:
    z = zipfile.ZipFile(caminho)
    ns = "{%s}" % ET.parse(z.open("xl/workbook.xml")).getroot().tag.split("}")[0][1:]
    ss = ["".join(t.text or "" for t in si.iter(ns + "t"))
          for si in ET.parse(z.open("xl/sharedStrings.xml")).getroot().findall(ns + "si")]
    linhas = []
    for _, el in ET.iterparse(z.open("xl/worksheets/sheet1.xml")):
        if el.tag == ns + "row":
            d = {}
            for c in el.findall(ns + "c"):
                v = c.find(ns + "v")
                if v is not None and v.text is not None:
                    d[re.match(r"[A-Z]+", c.get("r")).group(0)] = ss[int(v.text)] if c.get("t") == "s" else v.text
            linhas.append(d)
            el.clear()
    return pd.DataFrame(linhas[1:]).rename(columns=linhas[0])


def main() -> None:
    df = ler_xlsx(ENTRADA)
    col = {c: c for c in df.columns}
    situacao = next(c for c in col if c.startswith("Situa"))
    crianca = next(c for c in col if c.startswith("Crian") and "acomp" in c)
    sozinha = next(c for c in col if c.startswith("Crian") and "Sozinha" in c)
    rua = df[df[situacao] == "Rua"].dropna(subset=["Latitude", "Longitude"]).copy()
    out = pd.DataFrame({
        "id": rua["ID"].astype(int),
        "latitude": rua["Latitude"].astype(float),
        "longitude": rua["Longitude"].astype(float),
        "crianca_junto": (rua[crianca] == "Sim") | (rua[sozinha] == "Sim"),
        "subprefeitura": rua["Subprefeitura"],
        "distrito": rua["Distrito"],
        "data": rua["Data"],
    })
    caixa = out["latitude"].between(-24.1, -23.2) & out["longitude"].between(-46.9, -46.2)
    out = out[caixa]
    out.to_csv(SAIDA, index=False)
    print(f"na rua com coordenada: {len(out)} | criança junto: {int(out['crianca_junto'].sum())} "
          f"({out['crianca_junto'].mean():.1%})")


if __name__ == "__main__":
    main()
