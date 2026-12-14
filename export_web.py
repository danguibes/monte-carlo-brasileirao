"""Gera web/brasileirao.html: pagina unica, autocontida, que roda o Monte Carlo
no navegador a partir das distribuicoes de placar exportadas daqui.

O ajuste Dixon-Coles continua sendo feito em Python (scipy); o que vai para a
pagina e a distribuicao conjunta de placares ja pronta de cada jogo restante.
Assim o condicional vira clique, sem servidor e sem reajustar nada.
"""
import json
import os
from datetime import datetime, timezone, timedelta
import sys
import numpy as np
import pandas as pd
from model import DixonColes, MAXG, indices
from fetch_globo import NOMES as _NOMES
from run import load, fit_model

GMAX = 8  # teto de gols exportado; a cauda acima disso e desprezivel

# Nome curto por time, para a margem do grafico no celular. Deriva do mapa do
# ge.globo, que ja usa nomes curtos; os que faltam vao a mao.
CURTO = {v: k for k, v in _NOMES.items()}
CURTO.update({"Red Bull Bragantino": "Bragantino", "Vasco da Gama": "Vasco",
              "Athletico Paranaense": "Athletico-PR", "Atlético Mineiro": "Atlético-MG"})


def main():
    matches, st = load()
    dc, _ = fit_model(matches, None)
    rem = matches[~matches.played].copy()
    if "data" in rem.columns:
        # ordem cronologica; adiados (sem data) caem no fim
        rem = (rem.assign(_o=rem.data.fillna("9999"))
                  .sort_values(["_o", "home"]).drop(columns="_o"))
    rem = rem.reset_index(drop=True)
    hi = indices(rem.home, dc.idx)
    ai = indices(rem.away, dc.idx)

    grid = dc.score_grid(hi, ai)[:, :GMAX + 1, :GMAX + 1]
    grid = grid / grid.sum(axis=(1, 2), keepdims=True)

    base = st.set_index("team").loc[dc.teams]
    payload = {
        "teams": dc.teams,
        # nomes curtos: no celular nao cabe "Athletico Paranaense" na margem
        # do grafico, e sem margem as curvas nao podem se sobrepor
        "short": [CURTO.get(t, t) for t in dc.teams],
        "gmax": GMAX,
        "homeAdv": round(float(np.exp(dc.home_adv)), 3),
        "homeAdvLog": round(float(dc.home_adv), 4),
        "rho": round(float(dc.rho), 3),
        "base": {
            "pts": base.pts.astype(int).tolist(),
            "v": base.v.astype(int).tolist(),
            "gp": base.gp.astype(int).tolist(),
            "gc": base.gc.astype(int).tolist(),
            "j": base.j.astype(int).tolist(),
        },
        "strength": {
            "attack": [round(float(x), 3) for x in dc.attack[dc.teams]],
            "defence": [round(float(x), 3) for x in dc.defence[dc.teams]],
        },
        "fixtures": [
            {"h": int(h), "a": int(a),
             "d": (rem.data.iloc[m] if pd.notna(rem.data.iloc[m]) else None)
                  if "data" in rem.columns else None,
             "r": int(rem.rodada.iloc[m]) if "rodada" in rem.columns else None,
             "viv": bool(rem.em_andamento.iloc[m]) if "em_andamento" in rem.columns else False,
             "p": [round(float(x), 6) for x in grid[m].ravel()]}
            for m, (h, a) in enumerate(zip(hi, ai))
        ],
        "played": int(matches.played.sum()),
        # Idade do dado, visivel no topo. Sem isso, tolerar falha de fonte
        # trocaria uma falha barulhenta por uma silenciosa.
        "ultimoJogo": (str(matches[matches.played].data.max())[:10]
                       if "data" in matches.columns else None),
        "geradoEm": datetime.now(timezone.utc).astimezone(
            timezone(timedelta(hours=-3))).strftime("%d/%m %H:%M"),
        # Jogos rolando agora: NAO entram no ajuste nem na tabela, porque o
        # placar deles e parcial. Precisam estar visiveis, senao a correcao
        # vira omissao silenciosa.
        "emAndamento": int(matches.em_andamento.sum())
                       if "em_andamento" in matches.columns else 0,
    }

    # Sorteios de parametro do bootstrap, se existirem. Sao eles que permitem a
    # pagina embutir o erro de estimacao das forcas em vez de tratar ataque e
    # defesa como se fossem conhecidos exatamente.
    if os.path.exists("data/draws.json"):
        d = json.load(open("data/draws.json", encoding="utf-8"))
        if d["teams"] != dc.teams:
            sys.exit("data/draws.json e de outro conjunto de times; "
                     "rode bootstrap.py de novo")
        payload["draws"] = d["draws"]
        att = np.array([x["att"] for x in d["draws"]])
        payload["erro_ataque"] = float(att.std(0).mean())
        print(f"  + {len(d['draws'])} sorteios de parametro (erro de estimacao)")
    else:
        print("  (sem data/draws.json: a pagina sai sem erro de estimacao; "
              "rode bootstrap.py)")

    tpl = open("web/template.html", encoding="utf-8").read()
    html = tpl.replace("/*__DADOS__*/null",
                       json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    # dois nomes, mesmo conteudo: index.html e o que o GitHub Pages serve na
    # raiz; brasileirao.html e o que faz sentido receber por WhatsApp.
    open("web/brasileirao.html", "w", encoding="utf-8").write(html)
    open("web/index.html", "w", encoding="utf-8").write(html)
    kb = len(html) / 1024
    print(f"web/index.html + brasileirao.html  {kb:.0f} KB  "
          f"({len(payload['fixtures'])} jogos restantes, grade {GMAX+1}x{GMAX+1})")

    glossario(dc, matches, rem, grid, payload)

    # controle: a grade truncada ainda soma 1 e preserva o 1X2 do modelo cheio?
    #
    # Sem jogo restante nao ha grade para conferir, e `.max()` de um array
    # vazio levanta ValueError. O controle NAO desaparece calado — some um
    # controle em silencio e ninguem nota que parou de conferir.
    if len(hi):
        full = dc.probs_1x2(hi, ai)
        g = np.arange(GMAX + 1)
        GH, GA = np.meshgrid(g, g, indexing="ij")
        trunc = np.stack([grid[:, GH > GA].sum(1), grid[:, GH == GA].sum(1),
                          grid[:, GH < GA].sum(1)], 1)
        print(f"erro maximo do truncamento em 1X2: {np.abs(full - trunc).max()*100:.4f} p.p.")
    else:
        print("controle do truncamento: temporada encerrada, nao ha jogo a conferir")


def glossario(dc, matches, rem, grid, payload):
    """O glossario e GERADO, nao escrito a mao: os numeros dele sao os da
    rodada. Texto fixo com numero velho e pior que numero nenhum."""
    p = matches[matches.played]
    gh = p.home_goals.to_numpy(int)
    ga = p.away_goals.to_numpy(int)
    # SOBRE QUAIS JOGOS O VERBETE FALA.
    #
    # Ele nasceu falando dos jogos que faltam, e com a temporada encerrada nao
    # ha nenhum: `grid.reshape(0, -1)` nem chega a rodar, porque numpy nao
    # infere o -1 de um array de tamanho zero. Foi o segundo defeito do fim de
    # temporada, logo atras do IndexError do mapeamento.
    #
    # Apagar o verbete seria perder a licao, que continua inteira: a moda de
    # uma grade de 81 placares engana do mesmo jeito. Entao ele passa a falar
    # dos jogos DA TEMPORADA — e o texto diz isso, em vez de manter a palavra
    # "faltam" sobre um numero que mudou de significado.
    if len(rem):
        hi = indices(rem.home, dc.idx)
        ai = indices(rem.away, dc.idx)
        quais = "que faltam"
    else:
        hi = indices(p.home, dc.idx)
        ai = indices(p.away, dc.idx)
        grid = dc.score_grid(hi, ai)
        quais = "da temporada"
    p1x2 = dc.probs_1x2(hi, ai)

    subs = {
        "__JOGOS__": f"{len(p)}",
        "__CASA__": f"{np.exp(dc.home_adv):.3f}".replace(".", ","),
        "__RHO__": f"{dc.rho:+.3f}".replace(".", ","),
        "__RHOPCT__": f"{-dc.rho*100:.1f}".replace(".", ","),
        "__PCTM__": f"{(gh > ga).mean()*100:.0f}",
        "__PCTE__": f"{(gh == ga).mean()*100:.0f}",
        "__PCTV__": f"{(gh < ga).mean()*100:.0f}",
        "__NDRAWS__": f"{len(payload.get('draws', []))}",
        "__ERROPCT__": f"{(np.exp(payload.get('erro_ataque', 0)) - 1)*100:.0f}",
        "__PEMP__": f"{p1x2[:,1].mean()*100:.1f}".replace(".", ","),
        "__PMAND__": f"{p1x2[:,0].mean()*100:.1f}".replace(".", ","),
        "__NEMP__": f"{int((p1x2.argmax(1) == 1).sum())}",
        "__NREM__": f"{len(hi)}",
        "__QUAISJOGOS__": quais,
    }

    # moda dos placares: gerada, nao chutada
    flat = grid.reshape(len(hi), -1)
    pmod = float(flat.max(1).mean()) * 100
    subs["__PMODAL__"] = f"{pmod:.0f}"
    subs["__PMODAL_ERRA__"] = f"{100 - pmod:.0f}"

    # numeros da validacao fora da amostra
    val = {}
    if os.path.exists("out/validacao.json"):
        val = json.load(open("out/validacao.json", encoding="utf-8"))
    subs["__NATS_DC__"] = f"{val.get('dixon_coles', 0):.4f}".replace(".", ",")
    subs["__NATS_LIGA__"] = f"{val.get('base_liga', 0):.4f}".replace(".", ",")
    subs["__NATS_GANHO__"] = f"{val.get('ganho', 0):.4f}".replace(".", ",")
    subs["__NATS_T__"] = f"{val.get('t', 0):.2f}".replace(".", ",")
    # O veredito tambem e gerado: com dado novo o sinal do ganho muda, e uma
    # frase fixa dizendo "positivo mas nao significante" vira mentira.
    g, tt = val.get("ganho", 0), abs(val.get("t", 0))
    if tt >= 2:
        subs["__NATS_VEREDITO__"] = ("ganho pequeno mas estatisticamente distinguivel"
                                     if g > 0 else "PIOR que o baseline, e distinguivel")
    elif g > 0:
        subs["__NATS_VEREDITO__"] = "positivo, mas indistinguivel de ruido"
    else:
        subs["__NATS_VEREDITO__"] = ("empatado com o baseline: nesta rodada o modelo "
                                     "ficou de fato um fio atras")
    if not val:
        sys.exit("out/validacao.json ausente: rode validate.py antes de "
                 "gerar o glossario, senao ele sai com nats zerado")
    html = open("web/glossario_template.html", encoding="utf-8").read()
    for k, v in subs.items():
        html = html.replace(k, v)
    faltou = [k for k in subs if k in html]
    if faltou:
        sys.exit(f"placeholder nao substituido no glossario: {faltou}")
    open("web/glossario.html", "w", encoding="utf-8").write(html)
    print(f"  + web/glossario.html ({len(html)//1024} KB)")


if __name__ == "__main__":
    main()
