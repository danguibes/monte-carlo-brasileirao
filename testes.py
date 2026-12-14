"""Invariantes que ja quebraram uma vez. Rodam antes de tudo em atualizar.py.

Nao e suite de testes: e a lista curta dos erros que passaram despercebidos e
que so aparecem em producao. Cada um aqui custou uma publicacao errada.

    python testes.py
"""
import os
import sys
from datetime import datetime, timedelta, timezone

import fetch_globo as F


def check(nome, cond, detalhe=""):
    print(f"  {'ok  ' if cond else 'FALHA'}  {nome}" + (f"  — {detalhe}" if detalhe and not cond else ""))
    return cond


def teste_fuso():
    """O relogio tem que ser o de Brasilia, nao o da maquina.

    O runner do GitHub roda em UTC. Com datetime.now() cru, um jogo das 20:30
    parecia ter comecado ha 3 horas e o placar parcial entrava como final —
    e na maquina do dono, em BRT, o mesmo codigo acertava."""
    ok = True
    agora = F.agora_brt()
    real = datetime.now(timezone.utc).astimezone(F.BRT).replace(tzinfo=None)
    ok &= check("agora_brt independe do TZ da maquina",
                abs((agora - real).total_seconds()) < 5)

    # jogo que comecou ha 20 minutos NAO pode contar como encerrado
    recente = (agora - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M")
    ok &= check("jogo de 20 min atras nao e encerrado",
                not F.comecou_ha(recente, F.MIN_APOS_INICIO))

    antigo = (agora - timedelta(minutes=200)).strftime("%Y-%m-%dT%H:%M")
    ok &= check("jogo de 200 min atras e encerrado",
                F.comecou_ha(antigo, F.MIN_APOS_INICIO))
    return ok


def teste_estados():
    """So ENCERRADA conta. Bola rolando tem placar parcial e nao pode entrar."""
    agora = F.agora_brt()
    velho = (agora - timedelta(minutes=300)).strftime("%Y-%m-%dT%H:%M")

    def jogo(estado, gh, ga, data):
        return {"equipes": {"mandante": {"nome_popular": "Palmeiras"},
                            "visitante": {"nome_popular": "Santos"}},
                "placar_oficial_mandante": gh, "placar_oficial_visitante": ga,
                "transmissao": {"broadcast": {"id": estado}} if estado else {},
                "rodada": 1, "data_realizacao": data}

    casos = [
        ("ENCERRADA", 2, 0, velho, True, False),
        ("REAL_TIME", 1, 0, velho, False, True),    # parado ha 5h: ainda nao acabou
        ("LIVE", None, None, velho, False, False),
        ("PRE_DIA", None, None, velho, False, False),
        ("COISA_NOVA", 1, 1, velho, True, False),   # desconhecido cai no relogio
    ]
    ok = True
    for estado, gh, ga, data, esp_played, esp_viv in casos:
        df = F.build([jogo(estado, gh, ga, data)])
        r = df.iloc[0]
        ok &= check(f"{estado:<11} -> played={esp_played}, em_andamento={esp_viv}",
                    bool(r.played) == esp_played and bool(r.em_andamento) == esp_viv,
                    f"veio played={bool(r.played)}, em_andamento={bool(r.em_andamento)}")
    return ok


def teste_placar_parcial_nao_vaza():
    """Jogo nao encerrado nao pode carregar placar nenhum para o CSV."""
    agora = F.agora_brt()
    j = {"equipes": {"mandante": {"nome_popular": "Palmeiras"},
                     "visitante": {"nome_popular": "Santos"}},
         "placar_oficial_mandante": 1, "placar_oficial_visitante": 0,
         "transmissao": {"broadcast": {"id": "REAL_TIME"}},
         "rodada": 1,
         "data_realizacao": (agora - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M")}
    r = F.build([j]).iloc[0]
    import pandas as pd
    return check("placar parcial nao vaza para o CSV",
                 pd.isna(r.home_goals) and pd.isna(r.away_goals))


def teste_marcadores_de_fim_de_temporada():
    """A Wikipedia so suja nome e numero quando o campeonato acaba.

    Em 02/12/2026 a tabela passou a trazer "Flamengo (C)" e "44[c]". O nome com
    marcador nao casa com a matriz de confrontos, que diz "Flamengo", e o join
    devolvia NaN so para o campeao: 19 times batendo e o vigesimo acusando
    CONTRADICAO.

    O sintoma e o pior tipo — a conferencia cruzada reprovando com os dados
    CERTOS —, porque a reacao natural e tolerar o passo. Foi o que aconteceu, e
    a defesa do projeto ficou desligada no unico dia em que a tabela final
    importava.

    Testado nos dois sentidos: o que PRECISA sair, e o que NAO PODE sair.
    """
    import pandas as pd

    from parse_data import limpar_nome, limpar_numero

    ok = True
    for sujo, limpo in [("Flamengo (C)", "Flamengo"),
                        ("Chapecoense (R)", "Chapecoense"),
                        ("Time (C) (R)", "Time"),
                        ("Mirassol[c]", "Mirassol"),
                        ("  Palmeiras  ", "Palmeiras")]:
        ok &= check(f"nome {sujo!r} -> {limpo!r}", limpar_nome(sujo) == limpo,
                    repr(limpar_nome(sujo)))

    # O QUE NAO PODE SAIR. Uma regex larga demais comeria parte de nome real, e
    # o estrago seria o mesmo de antes com o sinal trocado.
    for intacto in ["Athletico Paranaense", "Red Bull Bragantino",
                    "Atletico Mineiro", "Vasco da Gama"]:
        ok &= check(f"nome {intacto!r} fica intacto",
                    limpar_nome(intacto) == intacto, repr(limpar_nome(intacto)))

    n = limpar_numero(pd.Series(["44[c]", "82", " 75 "]))
    ok &= check("numero com nota de rodape vira inteiro",
                list(n) == [44, 82, 75] and str(n.dtype).startswith("int"),
                f"{list(n)} {n.dtype}")

    # Texto de verdade tem que explodir, nao virar zero em silencio.
    try:
        limpar_numero(pd.Series(["quarenta"]))
        ok &= check("texto que nao e numero aborta", False, "passou calado")
    except Exception:
        ok &= check("texto que nao e numero aborta", True)
    return ok


def teste_temporada_encerrada():
    """Com a temporada inteira jogada, nao sobra jogo para simular.

    Em 02/12/2026 o Brasileirao acabou, e a rotina diaria morreu 21 vezes
    seguidas em

        IndexError: arrays used as indices must be of integer (or boolean) type

    O modelo estava certo; quem errou foi o mapeamento time -> posicao. Ele
    dependia do dtype que o pandas INFERE ao mapear uma serie, e sobre serie
    VAZIA nao ha o que inferir: aqui sai int64 e funciona, no runner saiu
    object e numpy recusa.

    RESSALVA DE PODER. Nesta maquina este teste passava ANTES do conserto —
    o pandas daqui infere inteiro. Ele so tem poder onde a inferencia e outra,
    que e exatamente o ambiente que quebrou. Esta aqui porque roda no Actions
    a cada execucao, e porque o fim de temporada volta todo ano.

    O que nao depende de versao, e por isso vale em qualquer maquina: o
    contrato de `indices` e devolver int64, e e isso que se confere abaixo —
    nao o que o pandas resolveu inferir.
    """
    import numpy as np
    import pandas as pd

    from model import DixonColes, indices

    ok = True
    times = ["A", "B", "C", "D"]
    idx = {t: i for i, t in enumerate(times)}

    vazio = pd.Series(["A", "B"], dtype=object).iloc[:0]
    saida = indices(vazio, idx)
    ok &= check("indices devolve int64 mesmo com a lista vazia",
                saida.dtype == np.int64 and len(saida) == 0, str(saida.dtype))

    # O ponto onde quebrou: numpy aceitando o resultado como indice.
    att = np.zeros(len(times))
    try:
        att[saida]
        ok &= check("numpy aceita o resultado vazio como indice", True)
    except Exception as e:
        ok &= check("numpy aceita o resultado vazio como indice", False, repr(e))

    # Time fora do modelo nao pode virar posicao 0 em silencio.
    try:
        indices(pd.Series(["A", "Z"]), idx)
        ok &= check("time fora do modelo aborta", False, "passou calado")
    except KeyError:
        ok &= check("time fora do modelo aborta", True)

    # Ponta a ponta: ajusta num campeonato minusculo e simula ZERO jogos.
    import run as R
    jogos = pd.DataFrame({
        "home": ["A", "B", "C", "D", "A", "C"],
        "away": ["B", "C", "D", "A", "C", "B"],
        "home_goals": [1, 2, 0, 1, 3, 1],
        "away_goals": [0, 1, 0, 2, 1, 1],
        "played": [True] * 6})
    dc = DixonColes(times).fit(indices(jogos.home, idx), indices(jogos.away, idx),
                              jogos.home_goals.to_numpy(), jogos.away_goals.to_numpy())
    rem = jogos[~jogos.played].reset_index(drop=True)
    base = R.tabela(jogos).set_index("team").reindex(times)
    try:
        sim = R.simulate(dc, rem, {"pts": base.pts.to_numpy(),
                                   "v": base.v.to_numpy(),
                                   "gp": base.gp.to_numpy(),
                                   "gc": base.gc.to_numpy()}, n=50, seed=1)
        ok &= check("simula temporada encerrada sem quebrar", True)
    except Exception as e:
        ok &= check("simula temporada encerrada sem quebrar", False, repr(e))
    return ok


def teste_devig_shin():
    """Shin tem que FAZER alguma coisa. A primeira versao passava a
    probabilidade ja normalizada onde a formula pede a bruta, a raiz sumia do
    intervalo, z caia em zero e a funcao devolvia o de-vig ingenuo — em 300 de
    300 linhas. Rodava, nao quebrava, e nao media nada."""
    import numpy as np
    from regua_mercado import devig_shin, devig_simples
    o = np.array([[1.14, 7.42, 16.04], [2.10, 3.30, 3.60], [1.43, 4.35, 7.08]])
    a, b = devig_simples(o), devig_shin(o)
    ok = True
    ok &= check("Shin soma 1", np.allclose(b.sum(1), 1, atol=1e-9))
    ok &= check("Shin difere do ingenuo", np.abs(b - a).max() > 1e-3,
                f"maior desvio {np.abs(b-a).max():.6f}")
    # desloca massa para o favorito, que e o vies que ele corrige
    fav = a.argmax(1)
    dif = b[np.arange(len(o)), fav] - a[np.arange(len(o)), fav]
    ok &= check("Shin desloca para o favorito", (dif > 0).all(),
                f"deslocamentos {dif.round(4)}")
    return ok


if __name__ == "__main__":
    print("invariantes:")
    tudo = all([teste_fuso(), teste_estados(), teste_placar_parcial_nao_vaza(),
                teste_temporada_encerrada(),
                teste_marcadores_de_fim_de_temporada(), teste_devig_shin()])
    print("\n" + ("todos passaram" if tudo else "HA FALHA — nao publique"))
    sys.exit(0 if tudo else 1)
