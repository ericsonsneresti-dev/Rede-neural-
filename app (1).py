# Detector de Smishing — versão melhorada (v2.1)
# Correção do erro visto no Colab/Gradio Live: o modelo .joblib treinado
# com scikit-learn 1.10 carregava, mas predict_proba quebrava no
# scikit-learn 1.7 do Colab com:
#   AttributeError: 'LogisticRegression' object has no attribute 'multi_class'
# (pickle de sklearn não é compatível entre versões distantes).
# Nesta v2.1 o carregamento testa o modelo antes de usar; se carregar
# falhar OU o teste de predição falhar, o modelo é retreinado na hora
# a partir da base embutida e o .joblib é regravado. Não dependa do
# .joblib antigo: no Colab basta subir só o app-v2.1.py.
# Outras correções: analisar() nunca quebra a interface (erro vira texto
# no cartão), historico None é tratado, Limpar limpa também o State,
# parâmetros deprecados do Gradio 6 removidos, analisar_lote aceita
# caminho de arquivo (str) ou objeto de arquivo.
# Como rodar:
#   pip install pandas gradio scikit-learn joblib
#   python app-v2.1.py
# No Colab: from app_v21 import demo ; demo.launch(share=True)
# (o arquivo chama-se app-v2.1.py; no import use app_v21 — veja o
#  notebook detector-smishing-colab.ipynb, ou renomeie para app_v21.py)
# Obs.: se o Gradio falhar ao importar por causa de variáveis de proxy
# do ambiente (erro httpx InvalidURL), rode com as variáveis limpas, ex.:
#   env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy python app.py
#
# Base embutida: SIMULADA/EXPANDIDA (60 mensagens) para demonstração.
# O experimento validado do artigo usa a SMS Spam Collection
# (5.572 mensagens reais, Almeida et al. 2011) — ver aba "Sobre o modelo".

import os
import re
import html as html_lib

# O httpx usado pelo Gradio quebra ao ler NO_PROXY com endereços IPv6
# entre colchetes em alguns ambientes; limpar essas variáveis antes de
# importar o Gradio evita o erro e não afeta o uso local do app.
for _var in ("NO_PROXY", "no_proxy"):
    os.environ.pop(_var, None)

import joblib
import pandas as pd
import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
MODELO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "modelo_detector.joblib")
RETREINAR = False  # True = ignora o .joblib salvo e treina de novo
LIMIAR_FRAUDE = 0.65   # prob. de fraude >= 0,65 -> Fraude
LIMIAR_LEGITIMO = 0.35  # prob. de fraude <= 0,35 -> Legítimo
# Entre 0,35 e 0,65 -> Inconclusivo (revisar manualmente)

# ---------------------------------------------------------------------------
# Base embutida — SIMULADA para demonstração (30 fraude + 30 legítimas)
# Mantém as 14 mensagens originais do MVP e acrescenta variações realistas.
# ---------------------------------------------------------------------------
FRAUDES = [
    "Seu token de acesso expirou, clique aqui para atualizar sua conta imediatamente.",
    "Parabéns! Você ganhou um sorteio de 5000 reais, clique no link para resgatar.",
    "Olá pai, troquei de número, me manda um PIX urgente para pagar uma conta.",
    "URGENTE: Bloqueio preventivo no seu CPF. Regularize agora via link.",
    "Oportunidade única de investimento com retorno financeiro garantido em 24h.",
    "Sua conta bancária foi bloqueada por acesso suspeito. Clique para desbloquear.",
    "Cartão clonado detectado em compra de R$ 3.490,00. Confirme sua senha aqui.",
    "Seu boleto venceu hoje, pague agora pelo link para evitar multa e negativação.",
    "Sua encomenda dos Correios está retida, pague a taxa de R$ 27,90 para liberar a entrega.",
    "Aqui é do suporte do WhatsApp, precisamos confirmar seu código de 6 dígitos para não perder a conta.",
    "Você foi contemplado no auxílio emergencial, clique para sacar R$ 1.200,00.",
    "Sua assinatura da Netflix será cancelada hoje, atualize o pagamento neste link.",
    "Saque do FGTS liberado, informe sua senha do aplicativo para receber.",
    "Oferta relâmpago: iPhone 15 por R$ 899, só hoje, pague via PIX e garanta o seu.",
    "Detectamos uma compra suspeita de R$ 1.850,00, se não foi você clique aqui para cancelar.",
    "Seu CPF foi usado em uma fraude, regularize sua situação clicando no link abaixo.",
    "Parabéns, seu número foi sorteado para ganhar um carro zero, pague a taxa de entrega.",
    "Atualize seus dados cadastrais no banco, sua conta será encerrada em 24 horas.",
    "Você tem um PIX de R$ 750,00 a receber, confirme seus dados bancários neste link.",
    "Promoção: empréstimo aprovado sem consulta, com juros zero, clique para contratar.",
    "Sua conta de luz está atrasada, evite o corte pagando pelo link enviado.",
    "Olá, sou sua filha, troquei de celular, preciso de R$ 600,00 urgentes via PIX.",
    "Verificamos login suspeito na sua conta, confirme sua senha para proteger seu acesso.",
    "Ganhe R$ 500 por dia trabalhando de casa, invista R$ 100 e lucre em 24 horas.",
    "Seu cadastro no programa do governo foi aprovado, acesse o link para resgatar o benefício.",
    "Aviso: seu cartão será bloqueado por falta de atualização, clique para validar.",
    "Recebemos seu pedido de reembolso, informe os dados do cartão para estornar o valor.",
    "Seu chip será cancelado, clique aqui para manter seu número ativo.",
    "Você tem uma multa de trânsito pendente, pague com desconto pelo link.",
    "Atenção: tentativa de acesso à sua conta, digite o código enviado por SMS neste site.",
]

LEGITIMAS = [
    "Reunião de alinhamento de projeto marcada para amanhã às 14h.",
    "Segue em anexo o relatório mensal de atividades da diretoria.",
    "Lembrete: sua fatura com vencimento dia 10 está disponível no aplicativo.",
    "Favor confirmar o recebimento do e-mail com a ata da última reunião.",
    "Confirmação de agendamento de consulta médica para a próxima terça-feira.",
    "Seu pedido #4892 foi enviado e está a caminho do endereço de entrega.",
    "Comunicado interno: manutenção programada dos servidores da STI neste fim de semana.",
    "Bom dia, a aula de amanhã começa às 8h, tragam o material da última aula.",
    "Feliz aniversário! Que seu dia seja ótimo, abraço da equipe.",
    "Lembrete: sua consulta de retorno com o dentista é na sexta às 10h30.",
    "Seu pedido foi entregue, obrigado pela preferência, avalie sua experiência.",
    "A reunião foi remarcada para quarta-feira às 15h, pauta em anexo.",
    "Prezado cliente, sua fatura fechou, consulte o valor no aplicativo oficial do banco.",
    "Confirmação de inscrição no curso de extensão, aulas começam na próxima segunda.",
    "O relatório de vendas do mês já está disponível na pasta compartilhada.",
    "Bom dia, o plantão de hoje será das 8h às 18h, qualquer dúvida fale com a recepção.",
    "Sua reserva no restaurante para sábado às 20h está confirmada.",
    "Lembrete: leve um documento com foto para a prova de amanhã.",
    "O boleto da mensalidade está disponível no portal do aluno, sem link por mensagem.",
    "Obrigado por participar da pesquisa, seu feedback foi registrado.",
    "A entrega do seu pedido está prevista para amanhã entre 9h e 12h.",
    "Comunicado: o elevador do prédio passará por manutenção na terça-feira.",
    "Sua senha do portal foi alterada com sucesso, se não foi você procure o suporte presencial.",
    "Boa tarde, o prazo para envio do trabalho é sexta-feira às 23h59.",
    "Confirmação de pagamento recebido, comprovante enviado para o seu e-mail.",
    "O treino de amanhã será às 7h na quadra, tragam garrafa de água.",
    "Prezado aluno, sua nota da prova já está disponível no sistema acadêmico.",
    "A farmácia informa que seu medicamento já está disponível para retirada.",
    "Bom dia, a conta de luz deste mês já pode ser consultada no aplicativo da distribuidora.",
    "Reunião com o orientador na quinta às 10h, tragam o rascunho do artigo.",
]

# ---------------------------------------------------------------------------
# Pré-processamento leve (aplicado antes do TF-IDF, fora do pipeline,
# para o pipeline salvo em .joblib continuar sendo só scikit-learn padrão)
# ---------------------------------------------------------------------------
def preprocessar(texto):
    texto = texto.lower()
    texto = re.sub(r"https?://\S+|www\.\S+", " link ", texto)
    texto = re.sub(r"r\$\s*\d+[\d.,]*", " valor ", texto)
    texto = re.sub(r"\d{4,}", " numero ", texto)
    texto = re.sub(r"[^a-záàâãéèêíïóôõöúçñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def montar_dataset():
    textos = FRAUDES + LEGITIMAS
    rotulos = ["fraude"] * len(FRAUDES) + ["legitimo"] * len(LEGITIMAS)
    return pd.DataFrame({"texto": textos, "rotulo": rotulos})


def criar_modelo():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=3000,
                        sublinear_tf=True),
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000,
                           random_state=42),
    )


def avaliar(df):
    """Treina um modelo só para avaliação e devolve as métricas do holdout."""
    X = [preprocessar(t) for t in df["texto"]]
    y = df["rotulo"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    modelo_avaliacao = criar_modelo()
    modelo_avaliacao.fit(X_tr, y_tr)
    pred = modelo_avaliacao.predict(X_te)
    metricas = {
        "acuracia": accuracy_score(y_te, pred),
        "precisao_fraude": precision_score(y_te, pred, pos_label="fraude",
                                           zero_division=0),
        "recall_fraude": recall_score(y_te, pred, pos_label="fraude",
                                      zero_division=0),
        "f1_fraude": f1_score(y_te, pred, pos_label="fraude", zero_division=0),
        "n_teste": len(y_te),
    }
    # Validação cruzada 5-fold do F1 (classe fraude) na base inteira.
    cv = cross_val_score(criar_modelo(), X, y, cv=5,
                         scoring="f1_macro")
    metricas["f1_cv_media"] = float(cv.mean())
    metricas["f1_cv_desvio"] = float(cv.std())
    return metricas


def treinar_e_salvar(df):
    X = [preprocessar(t) for t in df["texto"]]
    modelo = criar_modelo()
    modelo.fit(X, df["rotulo"])
    joblib.dump(modelo, MODELO_PATH)
    return modelo


def _modelo_funciona(modelo):
    """Teste de fumaça: um .joblib pode carregar sem erro e mesmo assim
    quebrar em predict_proba (foi o que aconteceu no Colab: o pickle
    veio de outro sklearn e o objeto carregado não tem 'multi_class').
    Só vale usar o modelo salvo se ele prever de verdade."""
    try:
        modelo.predict_proba(["teste de mensagem"])
        return True
    except Exception as exc:  # noqa: BLE001 - qualquer falha invalida o salvo
        print(f"[aviso] modelo salvo falhou no teste de predição ({exc}); "
              "retreinando a partir da base embutida...")
        return False


def carregar_ou_treinar(df):
    """Carrega o .joblib se existir E passar no teste de predição;
    senão treina do zero e regrava o .joblib. Retorna (modelo, métricas)."""
    metricas = avaliar(df)
    if os.path.exists(MODELO_PATH) and not RETREINAR:
        try:
            modelo_salvo = joblib.load(MODELO_PATH)
        except Exception as exc:  # noqa: BLE001 - pickle incompatível etc.
            print(f"[aviso] não foi possível carregar {MODELO_PATH} ({exc}); "
                  "retreinando a partir da base embutida...")
        else:
            if _modelo_funciona(modelo_salvo):
                return modelo_salvo, metricas
            print("[aviso] modelo salvo descartado; retreinando...")
    return treinar_e_salvar(df), metricas


DF = montar_dataset()
MODELO, METRICAS = carregar_ou_treinar(DF)

# ---------------------------------------------------------------------------
# Predição
# ---------------------------------------------------------------------------
def classificar(mensagem):
    """Devolve (veredito, prob_fraude, prob_legitimo, termos_top5)."""
    texto_limpo = preprocessar(mensagem)
    probas = MODELO.predict_proba([texto_limpo])[0]
    classes = list(MODELO.classes_)
    prob_fraude = float(probas[classes.index("fraude")])
    prob_legitimo = float(probas[classes.index("legitimo")])
    if prob_fraude >= LIMIAR_FRAUDE:
        veredito = "fraude"
    elif prob_fraude <= LIMIAR_LEGITIMO:
        veredito = "legitimo"
    else:
        veredito = "inconclusivo"
    return veredito, prob_fraude, prob_legitimo, termos_importantes(texto_limpo, veredito)


def termos_importantes(texto_limpo, veredito):
    """5 termos PRESENTES NA MENSAGEM com maior peso para a classe prevista,
    pelos coeficientes da Regressão Logística."""
    if veredito == "inconclusivo":
        # Sem classe definida, mostra os termos que mais pesam para fraude.
        veredito = "fraude"
    vetorizador = MODELO.named_steps["tfidfvectorizer"]
    classificador = MODELO.named_steps["logisticregression"]
    nomes = vetorizador.get_feature_names_out()
    coef = classificador.coef_[0]
    # coef positivo -> segunda classe em ordem alfabética ("legitimo");
    # coef negativo -> "fraude". Inverte o sinal quando a classe é fraude.
    pesos = coef if veredito == "legitimo" else -coef
    # Só entram termos que realmente aparecem na mensagem analisada.
    vetor = vetorizador.transform([texto_limpo])
    indices_presentes = vetor.nonzero()[1]
    ordenados = sorted(indices_presentes, key=lambda i: -pesos[i])
    return [(nomes[i], float(pesos[i])) for i in ordenados[:5]]


def destacar_termos(mensagem, termos):
    """Realça no texto os termos que pesaram na decisão."""
    texto_html = html_lib.escape(mensagem)
    for termo, _peso in sorted(termos, key=lambda t: -len(t[0])):
        padrao = re.compile(re.escape(termo), re.IGNORECASE)
        texto_html = padrao.sub(
            lambda m: f"<mark>{html_lib.escape(m.group(0))}</mark>", texto_html)
    return texto_html


def cartao_veredito(veredito, prob_fraude, prob_legitimo):
    cores = {
        "fraude": ("#b91c1c", "#fee2e2", "⚠️ Fraude / Golpe"),
        "legitimo": ("#15803d", "#dcfce7", "✅ Legítimo"),
        "inconclusivo": ("#a16207", "#fef9c3",
                         "❓ Inconclusivo — revisar manualmente"),
    }
    cor, fundo, titulo = cores[veredito]
    pct_f = prob_fraude * 100
    pct_l = prob_legitimo * 100
    return f"""
<div style="border:2px solid {cor}; background:{fundo}; border-radius:12px;
            padding:16px; font-family:sans-serif;">
  <div style="font-size:20px; font-weight:700; color:{cor};">{titulo}</div>
  <div style="margin-top:10px; font-size:14px; color:#1f2937;">
    Probabilidade de fraude: <b>{pct_f:.1f}%</b> &nbsp;|&nbsp;
    Probabilidade de legítimo: <b>{pct_l:.1f}%</b>
  </div>
  <div style="margin-top:10px; height:16px; border-radius:8px; overflow:hidden;
              display:flex; background:#e5e7eb;">
    <div style="width:{pct_f:.1f}%; background:{cor};"></div>
    <div style="width:{pct_l:.1f}%; background:#16a34a;"></div>
  </div>
  <div style="margin-top:6px; font-size:12px; color:#4b5563;">
    Vermelho = fraude ({pct_f:.0f}%) &nbsp;·&nbsp; Verde = legítimo ({pct_l:.0f}%)
    &nbsp;·&nbsp; Veredito: fraude ≥ 65% · legítimo ≤ 35% · entre 35% e 65% é inconclusivo.
  </div>
</div>"""


def analisar(mensagem, historico):
    historico = historico or []
    if not mensagem or not mensagem.strip():
        return ("Digite uma mensagem para analisar.", "", "", historico)
    try:
        veredito, prob_f, prob_l, termos = classificar(mensagem)
    except Exception as exc:  # noqa: BLE001 - erro vira texto, não quebra a UI
        import traceback
        traceback.print_exc()
        cartao_erro = (
            "<div style='border:2px solid #b91c1c; background:#fee2e2; "
            "border-radius:12px; padding:16px; font-family:sans-serif;'>"
            "<div style='font-size:18px; color:#b91c1c;'>"
            "Não foi possível analisar esta mensagem.</div>"
            f"<div style='margin-top:8px; font-size:14px;'>Erro: "
            f"{html_lib.escape(str(exc))}</div>"
            "<div style='margin-top:8px; font-size:13px; color:#4b5563;'>"
            "Tente recarregar a página. Se o erro persistir, apague o "
            "arquivo modelo_detector.joblib e abra o app de novo: ele "
            "retreina o modelo sozinho.</div></div>")
        return (cartao_erro, "", historico, historico)
    cartao = cartao_veredito(veredito, prob_f, prob_l)
    rotulo = {"fraude": "⚠️ Fraude / Golpe",
              "legitimo": "✅ Legítimo",
              "inconclusivo": "❓ Inconclusivo"}[veredito]
    linhas_termos = "".join(
        f"<li><code>{html_lib.escape(t)}</code> — peso {p:.2f}</li>"
        for t, p in termos)
    explicacao = (
        f"<b>Termos que mais pesaram para “{rotulo}”:</b>"
        f"<ul>{linhas_termos}</ul>"
        f"<p style='font-size:13px;color:#4b5563;'>"
        f"Mensagem com os termos destacados:</p>"
        f"<p>{destacar_termos(mensagem, termos)}</p>")
    novo_historico = historico + [[mensagem, rotulo, f"{max(prob_f, prob_l) * 100:.1f}%"]]
    return cartao, explicacao, novo_historico[-10:], novo_historico


def limpar():
    return "", "", [], [], []


def analisar_lote(arquivo):
    if arquivo is None:
        return pd.DataFrame(columns=["texto", "veredito", "prob_fraude_%",
                                     "prob_legitimo_%"])
    # Gradio 6: gr.File devolve o caminho como str; versões antigas
    # devolviam um objeto com .name (ou um dict com "path").
    if isinstance(arquivo, str):
        caminho = arquivo
    elif hasattr(arquivo, "name"):
        caminho = arquivo.name
    elif isinstance(arquivo, dict):
        caminho = arquivo.get("path") or arquivo.get("name")
    else:
        caminho = str(arquivo)
    df_lote = pd.read_csv(caminho)
    if "texto" not in df_lote.columns:
        raise gr.Error("O CSV precisa ter uma coluna chamada 'texto'.")
    linhas = []
    for texto in df_lote["texto"].dropna().astype(str):
        veredito, prob_f, prob_l, _termos = classificar(texto)
        rotulo = {"fraude": "Fraude / Golpe", "legitimo": "Legítimo",
                  "inconclusivo": "Inconclusivo"}[veredito]
        linhas.append({"texto": texto, "veredito": rotulo,
                      "prob_fraude_%": round(prob_f * 100, 2),
                      "prob_legitimo_%": round(prob_l * 100, 2)})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
TEXTO_SOBRE = f"""
## Sobre o modelo

**Base embutida (demonstração): SIMULADA** — {len(FRAUDES)} mensagens de fraude
e {len(LEGITIMAS)} legítimas, escritas para o protótipo. Ela serve para mostrar
a interface e o fluxo; não é dado real e não deve ser apresentada como resultado
do artigo.

**Experimento validado do artigo:** base pública SMS Spam Collection
(Almeida et al., 2011) — 5.572 mensagens reais (4.825 legítimas, 747 maliciosas),
4 classificadores, teste de 1.393 mensagens e validação 5-fold. Os resultados
do artigo são esses, não os da base simulada deste protótipo.

### Métricas da base simulada (split 80/20, seed 42, teste com {METRICAS['n_teste']} mensagens)

- Acurácia: {METRICAS['acuracia']:.3f}
- Precisão (fraude): {METRICAS['precisao_fraude']:.3f}
- Recall (fraude): {METRICAS['recall_fraude']:.3f}
- F1 (fraude): {METRICAS['f1_fraude']:.3f}
- F1 validação cruzada 5-fold (macro): {METRICAS['f1_cv_media']:.3f} ± {METRICAS['f1_cv_desvio']:.3f}

### Modelo

Pipeline TF-IDF (unigramas e bigramas, até 3.000 termos, sublinear_tf=True)
+ Regressão Logística (C=1.0, solver lbfgs, max_iter=1000, seed 42).
Pré-processamento: minúsculas, URLs viram "link", valores em R$ viram "valor",
números longos viram "numero".

### Limitações conhecidas

- Base simulada e pequena: o modelo decora os exemplos e erra em variações novas.
- Texto em português simulado; o experimento validado é em inglês (SMS Spam Collection).
- TF-IDF só vê palavras: não entende paráfrase, ironia nem grafia alterada de propósito.
- Sem calibração de probabilidade: o percentual é a confiança do modelo, não uma
  probabilidade real de a mensagem ser golpe.
- Nada foi medido em celular real: latência e consumo em borda são estimativas.
- Não cole mensagens reais com dados pessoais aqui sem necessidade.
"""

with gr.Blocks(theme=gr.themes.Soft(), title="Detector de Smishing") as demo:
    gr.Markdown(
        "# 🛡️ Detector Inteligente de Fraudes Digitais e Engenharia Social\n"
        "**PPEE/UnB — Mestrado Profissional em Engenharia Elétrica, Segurança Cibernética**\n\n"
        "Protótipo com Python, Scikit-Learn (TF-IDF + Regressão Logística) e Gradio. "
        "Cole uma mensagem suspeita (SMS, WhatsApp, e-mail) ou use os exemplos. "
        "A base embutida é **simulada, para demonstração** — o experimento validado do "
        "artigo usa a SMS Spam Collection (5.572 mensagens).")
    historico_estado = gr.State([])

    with gr.Tabs():
        with gr.Tab("Analisar"):
            with gr.Row():
                with gr.Column():
                    entrada = gr.Textbox(
                        lines=4, label="Mensagem para análise",
                        placeholder="Ex: Seu token expirou, clique aqui...")
                    with gr.Row():
                        btn_limpar = gr.Button("Limpar", variant="secondary")
                        btn_analisar = gr.Button("Analisar Mensagem",
                                                 variant="primary")
                with gr.Column():
                    gr.Markdown("### Resultado da análise")
                    saida_cartao = gr.HTML()
                    gr.Markdown("### Por que o modelo decidiu assim")
                    saida_termos = gr.HTML()
            gr.Markdown("### Histórico da sessão (últimas 10 análises)")
            tabela_historico = gr.Dataframe(
                headers=["Mensagem", "Veredito", "Confiança"],
                interactive=False)
            gr.Markdown("### Exemplos — golpes")
            gr.Examples(
                examples=[[t] for t in FRAUDES[:4]], inputs=entrada,
                label="Clique em um exemplo de golpe")
            gr.Markdown("### Exemplos — legítimas")
            gr.Examples(
                examples=[[t] for t in LEGITIMAS[:4]], inputs=entrada,
                label="Clique em um exemplo de mensagem legítima")

            btn_analisar.click(fn=analisar,
                               inputs=[entrada, historico_estado],
                               outputs=[saida_cartao, saida_termos,
                                        tabela_historico, historico_estado])
            btn_limpar.click(fn=limpar, inputs=None,
                             outputs=[entrada, saida_cartao, saida_termos,
                                      tabela_historico, historico_estado])

        with gr.Tab("Análise em lote"):
            gr.Markdown(
                "Envie um arquivo CSV com uma coluna chamada **texto**, uma "
                "mensagem por linha. O sistema devolve a classificação e as "
                "probabilidades de cada uma.")
            entrada_csv = gr.File(label="Arquivo CSV", file_types=[".csv"])
            btn_lote = gr.Button("Analisar arquivo", variant="primary")
            saida_lote = gr.Dataframe(headers=["texto", "veredito",
                                               "prob_fraude_%",
                                               "prob_legitimo_%"],
                                      interactive=False)
            btn_lote.click(fn=analisar_lote, inputs=entrada_csv,
                           outputs=saida_lote)

        with gr.Tab("Sobre o modelo"):
            gr.Markdown(TEXTO_SOBRE)

if __name__ == "__main__":
    demo.launch(share=False, debug=False)
