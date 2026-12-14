# Detecção de Smishing por Aprendizado de Máquina: Avaliação Comparativa de Classificadores para Defesa em Borda

Artigo e sistema detector desenvolvidos como parte do Mestrado Profissional
em Engenharia Elétrica da Universidade de Brasília (PPEE/UnB), área de
Segurança Cibernética, para submissão à CAMoS 2027 — International
Conference on Connectivity, Automation and Mobile Systems (Split, Croácia,
2 a 6 de agosto de 2027).

**Autores**

- Ericson da Silva Neres — PPEE/UnB, Mestrado Profissional, Segurança Cibernética
- Prof. Dr. André Luiz Marques Serrano — PPEE/UnB, orientador

**Demonstração online do sistema (link permanente):** [INSERIR LINK DO HUGGING FACE SPACES]

> A demonstração permanente no Hugging Face Spaces ainda está em preparação.
> O link temporário gerado pelo Google Colab (`gradio.live`) some quando a
> sessão termina e não deve ser usado como referência no artigo.

## O que há neste repositório

Este repositório reúne as duas entregas do trabalho:

1. **O artigo**, já no formato IEEE de conferência (11 páginas), em LaTeX,
   com o PDF compilado ao lado do código-fonte.
2. **O sistema detector**, protótipo em Python e Gradio desenvolvido como
   Produto Tecnológico do mestrado, para triagem de mensagens curtas
   suspeitas (SMS, WhatsApp, e-mail).

## Estrutura de pastas

```
.
├── README.md                  <- este arquivo
├── app.py                     <- sistema detector (Gradio)
├── requirements.txt           <- dependências do sistema
├── .gitignore
├── MENSAGEM_AO_ORIENTADOR.md  <- rascunho de mensagem ao orientador
└── artigo/
    ├── main.tex                                       <- artigo em LaTeX (IEEE conference)
    ├── artigo-camos2027-ieee-11-paginas.pdf           <- PDF compilado (11 páginas)
    ├── fig1_resumo_grafico.png                        <- Figura 1 do artigo
    ├── fig2_metricas.png                              <- Figura 3 do artigo
    ├── fig3_matrizes.png                              <- Figura 5 do artigo
    ├── fig4_auc.png                                   <- Figura 4 do artigo
    ├── fig5_latencia.png                              <- Figura 6 do artigo
    └── fig6_protocolo.png                             <- Figura 2 do artigo
```

Atenção: o número no nome do arquivo da figura não é o número da figura no
texto. A Figura 2 do artigo usa `fig6_protocolo.png`, a Figura 3 usa
`fig2_metricas.png` e a Figura 5 usa `fig3_matrizes.png`. Não renomeie as
imagens sem ajustar o `main.tex`, que as procura por esses nomes exatos.

## Como compilar o artigo

O artigo está em `artigo/main.tex`, na classe `IEEEtran` em modo
`conference`, em português (a tradução para o inglês será feita antes da
submissão final).

**No Overleaf**

1. Crie um projeto novo com **New Project → Upload Project**, ou abra um
   projeto existente.
2. Suba o `main.tex` e as 6 imagens PNG para a raiz do projeto, sem
   renomear os arquivos.
3. Clique em **Recompile**. Se as figuras aparecerem como espaços em
   branco, desmarque **Fast [draft] mode** na setinha ao lado do botão
   Recompile e compile de novo.

**Localmente, com LaTeX instalado**

```bash
cd artigo
pdflatex main.tex
pdflatex main.tex
```

Rode duas vezes para as referências cruzadas e a numeração das figuras e
tabelas fecharem. O resultado esperado é um PDF de 11 páginas, como o
`artigo-camos2027-ieee-11-paginas.pdf` incluído nesta pasta.

## Como rodar o sistema detector

```bash
pip install -r requirements.txt
python app.py
```

Abra o endereço mostrado no terminal (normalmente
`http://127.0.0.1:7860`).

O sistema recebe uma mensagem e a classifica como **Fraude/Golpe**,
**Legítimo** ou **Inconclusivo — revisar manualmente**, com a probabilidade
estimada e os termos que mais pesaram na decisão. A zona de incerteza é
proposital: fraude a partir de 65%, legítimo até 35% e, entre 35% e 65%,
inconclusivo — nunca um veredito definitivo com confiança baixa. Há também
análise em lote por CSV (coluna `texto`), histórico da sessão e uma aba
"Sobre o modelo" com as métricas.

Nenhum arquivo `.joblib` acompanha este repositório. O app treina o modelo
ao abrir e, se encontrar um modelo salvo incompatível com a versão do
scikit-learn instalada, descarta e retreina sozinho.

## Base de dados — leia isto antes de citar resultados

Há duas bases diferentes neste trabalho, e elas não devem ser confundidas:

- **Base simulada de demonstração (sistema):** 60 mensagens em português
  escritas para demonstração (30 de fraude, 30 legítimas), embutidas no
  `app.py`. Ela serve para mostrar a interface e o fluxo de ponta a ponta.
  Não é dado real e os números dela **não** são resultado do artigo.
- **Experimento validado (artigo):** base pública **SMS Spam Collection**,
  com **5.572 mensagens** reais (4.825 legítimas e 747 maliciosas),
  vetorização TF-IDF com 3.000 atributos e quatro classificadores
  supervisionados — Multinomial Naive Bayes, Regressão Logística, Random
  Forest e XGBoost — avaliados numa partição estratificada de teste de
  1.393 mensagens e por validação cruzada 5-fold. Os resultados do artigo
  são esses: por exemplo, Multinomial Naive Bayes com Recall de 0,8763 e
  F1-Score de 0,9288, e Regressão Logística e Random Forest sem falsos
  positivos no teste (Precision = 1,0000).

A discussão do artigo segue os quatro pilares de um framework
multidimensional de avaliação: desempenho preditivo, análise de erros e
custos operacionais, eficiência computacional e explicabilidade.

## Limitações conhecidas

- A base do experimento validado é em inglês e de spam genérico; ela não
  avalia diretamente o smishing bancário em português (PIX, bloqueio de
  CPF, falsos avisos de token), que é o cenário que motiva o trabalho.
- A base simulada do protótipo é pequena e padronizada: o modelo decora os
  exemplos e cai em "Inconclusivo" diante de variações novas.
- TF-IDF só enxerga palavras: não entende paráfrase, ironia nem grafia
  alterada de propósito, e é vulnerável a ofuscação adversarial.
- As probabilidades não são calibradas: o percentual exibido é a confiança
  do modelo, não a probabilidade real de a mensagem ser um golpe.
- Nada foi medido em celular real. As estimativas de recursos para
  execução em borda apresentadas no artigo são teóricas e dependem de
  validação futura em dispositivo móvel.
- O sistema é um protótipo de demonstração e Produto Tecnológico do
  mestrado, não um detector pronto para produção.
