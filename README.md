# Detecção de Smishing por Aprendizado de Máquina

Avaliação Comparativa de Classificadores para Defesa em Borda

Ericson da Silva Neres e Prof. Dr. André Luiz Marques Serrano — PPEE/UnB

Artigo sobre detecção de mensagens SMS fraudulentas (smishing) com
aprendizado de máquina, comparando quatro classificadores, e o protótipo
do detector desenvolvido junto com o trabalho.

No repositório:

- `deteccao-de-smishing.pdf` — o artigo
- `main.tex` e as figuras `fig*.png` — fonte em LaTeX do artigo
- `app.py` — código do protótipo (MVP) do detector

Para rodar o detector:

    pip install -r requirements.txt
    python app.py

O protótipo usa uma base simulada, só para demonstração. Os resultados
do artigo vêm da base pública SMS Spam Collection, com 5.572 mensagens.
