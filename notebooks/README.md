# Notebooks

| notebook | conteúdo | treina? |
|---|---|---|
| `01_qsvdd.ipynb` | QSVDD (QCNN SU(4), 75 parâmetros): Q1–Q6 e controles clássicos | só com `RUN_Qx = True` |
| `02_qas.ipynb` | QAS: configura, lança `scripts/run_pipeline.py` em segundo plano, acompanha e analisa | só com `RUN_QAS = True` |
| `03_comparacoes_figuras.ipynb` | Os achados do TCC, organizados por pergunta: QSVDD × QAS em 8 e 6 qubits, com fontes fixadas e proveniência conferida; todas as figuras do texto em `results/figures/tcc/` (PNG 300 dpi + PDF) e `numeros_chave.csv` | nunca |
| `04_6qb_qas.ipynb` | QAS em 6 qubits / 3 camadas (`rxry`) nas *features* 8×8 de `experiment_data/`: experimentos E0–E5 e expressividade | só com `RUN[...] = True` / `RUN_E5 = True` |
| `05_6qb_qsvdd.ipynb` | QSVDD (Q1–Q6) em 6 qubits nas *features* 8×8 de `experiment_data/` (mesmo QCNN de 75 parâmetros, leitura em (2, 4), validação estratificada tirada do treino); execuções com prefixo `6q-` e comparação com a QAS 6q | só com `RUN_… = True` |
| `classical_analysis.ipynb` | ResNet-18/50 supervisionadas e DSVDD em PyTorch | sim |

Ordem natural: 01, 02, 04 e 05 produzem execuções, 03 só lê (e fixa por nome as pastas da QAS que usa). Com as chaves desligadas (padrão), 01 e 02
reconstroem tabelas e figuras a partir do registro sem treinar nada, e os três rodam em segundos.

**Chaves de execução.** No `01_qsvdd`, `RUNS_DIR` é onde execuções novas são gravadas e `LOAD_DIR`
de onde as seções em modo carregar leem (ambos `None` = `results/runs`). Para testar sem poluir o
registro, aponte só `RUNS_DIR` para uma pasta temporária. No `02_qas`, `RESUME` retoma uma pasta de
pipeline interrompida; o pipeline roda em sua própria sessão de processo e continua se o kernel for
reiniciado.

**Requisitos.** `pip install -e .` na raiz (para `import engine`); o kernel `python3` do `.venv`; para
as figuras do dataset no 03, `pneumoniamnist.npz` em `~/.medmnist` (baixado pelo `medmnist`).

Os notebooks são versionados sem saídas; os números ficam no registro (`results/runs/`) e as
figuras em `results/figures/tcc/`.
