# Notebooks

| notebook | conteúdo | treina? |
|---|---|---|
| `01_qsvdd.ipynb` | QSVDD (QCNN SU(4), 75 parâmetros): Q1–Q6 e controles clássicos | só com `RUN_Qx = True` |
| `02_qas.ipynb` | QAS: configura, lança `scripts/run_pipeline.py` em segundo plano, acompanha e analisa | só com `RUN_QAS = True` |
| `03_comparacoes_figuras.ipynb` | Os achados do TCC, organizados por pergunta: QSVDD × QAS em 8 e 6 qubits, com fontes fixadas e proveniência conferida; todas as figuras do texto em `results/figures/tcc/` (PNG 300 dpi + PDF) e `numeros_chave.csv` | nunca |
| `04_6qb_qas.ipynb` | QAS em 6 qubits / 3 camadas (`rxry`) nas *features* 8×8 de `experiment_data/`: experimentos E0–E5 (E3 e E5 fora do texto; a análise do E4 está no 03) | só com `RUN[...] = True` / `RUN_E5 = True` |
| `05_6qb_qsvdd.ipynb` | QSVDD (Q1–Q6) em 6 qubits nas *features* 8×8 de `experiment_data/` (mesmo QCNN de 75 parâmetros, leitura em (2, 4), validação estratificada tirada do treino); execuções com prefixo `6q-` e comparação com a QAS 6q | só com `RUN_… = True` |
| `07_centro_batch_qsvdd.ipynb` | QSVDD 8q com o centro calculado em cada passo como a média do *batch* e pontuado contra c\* (média do treino inteiro): Q1 (1 e 10 sementes), Q2, Q3 e Q6, pareados com as execuções de referência do 01 e decompostos em efeito da regra de escore e do objetivo de treino; Q4 escrito, não executado. Prefixo `cb-` | só com `RUN_… = True` (ou `scripts/run_centro_batch.py`) |
| `08_6qb_centro_batch_qsvdd.ipynb` | O mesmo do 07 em 6 qubits, pareado com o 05. Prefixo `6q-cb-`; sem o ponto n = 200 | só com `RUN_… = True` (ou `scripts/run_centro_batch.py`) |
| `classical_analysis.ipynb` | Deep SVDD sem viés (c = 0 e centro dos dados, 10 sementes, registro `q5-dsvdd*`) e os tetos publicados do MedMNIST v2 (ResNets) | só com `RUN_DSVDD = True` |

Ordem natural: 01, 02, 04, 05, 07, 08 e `classical_analysis` produzem execuções, 03 só lê (e fixa por nome as pastas da QAS que usa).
Com as chaves desligadas (padrão), 01, 02, 05, 07, 08 e `classical_analysis` reconstroem tabelas e figuras a partir do registro sem
treinar nada. O 04 não deve ser reexecutado (a célula do E3 recalcularia a expressividade).

**Protocolo (desde 2026-11-10).** O QSVDD é reportado no **último passo** do treino (`test_auc_final` no registro;
`engine.qsvdd.config.MODEL_SELECTION`). A AUC do checkpoint da parada antecipada (`test_auc`) escolhe o passo pela
AUC de validação, que usa os rótulos da anomalia: fica só como diagnóstico. A QAS mantém a parada pela perda de
validação calculada só com a classe normal. As execuções de linha de comando desta revisão estão em
`scripts/run_fase3.py`. A análise é exploratória: os p-valores não são corrigidos para comparações múltiplas.

**Chaves de execução.** No `01_qsvdd`, `RUNS_DIR` é onde execuções novas são gravadas e `LOAD_DIR`
de onde as seções em modo carregar leem (ambos `None` = `results/runs`). Para testar sem poluir o
registro, aponte só `RUNS_DIR` para uma pasta temporária. No `02_qas`, `RESUME` retoma uma pasta de
pipeline interrompida; o pipeline roda em sua própria sessão de processo e continua se o kernel for
reiniciado.

**Requisitos.** `pip install -e .` na raiz (para `import engine`); o kernel `python3` do `.venv`; para
as figuras do dataset no 03, `pneumoniamnist.npz` em `~/.medmnist` (baixado pelo `medmnist`).
As execuções do registro rodaram com Python 3.12 (3.12.10 no macOS, 3.12.3 no Linux) e os pacotes de
`requirements.txt`; o 03 confere o md5 de `pneumoniamnist.npz` contra o oficial do MedMNIST.

**Proveniência.** Quase todas as execuções do registro têm `git_dirty = True`: rodaram com notebooks, resultados ou
(nas de 8 qubits em `6acdbe5`) o próprio *logger* ainda não commitados; `env.git_dirty_files` de cada `run.json` lista o quê. A
reprodução bit a bit foi conferida: Q1 semente 0 (commits `6acdbe5` e `498b924`), QAS semente 0 (pastas de 09-30 e
10-16) e o retreino do Q2/Q3 de 8 qubits em 2026-11-10. Nas execuções de 2026-11-10 o único código sujo era
`engine/compare.py` (figuras; nenhum módulo de treino o importa). As figuras do texto e as suas fontes estão em
`results/figures/tcc/manifest.json`, gerado pelo 03 a partir de código commitado.

Os notebooks são versionados **com** as saídas da última execução em modo carregar; a fonte dos números é o
registro (`results/runs/`) e as figuras ficam em `results/figures/tcc/`.
