# QSVDD para classificação de imagens do dataset MedMNIST

TCC sobre **Quantum SVDD** (detecção de anomalias de uma classe com um circuito quântico
variacional, em PennyLane) no **PneumoniaMNIST**, e sobre uma **busca de arquitetura quântica
(QAS)** para o ansatz do QSVDD.

## Estrutura

```
engine/                 pacote Python (o código; os notebooks só orquestram)
  paths.py              locais do repositório (results/, results/qas/, results/figures/tcc/, .cache/)
  common/               registro de execuções (tracking), figuras, pré-processamento compartilhado
  qsvdd/                QSVDD com o QCNN SU(4) do artigo: Q1–Q6 (config, data, circuit, train,
                        experiments, questions, baselines, load); 8 qubits por padrão, 6 qubits
                        via Experiments(n_qubits=6, prefix="6q-") e data.load_feature_occ
  qas/                  pipeline QAS: search_space, model, evaluators, dataset, pipeline/ (estágios),
                        launch, load, registry, inference, figures; assets/ e configs/
  compare.py            comparações QSVDD × QAS: estilo, carregamento com proveniência e figuras do 03
notebooks/
  01_qsvdd.ipynb        QSVDD: Q1–Q6, carregar ou executar
  02_qas.ipynb          QAS: lançar o pipeline em segundo plano e analisar pastas de pipeline
  03_comparacoes_figuras.ipynb   achados do TCC (QSVDD × QAS, 8 e 6 qubits) e as figuras do texto
                                 (results/figures/tcc/, PNG 300 dpi + PDF)
  04_6qb_qas.ipynb      QAS em 6 qubits / 3 camadas nas features 8×8 de experiment_data/ (E0–E5)
  05_6qb_qsvdd.ipynb    QSVDD (Q1–Q6) em 6 qubits nas mesmas features 8×8, ao lado da QAS 6q
  classical_analysis.ipynb       referências clássicas (ResNet, DSVDD)
scripts/
  run_pipeline.py       driver do QAS (várias sementes em paralelo, retomável)
  qas/                  estágios avulsos do QAS (supernet, busca, validação, seleção, ajuste, treino)
  run_fase3.py, rerun_q2_points.py (execuções da revisão de 2026-11), import_qas_baseline.py,
  visualize_pneumonia.py
results/
  runs/                 registro de execuções (index.csv + um diretório por execução)
  qas/                  pastas de pipeline do QAS
  figures/tcc/          figuras do texto (PNG + PDF), geradas pelo notebook 03
archive/                notebooks anteriores ao pacote (somente histórico)
```

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # torna `import engine` disponível em notebooks/ e scripts/
```

## Uso

Os notebooks em `notebooks/` carregam resultados do registro por padrão; cada seção tem uma
chave para executar de novo (ver `notebooks/README.md`).

```bash
python scripts/run_pipeline.py --seeds 0 1 2 3 4                 # QAS, configuração padrão
python scripts/run_pipeline.py --config B1_healthy_full          # uma configuração de engine/qas/configs/
python scripts/run_pipeline.py --set data.n_train=null --set supernet.epochs=20
python scripts/run_pipeline.py --out results/qas/<pasta>         # retomar
```

Todo número citado no texto deve vir de uma execução `finished` do registro
(`results/runs/README.md`); faça commit antes de rodar algo que vá para o texto.
