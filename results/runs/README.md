# Registro de experimentos (`results/runs/`)

Cada execução de um experimento do QSVDD (`notebooks/01_qsvdd.ipynb`, via `engine.qsvdd`) grava
**um diretório autodescritivo** aqui, mais **uma linha** em `index.csv`. Cada semente concluída
do pipeline QAS (`scripts/run_pipeline.py`) também ganha uma linha (ver *Linhas do QAS* abaixo). O objetivo é rigor científico:
qualquer número citado no TCC deve ser rastreável até um artefato versionado no git,
junto com a configuração, a semente, o commit e o ambiente que o produziram.

Gerado por `engine/common/tracking.py` (registro) e `engine/common/figures.py` (figuras).

## Estrutura

```
results/runs/
  index.csv                                  <- registro consolidado, uma linha por execução
  20260914T152524_q1-baseline_s0_d9/         <- um diretório por execução
    run.json
    history.csv
    params.npy
    center.npy
    scores_test.npz
    fig_loss_val_auc.png / .pdf
    fig_roc.png / .pdf
    fig_score_hist.png / .pdf
    fig_params.png / .pdf
```

### Nome do diretório

`{AAAAMMDD}T{HHMMSS}_{nome}` acrescido de `_s{seed}` e `_d{latent_dim}` quando esses
campos estão na configuração. Em caso de colisão recebe sufixo `-2`, `-3`, … Nenhuma
execução sobrescreve outra.

## Arquivos

**`run.json`** — o registro completo da execução:

| campo | conteúdo |
| --- | --- |
| `run_id`, `name`, `question`, `tags`, `notes` | identificação; `question` é `Q1`…`Q6` |
| `status` | `running`, `finished` ou `failed` |
| `started_at`, `started_at_utc`, `duration_s` | horário local com fuso, UTC, e duração |
| `config` | **todos** os hiperparâmetros, inclusive os metadados do split (ver abaixo) |
| `metrics` | escalares: `test_auc`, `val_auc`, `val_test_gap`, `best_step`, `best_val_auc`, `final_val_auc`, `elapsed_s`; e ainda `test_auc_init` (parâmetros do passo 0, sem treino, mesmo centro), `test_auc_final` (parâmetros do último passo, sem *early stopping*), `init_loss`, `final_loss` e os diagnósticos de colapso `center_norm` (‖c‖), `latent_mean_norm` (‖média de z‖), `latent_trace_cov` (variância total dos latentes de teste), `mean_score_target`, `mean_score_anomaly` |
| `env` | commit git (+ *dirty flag*), branch, versão do Python, plataforma, host e versões de pennylane/numpy/sklearn/tensorflow/matplotlib/pandas/medmnist |
| `artifacts` | lista dos arquivos gravados |
| `parent_run` | execução cujos parâmetros foram reaproveitados (usado no Q4 e no Q6b) |
| `error` | *traceback* completo quando `status == "failed"` |

O `run.json` é escrito na abertura da execução com `status: "running"` e reescrito ao
final. Um kernel interrompido deixa um diretório **visivelmente incompleto** em vez de
desaparecer silenciosamente.

> `env.git_dirty = true` significa que o código tinha alterações não commitadas: o
> `git_sha` sozinho **não** reproduz aquele resultado. Para um número que vai ao texto
> final, faça o commit antes de rodar.

**`history.csv`** — curva de treino, uma linha por passo: `step,loss,val_auc`. A coluna
`val_auc` só é preenchida nos passos de avaliação (a cada `eval_every`), incluindo uma
linha final em `step == steps`, posterior ao último passo do otimizador.

**`params.npy`** — vetor de 75 parâmetros treinados (o *checkpoint* selecionado pela AUC
de validação, não o do último passo). **`params_final.npy`** — os parâmetros do último
passo, antes da seleção por *early stopping*.

**`center.npy`** — o centro `c` da hiperesfera SVDD (média dos vetores latentes de uma
subamostra, calculada na inicialização, ou o vetor nulo quando
`cfg.use_data_driven_center` é `False`, como no artigo original; ver Q6).

**`scores_test.npz`** — `scores` (distância quadrática ao centro) e `y_true`. Permite
refazer ROC, histogramas e análises de limiar **sem retreinar**.

**`fig_*.png` / `fig_*.pdf`** — as quatro figuras padrão, sempre nos dois formatos: PNG
(`dpi=300`) para inspeção e PDF vetorial para o LaTeX.

| figura | conteúdo |
| --- | --- |
| `fig_loss_val_auc` | custo SVDD (eixo esquerdo) contra AUC de validação (direito); justifica a parada antecipada |
| `fig_roc` | curva ROC com a AUC na legenda |
| `fig_score_hist` | distribuição dos escores por **classe verdadeira** |
| `fig_params` | os 75 parâmetros separados nos cinco blocos SU(4) |

Execuções sem treino (Q4) não têm curva de custo; execuções de resumo gravam no lugar
uma tabela `*.csv` e a figura do respectivo sweep.

## `index.csv`

Uma linha por execução. Colunas fixas primeiro — `run_id, timestamp, name, question,
status, duration_s, git_sha, git_dirty, tags, notes, parent_run` — depois toda chave de
configuração com prefixo **`cfg.`** e toda métrica com prefixo **`m.`** (os prefixos
evitam colisão entre um hiperparâmetro e uma métrica de mesmo nome).

O esquema **cresce sozinho**: uma execução nova que introduza um campo inédito ganha uma
coluna, e as linhas antigas ficam vazias nela sem perder nada. A escrita é atômica.

```python
from engine.common import tracking as xlog

df = xlog.load_index()
df[df.question == "Q2"][["run_id", "cfg.latent_dim", "m.test_auc_final"]]

# média +/- desvio sobre as sementes, no latent_dim padrão
q1 = df[(df.name == "multiseed") & (df["cfg.latent_dim"] == 9)]
q1["m.test_auc_final"].agg(["mean", "std", "count"])

xlog.load_run("20260914T152524_q1-baseline_s0_d9")   # o run.json completo
```

> Sem travas de arquivo: não rode dois kernels gravando no mesmo `index.csv`
> simultaneamente.

### Qual AUC é a reportada (protocolo de 2026-11-10)

`m.test_auc_final` (parâmetros do **último passo**) é a métrica reportada do QSVDD. `m.test_auc` é o
*checkpoint* escolhido pela AUC de validação, que usa os rótulos da classe anômala: um protocolo de
uma classe não os tem, então ele fica só como diagnóstico (ver `engine.qsvdd.config.MODEL_SELECTION`).
Execuções a partir dessa data gravam também `scores_test_final.npy`; para as anteriores,
`engine.qsvdd.load.final_scores` recalcula os escores a partir de `params_final.npy`. No DSVDD clássico
(`q5-dsvdd`), que não tem parada antecipada, `m.test_auc = m.test_auc_final`. A QAS mantém a parada
antecipada pela perda de validação calculada **só com a classe normal**, que não usa rótulos de anomalia.

As antigas linhas `status = "legacy"` (números de notas do projeto, sem artefatos) foram removidas do
índice em 2026-11-10: só execuções com artefatos sustentam o texto.

### Centro por *batch* (prefixos `cb-` e `6q-cb-`, 2026-11-17)

Execuções de `train_qsvdd(batch_center=True)`, lançadas por `scripts/run_centro_batch.py` e lidas pelos
notebooks 07 (8q) e 08 (6q). Cada passo treina contra a média dos latentes do próprio *batch*, e todo
conjunto de parâmetros pontuado (passo 0, *checkpoints*, passo final) é pontuado contra c\* = média dos
latentes de **todo** o treino sob esses parâmetros (`center_final.npy`, `cfg.center_mode = "batch"`). Mesma
semente = mesmos parâmetros iniciais e *minibatches* das execuções de referência (`""` / `6q-`). As
`*-refit-final` são só inferência: os parâmetros finais de uma referência (`parent_run`, `cfg.refit_of`)
repontuados contra c\* (no Q3, c\* sobre o subconjunto treinado, `cfg.n_train`). Os resumos `cb-q2-summary` /
`cb-q3-summary` gravam `cfg.seed` padrão; a semente dos pontos está em cada ponto.

### Linhas do QAS (`question = "QAS"`)

Uma linha por (pasta de pipeline, semente), com `name = "qas-pipeline"`, gravada pelo processo
principal de `scripts/run_pipeline.py` (os *workers* nunca escrevem o índice; uma semente retomada
que já está registrada não é duplicada). O diretório da execução só contém `run.json`: os artefatos
ficam na pasta do pipeline, indicada em `cfg.pipeline_dir` (em `results/qas/`). As colunas comuns ao
QSVDD (`cfg.normal_label`, `cfg.target_class`, `cfg.n_train`, `cfg.n_params`, `m.test_auc`) permitem
filtrar os dois pipelines do mesmo jeito; o restante do `PipelineCfg` vem achatado como
`cfg.<seção>.<campo>`.

Linhas com `status = "imported"` são a linha de base de 5 sementes de 2026-09-30, produzida antes do
pacote `engine` (commit `6704684`) e registrada por `scripts/import_qas_baseline.py` a partir do seu
`summary.csv`; a coluna `provenance` diz isso. Os parâmetros finais dela reproduzem as AUCs
registradas (`engine.qas.inference.test_scores` confere).

## Convenção de classes (importante)

O MedMNIST rotula o PneumoniaMNIST com `0 = normal` e `1 = pneumonia`. Aqui
`NORMAL_LABEL = 1`, ou seja, **a pneumonia é a classe alvo** na qual o modelo treina, e os
raios-X **normais** são a anomalia. Isso é intencional: pneumonia é a classe majoritária
(3494 imagens de treino contra 1214). A direção oposta (treino nos raios-X saudáveis) está no
registro com o prefixo `healthy-` (8 qubits) e `6q-healthy-` (6 qubits).

Portanto, em todo registro:

- `cfg.target_class = "pneumonia"`, `cfg.anomaly_class = "normal"`
- `y_true == 1` em `scores_test.npz` é o raio-X **normal** (a anomalia)
- `cfg.n_test_target = 390` (pneumonia), `cfg.n_test_anomaly = 234` (normal)
- uma AUC reportada responde *"quão bem um raio-X normal é ranqueado como anômalo?"*;
  como rastreador de pneumonia o escore teria o sinal invertido

Esses campos são gravados a partir da contagem real dos splits, então o registro é
autoritativo mesmo onde a impressão de alguma célula ainda usa a redação oposta.

## Diretórios legados (congelados)

- `results/pneumoniamnist/`, `results/breastmnist/` — saída do antigo `archive/qsvdd.ipynb`:
  triplas com timestamp e um `auc.txt` que é uma lista de percentuais **sem metadados**
  (seis entradas para onze execuções; já não é possível casar número e execução).
- `results/plots/` — figuras nomeadas só por `b{BATCH_SIZE}_s{STEPS}`, sobrescritas a
  cada execução.

Ambos ficam preservados como histórico. Resultados novos vão para `results/runs/`.
