# Configurações de exemplo (não usadas no TCC)

`B0_healthy_n200.json`, `B1_healthy_full.json` e `B1_pneumonia_full.json` são exemplos para
`scripts/run_pipeline.py --config`. **Nenhuma pasta de `results/qas/` usada no texto foi gerada com elas.** As
execuções canônicas usam o `PipelineCfg()` padrão (8 qubits) ou os *overrides* de `notebooks/04_6qb_qas.ipynb`
(6 qubits), e cada pasta grava a configuração efetiva em `config.json`.
