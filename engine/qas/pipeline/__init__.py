"""QAS pipeline as importable stages sharing one PipelineCfg.

supernet -> search -> validate -> select -> tune -> train, one seed at a time; see
scripts/run_pipeline.py for the driver and pipeline/runner.py for the per-seed sequence.
The standalone scripts in scripts/qas/ are thin wrappers over these stages.
"""
