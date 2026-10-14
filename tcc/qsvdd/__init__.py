"""Quantum SVDD with the pooling-free SU(4) QCNN (75 parameters) on PneumoniaMNIST.

    config       experiment constants (the Q1-Q6 grid) and base_config
    data         one-class PneumoniaMNIST splits (OCCData)
    circuit      the QCNN ansatz, Pauli readouts and QNode builders
    train        batched prediction, the SVDD loss, training and evaluation
    experiments  Experiments: train/evaluate and record every run in results/runs
    questions    one function per research question Q2-Q6
    baselines    classical one-class controls and the Keras DSVDD (Q5)
    load         read finished runs back from the registry (notebook load mode)

Code ported from qsvdd_pneumoniamnist.ipynb (now in archive/) without behavioural change:
the same config and seed reproduce the logged runs exactly.
"""
