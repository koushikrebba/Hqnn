import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch.nn as nn
from qiskit.circuit.library import RealAmplitudes
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import Estimator as AerEstimator
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector

class QuantumNeuralNetwork(nn.Module):
    def __init__(self, feature_map, n_qubits):
        super().__init__()

        ansatz = RealAmplitudes(n_qubits, reps=1)
        circuit = feature_map.compose(ansatz)

        # ✅ OBSERVABLE MUST BE A LIST
        observables = [
            SparsePauliOp.from_list(
                [("Z" + "I" * (n_qubits - 1), 1.0)]
            )
        ]

        estimator = AerEstimator()

        qnn = EstimatorQNN(
            circuit=circuit,
            input_params=feature_map.parameters,
            weight_params=ansatz.parameters,
            observables=observables,   # ✅ LIST, not single object
            estimator=estimator
        )

        self.qnn = TorchConnector(qnn)

    def forward(self, x):
        return self.qnn(x)
