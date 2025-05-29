from qiskit import QuantumCircuit
from qiskit.visualization import plot_histogram
from qiskit_aer.primitives import SamplerV2
import numpy as np

class Circuit:
    def __init__(self, n_qubits):
        self.n_qubits = n_qubits
        self.qft()
        
    def qft(self):
        def build_qft(qubit_num) -> QuantumCircuit:
            qc = QuantumCircuit(qubit_num)
            for i in range(qubit_num):
                qc.h(i)
                for j in range(i + 1, qubit_num):
                    qc.cp(np.pi / (2 ** (j - i)), j, i)
            for i in range(qubit_num // 2):
                qc.swap(i, qubit_num - i - 1)
            return qc
        
        n_qubits = self.n_qubits
        qft_circuit = build_qft(n_qubits)
        qft_circuit.measure_all()
        sampler = SamplerV2()
        job = sampler.run([qft_circuit], shots=1024)
        job_result = job.result()
        count = job_result[0].data.meas.get_counts()
        plot_histogram(count)
        print(count)


