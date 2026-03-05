import sys
sys.path.insert(0, '../')

from algorithm.jointST import schedule_optimal
from algorithm.so import schedule_swap
from algorithm.mech import schedule_mech
from data_structure.chiplet import QPU
from data_structure.dag import Circuit_DAG

def get_res(circuit_type, chip_type, qubit_num):
    qasm_file = f"benchmarks/{circuit_type}_{qubit_num}.qasm"
    circuit_dag = Circuit_DAG(qasm_file)
    qpu = QPU(
        chip_type=chip_type,
        inner_chip_size={
            "square": 6,
            "hexagon": 4,
            "heavy_square": 4,
            "heavy_hexagon": 2,
        }[chip_type],
        inter_chip_array=[2, 3],
        circuit_dag=circuit_dag,
    )

    # max_depth, swap_num, ghz_length
    print(f"量子算法: {circuit_type}, 比特数量: {qubit_num}, 芯片形状：{chip_type}")
    print(f"总时间，辅助比特个数，CNOT数量，累积的噪声")
    max_depth_optimal = schedule_optimal(qpu)
    print("joint", max_depth_optimal)
    max_depth_mech = schedule_mech(qpu)
    print("mech", max_depth_mech)
    max_depth_swap = schedule_swap(qpu)
    print("swap", max_depth_swap)
    
for circuit_type in ["vqa", "qaoa", "qft", "bv"]:
    for chip_type in ["square", "hexagon", "heavy_square", "heavy_hexagon"]:
        for qubit_num in [10, 30, 50, 70, 90]:
            get_res(circuit_type, chip_type, qubit_num)
