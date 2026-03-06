import sys
sys.path.insert(0, '../')

from algorithm.so import schedule_swap
from algorithm.jointST import schedule_optimal
from algorithm.mech import schedule_mech

from data_structure.chiplet import QPU
from data_structure.dag import Circuit_DAG

circuit_type = "qaoa"
chip_type = "square"
qubit_num = 10

qasm_file = f"benchmarks/{circuit_type}_{qubit_num}.qasm"

circuit_dag = Circuit_DAG(qasm_file) # 加载电路

# "square", "hexagon", "heavy_square", "heavy_hexagon"
is_heavy_hexagon = circuit_type == "heavy_hexagon"
qpu = QPU(
    chip_type=chip_type,
    inner_chip_size=5,
    inter_chip_array=[3, 3] if is_heavy_hexagon else [2, 2],
    circuit_dag=circuit_dag,
    just_one_map=(circuit_type == "vqa" or circuit_type == "qft")
)

# max_depth, swap_num, ghz_length
print(f"量子算法: {circuit_type}, 比特数量: {qubit_num}, 芯片形状：{chip_type}")

max_depth_greedy = schedule_swap(qpu)
print(f"总时间，辅助比特个数，CNOT数量，累积的噪声")
print(f"SWAP的深度：{max_depth_greedy}")

max_depth_greedy = schedule_optimal(qpu)
print(f"总时间，辅助比特个数，CNOT数量，累积的噪声")
print(f"SWAP的深度：{max_depth_greedy}")

max_depth_greedy = schedule_mech(qpu)
print(f"总时间，辅助比特个数，CNOT数量，累积的噪声")
print(f"SWAP的深度：{max_depth_greedy}")
