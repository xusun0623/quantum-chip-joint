# coding=utf-8

import sys
sys.path.insert(0, '../')

import qiskit.qasm3
from algorithm.jointST import schedule_optimal
from algorithm.mech import schedule_mech
from algorithm.so import schedule_swap
from data_structure.chiplet import QPU
from data_structure.dag import Circuit_DAG
from qiskit import QuantumCircuit
import qiskit
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

REPEATS = 10
MAX_WORKERS = 10

circuit_type = ["bv", "qaoa", "qft", "vqa"]
qubit_num = [20, 60, 100, 140, 180]
chiplet_type = ["square"]

chiplet_size = [
    {"square": 8, "hexagon": 5, "heavy_square": 5, "heavy_hexagon": 3},
    {"square": 8, "hexagon": 5, "heavy_square": 5, "heavy_hexagon": 3},
    {"square": 8, "hexagon": 5, "heavy_square": 5, "heavy_hexagon": 3},
    {"square": 8, "hexagon": 5, "heavy_square": 5, "heavy_hexagon": 3},
    {"square": 8, "hexagon": 5, "heavy_square": 5, "heavy_hexagon": 3},
]

chiplet_array = [
    {"square": [3, 3], "hexagon": [3, 3],
        "heavy_square": [3, 3], "heavy_hexagon": [3, 3]},
    {"square": [3, 3], "hexagon": [3, 3],
        "heavy_square": [3, 3], "heavy_hexagon": [3, 3]},
    {"square": [3, 3], "hexagon": [3, 3],
        "heavy_square": [3, 3], "heavy_hexagon": [3, 3]},
    {"square": [3, 3], "hexagon": [3, 3],
        "heavy_square": [3, 3], "heavy_hexagon": [3, 3]},
    {"square": [3, 3], "hexagon": [3, 3],
        "heavy_square": [3, 3], "heavy_hexagon": [3, 3]},
]

output_file_path = "output_circuit_depth_simple.txt"

# 全局写锁
file_lock = threading.Lock()

def single_run(num_idx, num_item, circuit_type_item, chiplet_type_item):
    """执行单次实验并返回结果字符串（不写文件）"""
    qasm_file = f"benchmarks/{circuit_type_item}_{num_item}.qasm"
    ccc = qiskit.qasm3.load("../" + qasm_file)
    circuit_depth = ccc.depth()
    circuit_dag = Circuit_DAG(qasm_file)
    inner_chip_size = chiplet_size[num_idx][chiplet_type_item]
    inter_chip_array = chiplet_array[num_idx][chiplet_type_item]
    total_count = {
        "swap": [],
        "greedy": [],
        "optimal": [],
    }
    just_one_map_flag = (circuit_type_item == "vqa" or circuit_type_item == "qft")
    qpu = QPU(
        chip_type=chiplet_type_item,
        inner_chip_size=inner_chip_size,
        inter_chip_array=inter_chip_array,
        circuit_dag=circuit_dag,
        just_one_map=just_one_map_flag
    )
    for func_idx, func in enumerate([schedule_swap, schedule_mech, schedule_optimal]):
        expr_res = func(qpu)
        arr = ["swap", "greedy", "optimal"]
        total_count[arr[func_idx]].append(expr_res)

    return f"{num_item} {circuit_type_item} {chiplet_type_item} {inner_chip_size} {inter_chip_array} d:{circuit_depth} {total_count}\n"

def run_group_multi_times(num_idx, num_item, circuit_type_item, chiplet_type_item):
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(single_run, num_idx, num_item, circuit_type_item, chiplet_type_item) for _ in range(REPEATS)]
        results = []
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as e:
                print(f"Error in group ({num_item}, {circuit_type_item}, {chiplet_type_item}): {e}")
    
    with file_lock:
        with open(output_file_path, 'a') as f:
            f.writelines(results)

# 清空输出文件
with open(output_file_path, 'w') as f:
    f.write("")

# 组间串行：外层循环
for num_idx, num_item in enumerate(qubit_num):
    for circuit_type_item in circuit_type:
        for chiplet_type_item in chiplet_type:
            print(f"Running group: ({num_item}, {circuit_type_item}, {chiplet_type_item})")
            run_group_multi_times(num_idx, num_item, circuit_type_item, chiplet_type_item)
