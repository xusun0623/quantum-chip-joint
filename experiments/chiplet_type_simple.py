import sys
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, '../')

from algorithm.so import schedule_swap
from algorithm.jointST import schedule_optimal
from algorithm.mech import schedule_mech
from data_structure.dag import Circuit_DAG
from data_structure.chiplet import QPU

REPEATS = 48
MAX_WORKERS = 48

circuit_types = ["bv", "qaoa", "qft", "vqa"]
chip_types = ["square", "hexagon", "heavy_square", "heavy_hexagon"]
qubit_num = 100
output_file_path = "output_chiplet_type_simple.txt"

with open(output_file_path, 'w') as file:
    pass

def run_single_repeat(qpu):
    result_swap = schedule_swap(qpu)
    result_mech = schedule_mech(qpu)
    result_optimal = schedule_optimal(qpu)
    return f"{result_swap}\n{result_mech}\n{result_optimal}\n"

# 组间串行遍历
for circuit_type in circuit_types:
    for chip_type in chip_types:
        is_square = (chip_type == "square")
        is_heavy_hexagon = (chip_type == "heavy_hexagon")
        
        qasm_file = f"benchmarks/{circuit_type}_{qubit_num}.qasm"
        circuit_dag = Circuit_DAG(qasm_file)
        qpu = QPU(
            chip_type=chip_type,
            inner_chip_size=(8 if is_square else (3 if is_heavy_hexagon else 5)),
            inter_chip_array=[3, 3],
            circuit_dag=circuit_dag,
            just_one_map=(circuit_type == "vqa" or circuit_type == "qft")
        )

        results = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(run_single_repeat, qpu) for _ in range(REPEATS)]
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as e:
                    results.append(f"ERROR: {e}\n\n\n")

        with open(output_file_path, 'a') as f:
            f.write(f"{qubit_num} {circuit_type} {chip_type}\n")
            for res in results:
                f.write(res)