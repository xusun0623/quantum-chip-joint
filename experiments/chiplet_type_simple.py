
import sys
sys.path.insert(0, '../')

from algorithm.so import schedule_swap
from algorithm.jointST import schedule_optimal
from algorithm.mech import schedule_mech
from data_structure.dag import Circuit_DAG
from data_structure.chiplet import QPU

circuit_types = ["bv", "qaoa", "qft", "vqa"]
chip_types = ["square", "hexagon", "heavy_square", "heavy_hexagon"]
qubit_num = 10


output_file_path = "output_chiplet_type_simple.txt"

with open(output_file_path, 'w') as file:
    file.write("")

for circuit_type in circuit_types:
    for chip_type in chip_types:
        qasm_file = f"benchmarks/{circuit_type}_{qubit_num}.qasm"
        circuit_dag = Circuit_DAG(qasm_file)
        is_square = circuit_type == "square"
        is_heavy_hexagon = circuit_type == "heavy_hexagon"
        qpu = QPU(
            chip_type=chip_type,
            inner_chip_size=(
                8 if is_square else (3 if is_heavy_hexagon else 5)
            ),
            inter_chip_array=[3, 3],
            circuit_dag=circuit_dag,
            just_one_map=(circuit_type == "vqa" or circuit_type == "qft")
        )

        output_file_path = "output_chiplet_type_simple.txt"

        with open(output_file_path, 'a') as file:
            file.write(f"{qubit_num} {circuit_type} {chip_type}\n")

        result_swap = schedule_swap(qpu)
        with open(output_file_path, 'a') as file:
            file.write(f"{result_swap}\n")

        result_mech = schedule_mech(qpu)
        with open(output_file_path, 'a') as file:
            file.write(f"{result_mech}\n")

        result_optimal = schedule_optimal(qpu)
        with open(output_file_path, 'a') as file:
            file.write(f"{result_optimal}\n")
