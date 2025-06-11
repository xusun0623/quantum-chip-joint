from expr_tmp import schedule_optimal_tmp
from expr_optimal import schedule_optimal
from expr_greedy import schedule_greedy
from expr_swap import schedule_swap
from chiplet import QPU
from dag import Circuit_DAG

# 算法类型 bv / qaoa / qft / vqa
# 量子比特数 50 100 261
round_num = 50  # 每50次求平均
circuit_type = ["bv", "qaoa", "qft", "vqa"]
qubit_num = [50, 100, 261]
qasm_file = f"circuits/{circuit_type}_{qubit_num}.qasm"
circuit_dag = Circuit_DAG(qasm_file)


for i in range(10):
    # chip_type - Chip指向的类型，有 "square", "hexagon", "heavy_square", "heavy_hexagon" 四种
    qpu = QPU(chip_type="square", inner_chip_size=5, inter_chip_array=[
        2, 2], circuit_dag=circuit_dag, just_one_map=(circuit_type == "vqa" or circuit_type == "qft"))
    max_depth_swap, swap_num_swap, ghz_length_swap = schedule_swap(qpu)
    print(
        f"max_depth_swap：[{max_depth_swap}, {swap_num_swap}, {ghz_length_swap}]")
    max_depth_greedy, swap_num_greedy, ghz_length_greedy = schedule_greedy(qpu)
    print(
        f"max_depth_greedy：[{max_depth_greedy}, {swap_num_greedy}, {ghz_length_greedy}]")
    max_depth_optimal, swap_num_optimal, ghz_length_optimal = schedule_optimal(
        qpu)
    print(
        f"max_depth_optimal：[{max_depth_optimal}, {swap_num_optimal}, {ghz_length_optimal}]")
    print("")
