from expr_tmp import schedule_optimal_tmp
from expr_optimal import schedule_optimal
from expr_greedy import schedule_greedy
from chiplet import QPU
from dag import Circuit_DAG

# 电路图 bv / qaoa / qft / vqa , 50 261 360 495 630
circuit_type = "vqa"
qubit_num = 50
qasm_file = f"circuits/{circuit_type}_{qubit_num}.qasm"
circuit_dag = Circuit_DAG(qasm_file)


for i in range(10):
    # chip_type - Chip指向的类型，有 "square", "hexagon", "heavy_square", "heavy_hexagon" 四种
    qpu = QPU(chip_type="heavy_hexagon", inner_chip_size=6, inter_chip_array=[
        2, 3], circuit_dag=circuit_dag, just_one_map=(circuit_type == "vqa" or circuit_type == "qft"))
    # max_depth_greedy = schedule_greedy(qpu)
    # print(f"max_depth_greedy：{max_depth_greedy}")

    def callback_function(paths: list[list[int]], qpu: QPU):
        qpu.draw_chiplet(paths)
        # print(f"回调函数被调用，结果是: {result}")
    max_depth_tmp = schedule_optimal_tmp(qpu)
    print(f"schedule_optimal_tmp：{max_depth_tmp}")
    max_depth_optimal = schedule_optimal(qpu, callback_function)
    print(f"max_depth_optimal：{max_depth_optimal}")
