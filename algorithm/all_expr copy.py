import sys

sys.path.insert(0, "../")

from multiprocessing import Pool, cpu_count
from algorithm.jointST import schedule_optimal
from algorithm.so import schedule_swap
from algorithm.mech import schedule_mech
from data_structure.chiplet import QPU
from data_structure.dag import Circuit_DAG


def get_res(circuit_type, chip_type, qubit_num, num_runs=10):
    results = {"joint": [], "mech": [], "swap": []}

    for i in range(num_runs):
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

        max_depth_optimal = schedule_optimal(qpu)
        max_depth_mech = schedule_mech(qpu)
        max_depth_swap = schedule_swap(qpu)

        results["joint"].append(max_depth_optimal)
        results["mech"].append(max_depth_mech)
        results["swap"].append(max_depth_swap)

    # 将结果写入文件
    with open("experiment_results.txt", "a", encoding="utf-8") as f:
        f.write(
            f"量子算法：{circuit_type}, 芯片形状：{chip_type}, 比特数量：{qubit_num}\n"
        )
        f.write(f"joint {results['joint']}\n")
        f.write(f"mech {results['mech']}\n")
        f.write(f"swap {results['swap']}\n")
        f.write("-" * 50 + "\n")  # 分隔线便于阅读



def run_experiment(args):
    circuit_type, chip_type, qubit_num = args
    try:
        get_res(circuit_type, chip_type, qubit_num, num_runs=10)
    except Exception as e:
        with open("experiment_results.txt", "a", encoding="utf-8") as f:
            f.write(
                f"Error running experiment: {circuit_type}, {chip_type}, {qubit_num}\n"
            )
            f.write(f"Error: {str(e)}\n")
            f.write("-" * 50 + "\n")


if __name__ == "__main__":
    params = []
    for circuit_type in ["vqa", "qaoa", "qft", "bv"]:
        for chip_type in ["square", "hexagon", "heavy_square", "heavy_hexagon"]:
            for qubit_num in [10, 30, 50, 70, 90]:
                params.append((circuit_type, chip_type, qubit_num))

    # 使用多进程并行执行
    num_processes = cpu_count()
    print(f"使用 {num_processes} 个进程并行执行 {len(params)} 个实验\n")

    # 清空或创建结果文件
    with open("experiment_results.txt", "w", encoding="utf-8") as f:
        f.write("量子芯片路由算法实验结果\n")
        f.write("=" * 50 + "\n")

    with Pool(processes=num_processes) as pool:
        pool.map(run_experiment, params)
