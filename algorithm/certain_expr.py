import sys
import csv
import os

sys.path.insert(0, "../")

from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import threading
from data_structure.dag import Circuit_DAG
from data_structure.chiplet import QPU
from algorithm.mech import schedule_mech
from algorithm.so import schedule_swap
from algorithm.jointST import schedule_optimal


num_repeat = 5  # 重复次数
num_thread = 5  # 并发数

# CSV文件写入锁
csv_lock = threading.Lock()


def calculate_average(results_list):
    """计算结果列表的平均值"""
    if not results_list:
        return {}

    avg_result = {}
    keys = results_list[0].keys() if results_list else []

    for key in keys:
        values = [result[key] for result in results_list]
        avg_result[key] = sum(values) / len(values)

    return avg_result


def run_single_run(args):
    """执行单次运行的辅助函数"""
    circuit_type, chip_type, qubit_num, inner_chip_sizes = args

    qasm_file = f"benchmarks/{circuit_type}_{qubit_num}.qasm"
    circuit_dag = Circuit_DAG(qasm_file)
    qpu = QPU(
        chip_type=chip_type,
        inner_chip_size=inner_chip_sizes[chip_type],
        inter_chip_array=[2, 3],
        circuit_dag=circuit_dag,
    )

    max_depth_optimal = schedule_optimal(qpu)
    # max_depth_optimal = {
    #     "completion_time": 0,
    #     "ancilla_num": 0,
    #     "cnot_count": 0,
    #     "noise_accumulate": 0,
    #     "intra_cnot": 0,
    #     "inter_cnot": 0,
    # }

    max_depth_mech = schedule_mech(qpu)
    max_depth_swap = schedule_swap(qpu)

    return {
        "joint": max_depth_optimal,
        "mech": max_depth_mech,
        "swap": max_depth_swap
    }


def get_res(circuit_type, chip_type, qubit_num):
    results = {"joint": [], "mech": [], "swap": []}

    # 定义芯片大小映射
    inner_chip_sizes = {
        "square": 6,
        "hexagon": 4,
        "heavy_square": 4,
        "heavy_hexagon": 2,
    }

    # 准备参数列表
    args_list = [(circuit_type, chip_type, qubit_num, inner_chip_sizes)
                 for _ in range(num_repeat)]

    # 使用线程池并发执行
    with ThreadPoolExecutor(max_workers=min(num_repeat, num_thread)) as executor:
        # 提交所有任务
        futures = [executor.submit(run_single_run, arg) for arg in args_list]

        # 收集结果
        for future in as_completed(futures):
            result = future.result()
            results["joint"].append(result["joint"])
            results["mech"].append(result["mech"])
            results["swap"].append(result["swap"])

    # 计算平均值
    avg_results = {}
    for alg in ["joint", "mech", "swap"]:
        avg_results[alg] = calculate_average(results[alg])

    # 返回结果列表，用于后续保存为CSV
    output_rows = []
    for alg_name in ["joint", "mech", "swap"]:
        avg_data = avg_results[alg_name]
        row = {
            "circuit_type": circuit_type,
            "chip_type": chip_type,
            "qubit_num": qubit_num,
            "algorithm": alg_name,
            "completion_time": avg_data.get('completion_time', 0),
            "ancilla_num": avg_data.get('ancilla_num', 0),
            "cnot_count": avg_data.get('cnot_count', 0),
            "noise_accumulate": avg_data.get('noise_accumulate', 0),
            "intra_cnot": avg_data.get('intra_cnot', 0),
            "inter_cnot": avg_data.get('inter_cnot', 0)
        }
        output_rows.append(row)

    return output_rows


def run_single_experiment_and_save(circuit_type, chip_type, qubit_num, filename="experiment_results.csv"):
    """运行单个实验并立即保存到CSV"""
    try:
        rows = get_res(circuit_type, chip_type, qubit_num)

        # 获取CSV字段名
        fieldnames = [
            "circuit_type", "chip_type", "qubit_num",
            "algorithm", "completion_time", "ancilla_num",
            "cnot_count", "noise_accumulate", "intra_cnot", "inter_cnot"
        ]

        # 使用锁确保多进程安全写入
        with csv_lock:
            # 检查文件是否存在，决定是否写入表头
            write_header = not os.path.exists(filename)

            with open(filename, "a", newline='', encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

                # 只在文件为空时写入表头
                if write_header:
                    writer.writeheader()

                # 写入当前实验的所有行
                for row in rows:
                    writer.writerow(row)

        print(f"已保存实验结果: {circuit_type}, {chip_type}, {qubit_num}")
        return True

    except Exception as e:
        print(
            f"Error running experiment: {circuit_type}, {chip_type}, {qubit_num}")
        print(f"Error: {str(e)}")
        return False


def process_params_chunk(params_chunk, filename="experiment_results.csv"):
    """处理参数块中的所有实验"""
    for circuit_type, chip_type, qubit_num in params_chunk:
        run_single_experiment_and_save(
            circuit_type, chip_type, qubit_num, filename)


if __name__ == "__main__":
    params = []
    # for circuit_type in ["qft", "qaoa", "vqa", "bv"]:
    #     for chip_type in ["square", "hexagon", "heavy_square", "heavy_hexagon"]:
    #         for qubit_num in [50]:
    #             params.append((circuit_type, chip_type, qubit_num))

    for circuit_type in ["vqa", "bv", "qaoa", "qft"]:
        for chip_type in ["square"]:
            for qubit_num in [10, 30, 50, 70, 90]:
                params.append((circuit_type, chip_type, qubit_num))

    # 删除已有结果文件（如果有）
    if os.path.exists("experiment_results.csv"):
        os.remove("experiment_results.csv")

    print(f"开始执行 {len(params)} 个实验\n")

    # 每个参数组合单独处理，这样每个实验完成后都会立即写入CSV
    completed = 0
    total = len(params)

    for circuit_type, chip_type, qubit_num in params:
        run_single_experiment_and_save(
            circuit_type, chip_type, qubit_num, "experiment_results.csv")
        completed += 1
        print(f"进度: {completed}/{total} ({completed/total*100:.2f}%)")

    print(f"所有实验完成，结果已保存到 experiment_results.csv 文件中")