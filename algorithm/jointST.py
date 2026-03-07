from copy import deepcopy
import queue
import random
import time

import numpy as np
from data_structure.chiplet import QPU
from utils.tool import find_first_dag_node_by_id, remove_root_node_from_dag, extract_first_layer
import networkx as nx
from docplex.mp.model import Model
import math


# 总时间，辅助比特个数，CNOT数量，累积的噪声


def select_path_for_given_CNOTs(qpu: QPU, cnots: list[list], dag_ids: list[int]):
    ''' For the batch of given CNOTs, select the sole path '''
    '''针对给定的一批CNOT门，选择唯一的路径'''
    '''传出：一批路径、对应的dag节点ID'''
    '''示例：[[0,3,5,7,9], [1,2,5,6]...], [3,6...]'''

    start_time = time.time()

    candidate_paths = []

    max_candidate_num = 5
    noise_aware_ratio = 0.8  # the ratio of high-fidelity path
    split_num = int(max_candidate_num * noise_aware_ratio)

    for cnot in cnots:
        tmp = qpu.get_k_path_with_qubit_id(
            source_qubit=cnot[0],
            target_qubit=cnot[1],
            k=max_candidate_num,
        )
        candidate_paths.append(tmp)

    # 对每组候选路径，计算累积噪声并保留噪声最小的4条
    filtered_candidate_paths = []
    for cnot_idx, paths in enumerate(candidate_paths):
        path_noises = []
        for path in paths:
            noise = 0.0
            for i in range(len(path) - 1):
                noise += qpu.get_link_noise(path[i], path[i+1])
            path_noises.append((noise, path))

        path_noises.sort(key=lambda x: x[0])
        top_paths = [p for _, p in path_noises[:split_num]]
        filtered_candidate_paths.append(top_paths)

    candidate_paths = filtered_candidate_paths
    max_candidate_num = split_num

    start_time_1 = time.time()

    cnot_length = len(cnots)
    conflict_graph = nx.Graph()

    for i in range(cnot_length):
        for j in range(max_candidate_num):
            conflict_graph.add_node((i, j))  # 使用 cnot索引 和 candidate索引 作为节点
            conflict_graph.nodes[
                (i, j)
            ]['weight'] = qpu.circuit_dag.dag_nx.nodes[dag_ids[i]]["time_weight"]

    model = Model(name="select_max_weight")

    x_dim = [
        (i, j) for i in range(cnot_length) for j in range(max_candidate_num)
    ]
    x = model.continuous_var_dict(x_dim, name="x", lb=0, ub=1)

    # 组内互斥
    for i in range(cnot_length):
        sum_expr = model.linear_expr()
        for j in range(max_candidate_num):
            sum_expr += x[i, j]
        model.add_constraint(sum_expr <= 1)

    # 构造冲突图，可以并行，忽略时间
    for i in range(cnot_length):
        for j in range(max_candidate_num):
            for _i in range(i, cnot_length):
                for _j in range(max_candidate_num):
                    if (i != _i or j != _j):
                        path = candidate_paths[i][j]
                        _path = candidate_paths[_i][_j]
                        if (is_two_path_conflict(path, _path)):
                            conflict_graph.add_edge((i, j), (_i, _j))
                            model.add_constraint(x[i, j] + x[_i, _j] <= 1)

    objective_expr = model.linear_expr()

    # Define a weight consisting of critical path length & noise
    for i in range(cnot_length):
        for j in range(max_candidate_num):
            w_ij = conflict_graph.nodes[(i, j)]['weight']
            _lambda = 0.2
            accumulated_noise = 0
            path = candidate_paths[i][j]
            for _path_idx in range(len(path)-1):
                _path_node = path[_path_idx]
                _path_node_next = path[_path_idx+1]
                accumulated_noise += qpu.get_link_noise(
                    _path_node, _path_node_next)
            w_ij += _lambda * (1 - accumulated_noise)

            objective_expr += x[i, j] * w_ij

    model.maximize(objective_expr)

    selected_paths = []
    selected_dag_nodes = []

    start_time_2 = time.time()
    sol = model.solve()
    end_time = time.time()
    time_optimal = end_time - start_time_2 + \
        (start_time_1 - start_time)/len(cnots)
    # print(f"time_optimal：{end_time - start_time_2 + start_time_1 - start_time}")

    if sol:
        while conflict_graph.number_of_nodes() > 0:
            max_ij_x = -1
            max_ij = (0, 0)
            for i in range(cnot_length):
                for j in range(max_candidate_num):
                    if (not conflict_graph.has_node((i, j))):
                        continue
                    tmp_multiple = x[i, j].solution_value * \
                        conflict_graph.nodes[(i, j)]['weight']
                    if tmp_multiple > max_ij_x:
                        max_ij_x = tmp_multiple
                        max_ij = (i, j)

            # 移除该节点以及与该节点冲突的所有节点
            neighbors = list(conflict_graph.neighbors(max_ij))
            conflict_graph.remove_node(max_ij)
            for __tmp in neighbors:
                conflict_graph.remove_node(__tmp)

            # 将最大的加入路径列表
            selected_paths.append(candidate_paths[max_ij[0]][max_ij[1]])
            selected_dag_nodes.append(dag_ids[max_ij[0]])

    # print(selected_paths)  # 打印选中的路径

    return selected_paths, selected_dag_nodes, time_optimal


def get_pre_max_time_by_dag_node_id(final_time_dag_optimal: nx.DiGraph, dag_node_id):
    ''' Get the max pre time, and the next operation is based on this time  '''
    max_pre_time = 0
    for pre in final_time_dag_optimal.predecessors(dag_node_id):
        _slack_time_weight = 0
        need_consider_process_done = True
        if final_time_dag_optimal.has_edge(pre, dag_node_id):
            if "slack_time_weight" in final_time_dag_optimal[pre][dag_node_id]:
                _slack_time_weight = final_time_dag_optimal[pre][dag_node_id]["slack_time_weight"]
            if "can_ignore_process_done_on_this_edge" in final_time_dag_optimal[pre][dag_node_id]:
                if final_time_dag_optimal[pre][dag_node_id]["can_ignore_process_done_on_this_edge"]:
                    need_consider_process_done = False
        max_pre_time = max(
            max_pre_time,
            final_time_dag_optimal.nodes[pre]["process_done_time"] if need_consider_process_done else 0,
            final_time_dag_optimal.nodes[pre]["process_start_time"] +
            _slack_time_weight
        )
    final_time_dag_optimal.nodes[dag_node_id]["process_start_time"] = max_pre_time
    return max_pre_time


class SwapPlan:
    def __init__(
        self,
        source_qubits: list,
        target_qubits: list,
        steps: list[list],
        dag_node_id: int = -1,
    ):
        self.source_qubits = source_qubits
        self.target_qubits = target_qubits
        self.steps = steps
        self.dag_node_id = dag_node_id


# Evaluate this SWAP plan by:
#   1. The distance of the total Manhattan Distance of next batch CNOT's qubit pair
#   2. The impacted node count of the according Circuit DAG
#   3. The accumulated noise
def evaluate_a_swap_plan(qpu: QPU, tmp_dag_optimal: nx.DiGraph, swap_plan: SwapPlan):
    ''' 
    metrics = {
        "distance": 0,
        "criticality": 0,
        "noise": 0,
    } 
    '''
    # Cost 1: Manhattan Distance
    # Cost 2: Criticality in the DAG
    # Cost 3: Noise => SWAP * 3
    ''' qpu, tmp_dag_optimal, swap_plan '''
    tmp_qpu: QPU = deepcopy(qpu)
    copy_tmp_dag_optimal: nx.DiGraph = deepcopy(tmp_dag_optimal)
    _cnots_in_window, _tmp_dag_with_attrs, _dag_node_id_in_window, _has_remaining_cnot = extract_first_layer(
        copy_tmp_dag_optimal)
    copy_tmp_dag_optimal.remove_nodes_from(_dag_node_id_in_window)
    # Extract the Second Layer
    cnots_in_window, tmp_dag_with_attrs, dag_node_id_in_window, has_remaining_cnot = extract_first_layer(
        copy_tmp_dag_optimal)

    # 一些cost指标
    metrics = {
        "distance": 0,
        "criticality": 0,
        "noise": 0,
    }

    before_distance = 0
    after_distance = 0

    for i in cnots_in_window:
        path = tmp_qpu.get_shortest_path_by_logic_id(i[0], i[1])
        before_distance += len(path)

    # 执行 swap_plan
    for idx, item in enumerate(swap_plan.steps):
        for j in range(len(item) - 1):
            _i = item[j]
            _j = item[j+1]
            if (tmp_qpu.map_plan[_i] != None or tmp_qpu.map_plan[_j] != None):
                metrics["noise"] += qpu.get_link_noise(_i, _j) * 3
            tmp_qpu.swap_qubit(item[j], item[j+1])
            # Calculate the criticality
            if (tmp_qpu.map_plan[_i] != None):
                lid = tmp_qpu.map_plan[_i]
                dag_node_id = find_first_dag_node_by_id(tmp_dag_optimal, lid)
                if (dag_node_id != -1):
                    metrics["criticality"] += len(
                        nx.descendants(tmp_dag_optimal, dag_node_id))
            if (tmp_qpu.map_plan[_j] != None):
                lid = tmp_qpu.map_plan[_j]
                dag_node_id = find_first_dag_node_by_id(tmp_dag_optimal, lid)
                if (dag_node_id != -1):
                    metrics["criticality"] += len(
                        nx.descendants(tmp_dag_optimal, dag_node_id))

    for i in cnots_in_window:
        path = tmp_qpu.get_shortest_path_by_logic_id(i[0], i[1])
        after_distance += len(path)

    metrics["distance"] = after_distance - before_distance
    # Return the cost

    return metrics


# Generate a SWAP plan by:
#   1. QPU & qubit layout
#   2. A batch of CNOTs and their paths
#   3. Circuit DAG, Time DAG
def generate_swap_plans(qpu: QPU, cnot_paths, occupied_qubits) -> list[SwapPlan]:
    ''' Generate SWAP plans for a batch of CNOTs '''
    ''' return a list of SwapPlan '''
    # 1. Traverse the CNOT paths
    # 2. Identify the blocked computation qubits
    # 3. Find an auxiliary qubit to move here
    # 4. Ban this auxiliary qubit

    swap_plans: list[SwapPlan] = []

    for _random in range(5):

        tmp_occupied_qubits: list = deepcopy(occupied_qubits)

        # A swap plan
        source_qubits: list[int] = []
        target_qubits: list[int] = []
        swap_steps: list[list[int]] = []

        for cnot_path in cnot_paths:
            visited_path_qubits = set()
            visited_path_qubits.add(cnot_path[0])

            for path_qubit in cnot_path[1:-1]:
                visited_path_qubits.add(path_qubit)
                if qpu.map_plan[path_qubit] is not None:
                    # 穿过计算比特，找到附近的比特，移过来
                    visited = set()
                    visited.add(path_qubit)
                    bfs_queue = queue.Queue()
                    # (当前节点, 到达该节点的路径)
                    bfs_queue.put((path_qubit, [path_qubit]))

                    candidate_idle_paths = []  # 存储最多3个 (node_id, path)

                    found_path = None

                    # 随机选 Candidate Auxiliary Qubit
                    while not bfs_queue.empty() and len(candidate_idle_paths) < 3:
                        cur_node_id, cur_path = bfs_queue.get()

                        # 找到空闲物理比特
                        if qpu.map_plan[cur_node_id] is None and cur_node_id not in tmp_occupied_qubits:
                            candidate_idle_paths.append(
                                [cur_node_id, cur_path])

                        for neighbor in qpu.merged_graph.neighbors(cur_node_id):
                            if (neighbor not in visited) and (neighbor not in visited_path_qubits) and (neighbor not in tmp_occupied_qubits):
                                visited.add(neighbor)
                                bfs_queue.put(
                                    (neighbor, cur_path + [neighbor]))

                    if candidate_idle_paths:
                        chosen_node, chosen_path = random.choice(
                            candidate_idle_paths)
                        source_qubits.append(chosen_path[-1])   # 空闲比特
                        target_qubits.append(chosen_path[0])   # 被占的中间比特
                        swap_steps.append(chosen_path[::-1])   # 移动路径（反向）
                        tmp_occupied_qubits.append(chosen_node)  # 标记为已用

        swap_plans.append(
            SwapPlan(
                source_qubits=source_qubits,
                target_qubits=target_qubits,
                steps=swap_steps
            )
        )

    return swap_plans

# def evaluate_a_shrink(qpu: QPU, lqid, tmp_dag_optimal, ):


def optimize_ghz(
    cnot_paths,
    qpu: QPU,
    final_time_dag_optimal,
    tmp_dag_optimal: nx.DiGraph,
    dag_node_ids,
    expr_metrics,  # ancilla_num, cnot_count, noise_accumulate
    occupied_qubits,  # 被占用的qubits，不能拿来构建GHZ的
):
    swap_plan: SwapPlan = SwapPlan(
        source_qubits=[],
        target_qubits=[],
        steps=[]
    )
    ''' If can reduce the next batch Manhattan Distance, then do it '''
    # cnot_paths -> shorter cnot_paths
    cost_tmp_dag: nx.DiGraph = deepcopy(tmp_dag_optimal)
    for idx, path in enumerate(cnot_paths):
        dag_node_id = dag_node_ids[idx]
        next_nodes = list(tmp_dag_optimal.successors(dag_node_id))
        shrink_left = 0
        shrink_right = 0
        for node_id in next_nodes:
            cnot = tmp_dag_optimal.nodes[node_id]["label"]
            c1, c2 = cnot[0], cnot[1]
            q1 = qpu.map_plan[path[0]]
            q2 = qpu.map_plan[path[-1]]
            if (q1 == c1):
                # q1 -> c2 distance
                c2_pos = qpu.get_physical_id_by_logical_id(c2)
                dist1 = qpu.get_shortest_path(path[0], c2_pos)
                dist2 = qpu.get_shortest_path(path[1], c2_pos)
                dist3 = qpu.get_shortest_path(path[2], c2_pos)
                if dist2 < dist1:
                    shrink_left += 1
                if dist3 < dist2:
                    shrink_left += 1
            if (q1 == c2):
                # q1 -> c1 distance
                c1_pos = qpu.get_physical_id_by_logical_id(c1)
                dist1 = qpu.get_shortest_path(path[0], c1_pos)
                dist2 = qpu.get_shortest_path(path[1], c1_pos)
                dist3 = qpu.get_shortest_path(path[2], c1_pos)
                if dist2 < dist1:
                    shrink_left += 1
                # if dist3 < dist2:
                #     shrink_left += 1
            if (q2 == c1):
                # q2 -> c2 distance
                c2_pos = qpu.get_physical_id_by_logical_id(c2)
                dist1 = qpu.get_shortest_path(path[-1], c2_pos)
                dist2 = qpu.get_shortest_path(path[-2], c2_pos)
                dist3 = qpu.get_shortest_path(path[-3], c2_pos)
                if dist2 < dist1:
                    shrink_right += 1
                if dist3 < dist2:
                    shrink_right += 1
            if (q2 == c2):
                # q2 -> c1 distance
                c1_pos = qpu.get_physical_id_by_logical_id(c1)
                dist1 = qpu.get_shortest_path(path[-1], c1_pos)
                dist2 = qpu.get_shortest_path(path[-2], c1_pos)
                dist3 = qpu.get_shortest_path(path[-3], c1_pos)
                if dist2 < dist1:
                    shrink_right += 1
                # if dist3 < dist2:
                #     shrink_right += 1
        if shrink_left > 0:
            shrink_left = 2 if shrink_left > 2 else shrink_left
            swap_plan.source_qubits.append(path[0])
            swap_plan.target_qubits.append(
                path[shrink_left])
            swap_plan.steps.append(
                path[:(shrink_left+1)]
            )
            cnot_paths[idx] = path[shrink_left:]
        if shrink_right > 0:
            shrink_right = 2 if shrink_right > 2 else shrink_right
            swap_plan.source_qubits.append(path[-1])
            swap_plan.target_qubits.append(
                path[-shrink_right-1])
            swap_plan.steps.append(
                path[-(shrink_right+1):]
            )
            cnot_paths[idx] = path[:-(shrink_right+1)]
    for step in swap_plan.steps:
        for i in range(len(step)-1):
            qpu.swap_qubit(step[i], step[i+1])
            tmp_noise = qpu.get_link_noise(step[i], step[i+1])
            if (tmp_noise > 0.05):
                expr_metrics["inter_cnot"] += 3
            else:
                expr_metrics["intra_cnot"] += 3
            expr_metrics["noise_accumulate"] += tmp_noise * 3
            expr_metrics["cnot_count"] += 3


def determine_swap_plan(
    plans: list[SwapPlan],
    cnot_paths,
    qpu,
    final_time_dag_optimal,
    tmp_dag_optimal,
    dag_node_id,
    expr_metrics,  # ancilla_num, cnot_count, noise_accumulate
    occupied_qubits: list,  # 被占用的qubits，不能拿来构建GHZ的
):
    if not plans:
        return None

    # Step 1: 评估所有 plans 的 metrics
    all_metrics = []
    for plan in plans:
        metrics = evaluate_a_swap_plan(qpu, tmp_dag_optimal, plan)
        all_metrics.append(metrics)

    # Step 2: 提取各指标的最大值用于归一化（避免除零）
    distances = [m["distance"] for m in all_metrics]
    criticalities = [m["criticality"] for m in all_metrics]
    noises = [m["noise"] for m in all_metrics]

    max_dist = max(distances) if max(distances) > 0 else 1
    max_crit = max(criticalities) if max(criticalities) > 0 else 1
    max_noise = max(noises) if max(noises) > 0 else 1

    # Step 3: 归一化并计算总成本
    min_total_cost = float('inf')
    min_cost_idx = -1

    for idx, m in enumerate(all_metrics):
        norm_dist = m["distance"] / max_dist
        norm_crit = m["criticality"] / max_crit
        norm_noise = m["noise"] / max_noise

        w1, w2, w3 = 0.5, 0.2, 0.4

        total_cost = w1 * norm_dist + w2 * norm_crit + w3 * norm_noise

        if total_cost < min_total_cost:
            min_total_cost = total_cost
            min_cost_idx = idx

    return plans[min_cost_idx]


def get_conflict_dag_node_ids(
    qpu: QPU,
    conflict_dag_node_ids,
    tmp_dag_optimal: nx.DiGraph,
    dag_node_id,
    cnot_path,
):
    # conflict_dag_node_ids
    conflict_dag_node_ids_tmp = []
    for i in conflict_dag_node_ids:
        cnot = tmp_dag_optimal.nodes[i]["label"]
        path = qpu.get_shortest_path_by_logic_id(cnot[0], cnot[1])
        if is_two_path_conflict(cnot_path, path):
            conflict_dag_node_ids_tmp.append(i)
    # print(conflict_dag_node_ids_tmp)
    return conflict_dag_node_ids_tmp


def optimize_for_tree_ghz(
    cnot_path,
    qpu: QPU,
    final_time_dag_optimal: nx.DiGraph,
    tmp_dag_optimal: nx.DiGraph,
    dag_node_id,
    expr_metrics,  # ancilla_num, cnot_count, noise_accumulate
):
    gather_cnots = []
    tmp_node = deepcopy(dag_node_id)
    tmp_cnot = tmp_dag_optimal.nodes[dag_node_id]["label"]
    to_remove_node = []
    while True:
        has_found = False
        successors = tmp_dag_optimal.successors(tmp_node)
        for i in successors:
            if (len(list(tmp_dag_optimal.predecessors(i))) == 1 and len(to_remove_node) < 2):
                has_found = True
                gather_cnots.append(tmp_dag_optimal.nodes[i]["label"])
                tmp_node = i
                to_remove_node.append(i)
        if not has_found:
            break
    
    if(len(to_remove_node) == 0):
        return

    final_logic_qubits = []
    for cnot in gather_cnots:
        final_logic_qubits.append(sum(set(cnot) - set(tmp_cnot)))

    final_path = deepcopy(cnot_path)
    for i in final_logic_qubits:
        j = qpu.get_physical_id_by_logical_id(i)
        len_min = 100000
        tmp_min_path = []
        for k in final_path:
            len_it = qpu.get_shortest_path(j, k)
            if (len_min > len(len_it)):
                len_min = len(len_it)
                tmp_min_path = len_it
        final_path = final_path + tmp_min_path

        expr_metrics["ancilla_num"] += len(tmp_min_path) - 1
        expr_metrics["cnot_count"] += len(tmp_min_path)

        for idx in range(len(tmp_min_path) - 2):
            link_0 = tmp_min_path[idx]
            link_1 = tmp_min_path[idx+1]
            tmp_noise = qpu.get_link_noise(link_0, link_1)
            expr_metrics["noise_accumulate"] += tmp_noise
            if (tmp_noise > 0.05):
                expr_metrics["inter_cnot"] += 1
            else:
                expr_metrics["intra_cnot"] += 1
    
    max_pre_time = get_pre_max_time_by_dag_node_id(final_time_dag_optimal, dag_node_id)
    
    final_time_dag_optimal.nodes[to_remove_node[-1]]["process_done_time"] = max_pre_time + len(final_path) - (len(final_logic_qubits) + 1)
    
    tmp_dag_optimal.remove_nodes_from(to_remove_node)

        


def ghz_to_satisfy_cnot(
    cnot_paths,
    qpu: QPU,
    final_time_dag_optimal: nx.DiGraph,
    tmp_dag_optimal,
    dag_node_ids,
    expr_metrics,  # ancilla_num, cnot_count, noise_accumulate
    occupied_qubits: list,  # 被占用的qubits，不能拿来构建GHZ的
    conflict_dag_node_ids,
):
    ''' Use GHZ state to satisfy CNOTs '''

    # Optimize GHZ building by SWAPs
    optimize_ghz(
        cnot_paths,
        qpu,
        final_time_dag_optimal,
        tmp_dag_optimal,
        dag_node_ids,
        expr_metrics,  # ancilla_num, cnot_count, noise_accumulate
        occupied_qubits,  # 被占用的qubits，不能拿来构建GHZ的
    )

    # Generate swap plans
    plans: list[SwapPlan] = generate_swap_plans(
        qpu,
        cnot_paths,
        occupied_qubits
    )

    ultimate_plan: SwapPlan = determine_swap_plan(
        plans,
        cnot_paths,
        qpu,
        final_time_dag_optimal,
        tmp_dag_optimal,
        dag_node_ids,
        expr_metrics,  # ancilla_num, cnot_count, noise_accumulate
        occupied_qubits,  # 被占用的qubits，不能拿来构建GHZ的
    )

    # Execute the ultimate swap plan
    for step in ultimate_plan.steps:
        for i in range(len(step)-1):
            qpu.swap_qubit(step[i], step[i+1])
            expr_metrics["cnot_count"] += 3
            tmp_noise = qpu.get_link_noise(step[i], step[i+1])
            if (tmp_noise > 0.05):
                expr_metrics["inter_cnot"] += 3
            else:
                expr_metrics["intra_cnot"] += 3
            expr_metrics["noise_accumulate"] += tmp_noise * 3

    for idx, item in enumerate(cnot_paths):
        dag_node_id = dag_node_ids[idx]
        # build GHZ
        expr_metrics["cnot_count"] += len(item)-2
        expr_metrics["ancilla_num"] += len(item)-2
        for i in range(len(item)-1):
            tmp_noise_1 = qpu.get_link_noise(item[i], item[i+1])
            if (tmp_noise_1 > 0.05):
                expr_metrics["inter_cnot"] += 1
            else:
                expr_metrics["intra_cnot"] += 1
            expr_metrics["noise_accumulate"] += tmp_noise_1
        max_pre_time = get_pre_max_time_by_dag_node_id(
            final_time_dag_optimal,
            dag_node_id,
        )
        final_time_dag_optimal.nodes[dag_node_id]["process_done_time"] = max_pre_time + len(
            item) - 2 + 3
        conflict_ids = get_conflict_dag_node_ids(
            qpu,
            conflict_dag_node_ids,
            tmp_dag_optimal,
            dag_node_id,
            item
        )
        for j in conflict_ids:
            # 构建GHZ，添加DAG偏序边
            final_time_dag_optimal.add_edge(dag_node_id, j)

        optimize_for_tree_ghz(
            item,
            qpu,
            final_time_dag_optimal,
            tmp_dag_optimal,
            dag_node_id,
            expr_metrics,
        )


def use_swap(qpu: QPU, cnot_path):
    ''' Verify this CNOT should be satisfied by SWAPs or GHZ '''
    if (len(cnot_path) <= 4):
        return True
    computation_qubit_num = get_cross_computation_qubit_num(
        cnot_path[1:-1],
        qpu
    )
    all_qubit_num = len(cnot_path) - 2
    if computation_qubit_num >= all_qubit_num * 0.67:
        return True
    else:
        return False


def perform_swap(
    qpu: QPU,
    source_qubit,
    target_qubit,
    final_time_dag_optimal,
    tmp_dag_optimal,
    dag_node_id,
    perform_time,
    ignore_source_qubit=False,
    ignore_target_qubit=False,
):
    # perform a SWAP
    qpu.swap_qubit(source_qubit, target_qubit)
    tmp_arr = []
    if not ignore_source_qubit:
        tmp_arr.append(source_qubit)
    if not ignore_target_qubit:
        tmp_arr.append(target_qubit)
    for physical_qubit_id in tmp_arr:
        swaped_node_id = qpu.map_plan[physical_qubit_id]
        if swaped_node_id != None:
            swapped_dag_node = find_first_dag_node_by_id(
                tmp_dag_optimal,
                swaped_node_id,
            )
            if swapped_dag_node != -1:
                final_time_dag_optimal.add_edge(
                    dag_node_id,
                    swapped_dag_node,
                    slack_time_weight=perform_time,
                    can_ignore_process_done_on_this_edge=True,
                )


def swap_to_satisfy_cnot(
    cnot_path,
    qpu,
    final_time_dag_optimal,
    tmp_dag_optimal,
    dag_node_id,
    expr_metrics,  # ancilla_num, cnot_count, noise_accumulate,
    max_pre_time,
):
    ''' Just Use SWAP '''
    l = len(cnot_path)
    shrink_num = math.floor((l - 2) / 2)
    for _i in range(shrink_num):
        perform_swap(
            qpu,
            cnot_path[_i],
            cnot_path[_i+1],
            final_time_dag_optimal,
            tmp_dag_optimal,
            dag_node_id,
            (_i+1)*3
        )
        perform_swap(
            qpu,
            cnot_path[-_i-1],
            cnot_path[-_i-2],
            final_time_dag_optimal,
            tmp_dag_optimal,
            dag_node_id,
            (_i+1)*3
        )
        expr_metrics["cnot_count"] += 2 * 3
        tmp_noise = qpu.get_link_noise(cnot_path[_i], cnot_path[_i+1])
        if (tmp_noise > 0.05):
            expr_metrics["inter_cnot"] += 3
        else:
            expr_metrics["intra_cnot"] += 3
        expr_metrics["noise_accumulate"] += tmp_noise * 3
        tmp_noise_1 = qpu.get_link_noise(cnot_path[-_i-1], cnot_path[-_i-2])
        if (tmp_noise_1 > 0.05):
            expr_metrics["inter_cnot"] += 3
        else:
            expr_metrics["intra_cnot"] += 3
        expr_metrics["noise_accumulate"] += tmp_noise_1 * 3

    if l % 2 == 1:
        perform_swap(
            qpu,
            cnot_path[shrink_num],
            cnot_path[shrink_num+1],
            final_time_dag_optimal,
            tmp_dag_optimal,
            dag_node_id,
            (shrink_num+1)*3
        )
        expr_metrics["cnot_count"] += 3
        tmp_noise_2 = qpu.get_link_noise(
            cnot_path[shrink_num], cnot_path[shrink_num+1])
        if (tmp_noise_2 > 0.05):
            expr_metrics["inter_cnot"] += 3
        else:
            expr_metrics["intra_cnot"] += 3
        expr_metrics["noise_accumulate"] += tmp_noise_2 * 3
        tmp_noise_3 = qpu.get_link_noise(
            cnot_path[shrink_num+1], cnot_path[shrink_num+2])
        if (tmp_noise_3 > 0.05):
            expr_metrics["inter_cnot"] += 1
        else:
            expr_metrics["intra_cnot"] += 1
        expr_metrics["noise_accumulate"] += tmp_noise_3
    else:
        tmp_noise_4 = qpu.get_link_noise(
            cnot_path[shrink_num], cnot_path[shrink_num+1]
        )
        if (tmp_noise_4 > 0.05):
            expr_metrics["inter_cnot"] += 1
        else:
            expr_metrics["intra_cnot"] += 1
        expr_metrics["noise_accumulate"] += tmp_noise_4

    expr_metrics["cnot_count"] += 1
    expr_metrics["ancilla_num"] += 2

    # Build this DAG
    final_time_dag_optimal.nodes[dag_node_id]["process_done_time"] = max_pre_time + \
        math.ceil((l - 2) / 2) * 3 + 1


def shuttle_for_cnot(
    qpu: QPU,
    cnot_paths,
    dag_node_ids,
    final_time_dag_optimal: nx.DiGraph,
    tmp_dag_optimal: nx.DiGraph,
    cnots_in_window,
    dag_node_id_in_window,
    expr_metrics,  # ancilla_num, cnot_count, noise_accumulate
    conflict_dag_node_ids,
):
    '''
    qpu：                       QPU
    cnot_paths：                CNOT路径数组
    dag_node_ids：              DAG节点ID数组
    final_time_dag_optimal：    时间DAG图
    tmp_dag_optimal：           实时DAG图
    cnots_in_window：           当前Layer的CNOT比特对
    dag_node_id_in_window：     当前Layer的节点ID
    expr_metrics：              实验指标
    '''

    # path_num = len(cnot_paths)

    # Workflow
    # 1. ✅ 判断它该用 SWAP 还是 GHZ
    # 2. ✅ 为 cross computation qubit 生成 swap plans
    # 3. ✅ 用 cost function 来评估这些swap plans，从中选择一个 plan
    #     - Cost 1: Manhattan 距离
    #     - Cost 2: Criticality in the DAG
    #     - Cost 3: Noise => SWAP * 3

    just_swap_idxs = []
    swap_ghz_idxs = []

    for i, cnot_path in enumerate(cnot_paths):
        if use_swap(qpu, cnot_path):
            just_swap_idxs.append(i)
        else:
            swap_ghz_idxs.append(i)

    occupied_qubits = []

    for i in just_swap_idxs:
        # tackle the swap one
        dag_node_id = dag_node_ids[i]
        cnot_path = cnot_paths[i]
        for j in cnot_path:
            # add qubit into this array to disable it
            occupied_qubits.append(j)
        max_pre_time = get_pre_max_time_by_dag_node_id(
            final_time_dag_optimal,
            dag_node_id
        )
        swap_to_satisfy_cnot(
            cnot_path,
            qpu,
            final_time_dag_optimal,
            tmp_dag_optimal,
            dag_node_id,
            expr_metrics,
            max_pre_time,
        )

    # for i in swap_ghz_idxs:
    # tackle the GHZ & swap one

    ghz_to_satisfy_cnot(
        [cnot_paths[i] for i in swap_ghz_idxs],
        qpu,
        final_time_dag_optimal,
        tmp_dag_optimal,
        [dag_node_ids[i] for i in swap_ghz_idxs],
        expr_metrics,
        occupied_qubits,
        conflict_dag_node_ids,
    )


def estimate_critical_value(qpu: QPU):
    # 根据DAG估计关键路径长度
    # Estimate according to the critical path length
    dag: nx.DiGraph = qpu.circuit_dag.dag_nx
    for node in dag.nodes:
        dag.nodes[node]["time_weight"] = 0

    def estimate_cnot_pair_distance(cnot_pair: list):
        paths = qpu.get_k_path_with_qubit_id(
            cnot_pair[0], cnot_pair[1], k=1)
        path = paths[0]
        return len(path)

    def get_node_weight(dag: nx.DiGraph):
        topo_reversed_order = list(
            reversed(list(nx.topological_sort(dag)))
        )
        for node in topo_reversed_order:
            for pred in dag.predecessors(node):
                pred_weight = dag.nodes[pred]["time_weight"]

                pred_weight = max(
                    pred_weight,
                    dag.edges[(pred, node)]["weight"],
                    dag.nodes[node]["time_weight"] +
                    estimate_cnot_pair_distance(dag.nodes[node]["label"])
                )

    dag: nx.DiGraph = qpu.circuit_dag.dag_nx
    get_node_weight(dag)


def schedule_optimal(original_qpu: QPU, callbackSchedulePath=None):
    ''' 优化调度，计算最后电路完成时间'''
    qpu: QPU = deepcopy(original_qpu)  # 先拷贝一份

    estimate_critical_value(qpu)  # 预估权重

    # 在调度的过程中，量子比特的映射会发生变化
    # 先拷贝两份，一份用来调度，一份用来计算时间
    final_time_dag_optimal = deepcopy(qpu.circuit_dag.dag_nx)
    tmp_dag_optimal = deepcopy(qpu.circuit_dag.dag_nx)

    remove_root_node_from_dag(tmp_dag_optimal)
    has_remaining_cnot = True

    # swap_num = 0
    # ghz_length = 0

    expr_metrics = {
        "completion_time": 0,
        "ancilla_num": 0,
        "cnot_count": 0,
        "noise_accumulate": 0,
        "intra_cnot": 0,
        "inter_cnot": 0,
    }

    # ancilla_num = 0  # the count of ancilla qubits
    # cnot_count = 0  # the count of CNOTs
    # noise_accumulate = 0  # the accumulated noise

    total_consume_times = []

    while has_remaining_cnot:
        # Extract the Front Layer
        cnots_in_window, tmp_dag_with_attrs, dag_node_id_in_window, _has_remaining_cnot = extract_first_layer(
            tmp_dag_optimal
        )

        # 判断DAG图中是否有剩余的CNOT门没处理
        has_remaining_cnot = _has_remaining_cnot
        if (not has_remaining_cnot):
            break

        # ⭐️ 选路，这些路都是 non_conflict 的，以及他们的节点ID
        cnot_paths, dag_node_ids, select_path_time = select_path_for_given_CNOTs(
            qpu,
            cnots_in_window,
            dag_node_id_in_window
        )

        conflict_dag_node_ids = list(
            set(dag_node_id_in_window) - set(dag_node_ids)
        )

        # print(f"已处理: {dag_node_ids}")

        # print("time_optimal: ", end_time - start_time)

        time_start = time.time()

        # ⭐️ 调度路径
        shuttle_for_cnot(
            qpu,
            cnot_paths,
            dag_node_ids,
            final_time_dag_optimal,
            tmp_dag_optimal,
            cnots_in_window,
            dag_node_id_in_window,
            expr_metrics,  # ancilla_num, cnot_count, noise_accumulate
            conflict_dag_node_ids,
        )

        time_end = time.time()

        total_consume_times.append(time_end - time_start + select_path_time)

        # ancilla_num += ancilla_qubit_num

        tmp_dag_optimal.remove_nodes_from(dag_node_ids)

        # print("diff_time_optimal: ", time_end - time_start)
        # print("select_path_time: ", select_path_time)

    # print("time_optimal: ", sum(total_consume_times))

    # 找出 self.final_depth_dag 出度为0的顶点
    for node in final_time_dag_optimal.nodes():
        if (final_time_dag_optimal.nodes[node]["process_done_time"] > expr_metrics["completion_time"]):
            expr_metrics["completion_time"] = final_time_dag_optimal.nodes[node]["process_done_time"]

    return expr_metrics


def get_cross_computation_qubit_num(path, qpu: QPU):
    '''获取穿过了的量子比特数'''
    count = 0
    for i in path:
        if (qpu.map_plan[i] != None):
            count += 1
    return count


def is_two_path_conflict(path1, path2) -> bool:
    # 使用set来判断是否冲突
    set_path1 = set(path1)
    for node in path2:
        if node in set_path1:
            return True
    return False
