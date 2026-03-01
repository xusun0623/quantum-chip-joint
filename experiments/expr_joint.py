from copy import deepcopy
import queue
import time

import numpy as np
from data_structure.chiplet import QPU
from utils.tool import find_first_dag_node_by_id, remove_root_node_from_dag, extract_first_layer
import networkx as nx
from docplex.mp.model import Model
import math


class GHZ:
    # The GHZ state
    def __init__(self, serve_dag_id, generate_time, live_time, ghz_links, last_serve_time):
        self.ghz_links: list[tuple[int, int]] = ghz_links
        self.last_serve_time: int = last_serve_time
        self.serve_dag_id: int = serve_dag_id
        self.generate_time: int = generate_time
        self.live_time: int = live_time


class AncillaQubits:
    def __init__(self, serve_dag_id, generate_time, live_time, last_serve_time):
        self.serve_dag_id: int = serve_dag_id
        self.generate_time: int = generate_time
        self.live_time: int = live_time
        self.last_serve_time: int = last_serve_time


# 总时间，辅助比特个数，CNOT数量，累积的噪声


def select_path_for_given_CNOTs(qpu: QPU, cnots: list[list], dag_ids: list[int]):
    ''' For the batch of given CNOTs, select the sole path '''
    '''针对给定的一批CNOT门，选择唯一的路径'''
    '''传出：一批路径、对应的dag节点ID'''
    '''示例：[[0,3,5,7,9], [1,2,5,6]...], [3,6...]'''

    start_time = time.time()

    candidate_paths = []

    max_candidate_num = 3
    for cnot in cnots:
        tmp = qpu.get_k_path_with_qubit_id(
            source_qubit=cnot[0],
            target_qubit=cnot[1],
            k=max_candidate_num,
        )
        candidate_paths.append(tmp)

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


# Generate a SWAP plan by:
#   1. QPU & qubit layout
#   2. A batch of CNOTs and their paths
#   3. Circuit DAG, Time DAG


# Evaluate this SWAP plan by:
#   1. The distance of the total Manhattan Distance of next batch CNOT's qubit pair
#   2. The impacted node count of the according Circuit DAG
#   3. The accumulated noise


def cost_of_a_swap(qpu: QPU, link, tmp_dag_optimal):
    ''' Define the cost of a swap '''

    pass


class SwapPlan:
    def __init__(
        self,
        qpu: QPU,
        source_qubits: list,
        target_qubits: list,
        steps: list
    ):
        self.qpu = qpu
        self.source_qubits = source_qubits
        self.target_qubits = target_qubits
        self.steps = steps


def cost_of_a_swap_plan(qpu: QPU, tmp_dag_optimal, swap_plan: SwapPlan):
    # The Manhattan Distance
    # Criticality in the DAG
    # Noise
    ''' qpu, tmp_dag_optimal, swap_plan '''

    pass


def generate_swap_plans(qpu: QPU, cnot_paths):
    ''' Generate SWAP plans for a batch of CNOTs '''
    ''' return a list of SwapPlan '''
    pass


def use_swap(qpu: QPU, cnot_path):
    ''' Verify this CNOT should be satisfied by SWAPs or GHZ '''
    if (len(cnot_path) <= 4):
        return True
    computation_qubit_num = get_cross_computation_qubit_num(
        cnot_path[1:-1], qpu)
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
):
    # perform a SWAP
    qpu.swap_qubit(source_qubit, target_qubit)
    for physical_qubit_id in [source_qubit, target_qubit]:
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
                    snack_time_weight=perform_time,
                    can_ignore_process_done_on_this_edge=True,
                )


def swap_to_satisfy_cnot(
    cnot_path,
    qpu,
    final_time_dag_optimal,
    tmp_dag_optimal,
    dag_node_id,
    ancilla_num,
    cnot_count,
    noise_accumulate,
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
        ancilla_num += 2
        cnot_count += 2 * 3
        noise_accumulate += qpu.get_link_noise(
            cnot_path[_i], cnot_path[_i+1]) * 3
        noise_accumulate += qpu.get_link_noise(
            cnot_path[-_i-1], cnot_path[-_i-2]) * 3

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
        cnot_count += 3
        noise_accumulate += qpu.get_link_noise(
            cnot_path[shrink_num], cnot_path[shrink_num+1]) * 3
        noise_accumulate += qpu.get_link_noise(
            cnot_path[shrink_num+1], cnot_path[shrink_num+2])
    else:
        noise_accumulate += qpu.get_link_noise(
            cnot_path[shrink_num], cnot_path[shrink_num])

    cnot_count += 1

    # Build this DAG
    final_time_dag_optimal.nodes[dag_node_id]["process_done_time"] = max_pre_time + math.ceil((l - 2) / 2) * 3 + 1

def ghz_to_satisfy_cnot(
    cnot_path,
    qpu,
    final_time_dag_optimal,
    tmp_dag_optimal,
    dag_node_id,
    ancilla_num,
    cnot_count,
    noise_accumulate,
    max_pre_time,
):
    ''' Use GHZ '''
    # 为 cross computation qubit 生成 swap plans
    # 用 cost function 来评估这些swap plans，从中选择一个 plan
    #     - Cost 1: Manhattan 距离
    #     - Cost 2: Criticality in the DAG
    #     - Cost 3: Noise => SWAP * 3
    pass

def shuttle_for_cnot(
    qpu: QPU,
    cnot_paths,
    dag_node_ids,
    final_time_dag_optimal: nx.DiGraph,
    tmp_dag_optimal: nx.DiGraph,
    cnots_in_window,
    dag_node_id_in_window,
    ancilla_num,
    cnot_count,
    noise_accumulate,
):
    '''
    qpu：                       QPU
    cnot_paths：                CNOT路径数组
    dag_node_ids：              DAG节点ID数组
    final_time_dag_optimal：    时间DAG图
    tmp_dag_optimal：           实时DAG图
    cnots_in_window：           当前Layer的CNOT比特对
    dag_node_id_in_window：     当前Layer的节点ID
    ancilla_num：               辅助比特数量
    cnot_count：                CNOT数量
    noise_accumulate：          累积的噪声
    '''

    path_num = len(cnot_paths)
    ancilla_qubit_num = 0

    # Workflow
    # 1. ✅ 判断它该用 SWAP 还是 GHZ
    # 2. 为 cross computation qubit 生成 swap plans
    # 3. 用 cost function 来评估这些swap plans，从中选择一个 plan
    #     - Cost 1: Manhattan 距离
    #     - Cost 2: Criticality in the DAG
    #     - Cost 3: Noise => SWAP * 3

    all_paths = []

    for idx, cnot in enumerate(cnots_in_window):
        tmp = qpu.get_k_path_with_qubit_id(
            source_qubit=cnot[0],
            target_qubit=cnot[1],
            k=1
        )
        all_paths.append(tmp[0])

    def add_edge_to_dag(dag_node_id, cnot_path, eliminated_num):
        tmp_cnot_path = deepcopy(cnot_path)
        tmp_dag_node_id_in_window = deepcopy(dag_node_id_in_window)
        tmp_cnot_path = tmp_cnot_path[eliminated_num:-eliminated_num]
        for dag_node_id_idx, dag_neighbor_node_id in enumerate(tmp_dag_node_id_in_window):
            if (dag_neighbor_node_id in dag_node_ids):
                continue
            path = all_paths[dag_node_id_idx]
            if (is_two_path_conflict(path, tmp_cnot_path)):
                final_time_dag_optimal.add_edge(
                    dag_node_id,
                    dag_neighbor_node_id,
                    weight=1
                )

    for i, cnot_path in enumerate(cnot_paths):
        # Tackle the CNOT path one by one

        dag_node_id = dag_node_ids[i]

        # The time to wait for the previous CNOT to finish
        max_pre_time = 0

        for pre in final_time_dag_optimal.predecessors(dag_node_id):
            _snack_time_weight = 0
            need_consider_process_done = True
            if final_time_dag_optimal.has_edge(pre, dag_node_id):
                if "snack_time_weight" in final_time_dag_optimal[pre][dag_node_id]:
                    _snack_time_weight = final_time_dag_optimal[pre][dag_node_id]["snack_time_weight"]
                if "can_ignore_process_done_on_this_edge" in final_time_dag_optimal[pre][dag_node_id]:
                    if final_time_dag_optimal[pre][dag_node_id]["can_ignore_process_done_on_this_edge"]:
                        need_consider_process_done = False

            max_pre_time = max(
                max_pre_time,
                final_time_dag_optimal.nodes[pre]["process_done_time"] if need_consider_process_done else 0,
                final_time_dag_optimal.nodes[pre]["process_start_time"] +
                _snack_time_weight
            )

        if use_swap(qpu, cnot_path):
            ''' Use SWAPs to satisfy this CNOT '''
            swap_to_satisfy_cnot(
                cnot_path,
                qpu,
                final_time_dag_optimal,
                tmp_dag_optimal,
                dag_node_id,
                ancilla_num,
                cnot_count,
                noise_accumulate,
                max_pre_time,
            )
            continue
        
        

        def estimate_swap_length(L):
            x = 0
            while 2**x + 2*x < L:
                x += 1
            if (x > 2):
                return 2
            return x

        L = len(cnot_path)
        eliminated_num = estimate_swap_length(L)
        # eliminated_num = 0
        cross_num = get_cross_computation_qubit_num(cnot_path, qpu)
        move_away_time = get_move_away_time(cnot_path, qpu)
        final_length = L - 2 * eliminated_num
        final_length = final_length if final_length > 1 else 1
        final_build_ghz_time = math.ceil(math.log2(final_length))
        final_time_dag_optimal.nodes[dag_node_id]["process_done_time"] = max_pre_time + \
            final_build_ghz_time + move_away_time
        ancilla_qubit_num += L - 2 * eliminated_num
        add_edge_to_dag(dag_node_id, cnot_path, eliminated_num)

    return ancilla_qubit_num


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

    # Store all the GHZs
    all_GHZ: list[GHZ] = []

    estimate_critical_value(qpu)  # 预估权重

    # 在调度的过程中，量子比特的映射会发生变化
    # 先拷贝两份，一份用来调度，一份用来计算时间
    final_time_dag_optimal = deepcopy(qpu.circuit_dag.dag_nx)
    tmp_dag_optimal = deepcopy(qpu.circuit_dag.dag_nx)

    remove_root_node_from_dag(tmp_dag_optimal)
    has_remaining_cnot = True

    # swap_num = 0
    # ghz_length = 0
    ancilla_num = 0  # the count of ancilla qubits
    cnot_count = 0  # the count of CNOTs
    noise_accumulate = 0  # the accumulated noise

    total_consume_times = []

    while has_remaining_cnot:
        # Extract the Front Layer
        cnots_in_window, tmp_dag_with_attrs, dag_node_id_in_window, _has_remaining_cnot = extract_first_layer(
            tmp_dag_optimal)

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

        # print("time_optimal: ", end_time - start_time)

        time_start = time.time()

        # ⭐️ 调度路径
        ancilla_qubit_num = shuttle_for_cnot(
            qpu,
            cnot_paths,
            dag_node_ids,
            final_time_dag_optimal,
            tmp_dag_optimal,
            cnots_in_window,
            dag_node_id_in_window,
            ancilla_num,
            cnot_count,
            noise_accumulate,
        )

        time_end = time.time()

        total_consume_times.append(time_end - time_start + select_path_time)

        ancilla_num += ancilla_qubit_num

        tmp_dag_optimal.remove_nodes_from(dag_node_ids)

        # print("diff_time_optimal: ", time_end - time_start)
        # print("select_path_time: ", select_path_time)

    print("time_optimal: ", sum(total_consume_times))

    max_depth = 0
    # 找出 self.final_depth_dag 出度为0的顶点
    for node in final_time_dag_optimal.nodes():
        if (final_time_dag_optimal.nodes[node]["process_done_time"] > max_depth):
            max_depth = final_time_dag_optimal.nodes[node]["process_done_time"]

    return max_depth, ancilla_num
    return max_depth, ancilla_num, cnot_count, noise_accumulate


def get_move_away_time(path, qpu: QPU):
    '''获取并行移动qubit所花费的时间'''
    # path - [物理比特, 物理比特, 物理比特...]
    merged_graph = qpu.merged_graph  # 物理比特拓扑
    map_plan = qpu.map_plan  # { 物理比特：计算比特 ... }

    for i in path:
        if (map_plan[i] != None):  # 存在已映射的计算比特，计算移走它花费的时间
            visited = set()
            visited.add(i)
            q = queue.Queue()
            q.put((i, 1))  # 第一个节点，第一层
            while (not q.empty()):
                cur_node = q.get()
                cur_node_id = cur_node[0]
                cur_node_depth = cur_node[1]
                if (map_plan[cur_node_id] == None):  # 找到一个没有被映射的节点
                    return cur_node_depth
                for neighbor in merged_graph.neighbors(cur_node_id):
                    if (neighbor not in visited):
                        visited.add(neighbor)
                        q.put((neighbor, cur_node_depth + 1))
    return 0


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
