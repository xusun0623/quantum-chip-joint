from copy import deepcopy
import random
import time
from data_structure.chiplet import QPU
from utils.tool import remove_root_node_from_dag, extract_first_layer, find_first_dag_node_by_id
from math import ceil
import networkx as nx
import queue

# select path for a CNOT's GHZ


def select_sole_path_for_given_CNOTs(qpu: QPU, cnots: list[list]):
    ''' Select the sole path for each given CNOT's qubit pair '''
    ''' 为每个CNOT节点对，计算唯一的路径 '''
    arr = []
    for cnot in cnots:
        tmp = qpu.get_k_path_with_qubit_id(
            source_qubit=cnot[0],
            target_qubit=cnot[1],
            k=1
        )
        arr.append(tmp[0])
    return arr

# Schedule Algoithm:
#     1. Map the qubit onto the quantum chip (has been done when we initiate the QPU)
#     2. Get the gates from the DAG layer by layer, and decide whether to use SWAP or GHZ
#     3. Derive the total depth, count of ancilla qubit, count of CNOTs, the accumulated noise

# 调度算法：
#     1. 将量子比特映射到芯片上，这个在初始化QPU的时候已经做过了
#     2. 将DAG里面的门逐层取出，然后判断是该用SWAP还是GHZ
#         2.1 如果用SWAP，则用SWAP将他们调度到一起，对应的Computation Qubit加深度
#         2.2 如果用GHZ，则用GHZ将他们调度到一起，对应的Computation Qubit加深度
#     3. 最后测一个总深度

# 调度


def schedule_mech(original_qpu: QPU):
    '''计算最后电路完成时间'''
    qpu: QPU = deepcopy(original_qpu)  # 先拷贝一份

    # When scheduling, the qubit mapping will change
    # ⭐️ 在调度的过程中，量子比特的映射会发生变化
    # The DAG to store the completion time of each gate
    final_time_dag_mech = deepcopy(qpu.circuit_dag.dag_nx)
    tmp_dag_mech = deepcopy(qpu.circuit_dag.dag_nx)

    remove_root_node_from_dag(tmp_dag_mech)
    has_remaining_cnot = True

    # The metrics of this experiment
    expr_metrics = {
        "completion_time": 0,
        "ancilla_num": 0,
        "cnot_count": 0,
        "noise_accumulate": 0,
        "intra_cnot": 0,
        "inter_cnot": 0,
    }

    # swap_num = 0
    # ghz_length = 0

    # ancilla_num = 0  # the count of ancilla qubits
    # cnot_count = 0  # the count of CNOTs
    # noise_accumulate = 0  # the accumulated noise

    total_consume_times = []

    while has_remaining_cnot:

        # extract the front layer
        # 抽取 Front Layer
        cnots_in_window, tmp_dag_with_attrs, node_id_in_window, _has_remaining_cnot = extract_first_layer(
            tmp_dag_mech
        )

        # Determine whether there are any remaining CNOT gates in the DAG graph that have not been processed
        # 判断DAG图中是否有剩余的CNOT门没处理
        has_remaining_cnot = _has_remaining_cnot
        if (not has_remaining_cnot):
            break

        # 采样其中一部分CNOT门
        selected_cnots = cnots_in_window
        selected_node_dag_ids = node_id_in_window

        start_time = time.time()

        cnot_paths = select_sole_path_for_given_CNOTs(
            qpu,
            selected_cnots
        )

        # 排序index，调出最短的先满足
        sorted_indices = sorted(
            range(len(cnot_paths)),
            key=lambda i: len(cnot_paths[i])
        )

        # 根据排序后的索引重新排列 selected_cnots 和 selected_node_dag_ids

        sorted_cnots = [
            selected_cnots[i] for i in sorted_indices
        ]
        sorted_node_dag_ids = [
            selected_node_dag_ids[i] for i in sorted_indices
        ]
        sorted_paths = [cnot_paths[i] for i in sorted_indices]

        non_conflicting_path_idxs = find_conflict(sorted_paths)

        # print("processed dag：", [sorted_node_dag_ids[i] for i in non_conflicting_path_idxs])

        for idx in non_conflicting_path_idxs:
            dag_node_id = sorted_node_dag_ids[idx]

            # extract the path that is not conflicting
            path = sorted_paths[idx]
            max_pre_time = 0
            for pre in final_time_dag_mech.predecessors(dag_node_id):
                _snack_time_weight = 0
                need_consider_process_done = True
                if final_time_dag_mech.has_edge(pre, dag_node_id):
                    if "snack_time_weight" in final_time_dag_mech[pre][dag_node_id]:
                        _snack_time_weight = final_time_dag_mech[pre][dag_node_id]["snack_time_weight"]
                    if "can_ignore_process_done_on_this_edge" in final_time_dag_mech[pre][dag_node_id]:
                        if final_time_dag_mech[pre][dag_node_id]["can_ignore_process_done_on_this_edge"]:
                            need_consider_process_done = False
                max_pre_time = max(
                    max_pre_time,
                    final_time_dag_mech.nodes[pre]["process_done_time"] if need_consider_process_done else 0,
                    final_time_dag_mech.nodes[pre]["process_start_time"] +
                    _snack_time_weight
                )
            
            final_time_dag_mech.nodes[dag_node_id]["process_start_time"] = max_pre_time

            if (len(path) == 2):
                final_time_dag_mech.nodes[dag_node_id]["process_done_time"] = max_pre_time + 1
                expr_metrics["cnot_count"] += 1
                tmp_noise = qpu.get_link_noise(path[0], path[1])

                if (tmp_noise > 0.05):
                    expr_metrics["inter_cnot"] += 1
                else:
                    expr_metrics["intra_cnot"] += 1

                expr_metrics["noise_accumulate"] += tmp_noise

            elif len(path) == 3:
                # one SWAP & one CNOT
                final_time_dag_mech.nodes[dag_node_id]["process_done_time"] = max_pre_time + 3 + 1
                expr_metrics["cnot_count"] += 4

                qpu.swap_qubit(path[0], path[1])

                # logical_qubit_1 = qpu.map_plan[path[0]]
                logical_qubit_2 = qpu.map_plan[path[1]]

                for swapped_node_id in [logical_qubit_2]:
                    if swapped_node_id != None:
                        swapped_dag_node = find_first_dag_node_by_id(
                            tmp_dag_mech,
                            swapped_node_id
                        )
                        if swapped_dag_node != -1:
                            final_time_dag_mech.add_edge(
                                dag_node_id,
                                swapped_dag_node,
                                snack_time_weight=3,
                                can_ignore_process_done_on_this_edge=True,
                            )
                tmp_noise = qpu.get_link_noise(path[0], path[1])

                if (tmp_noise > 0.05):
                    expr_metrics["inter_cnot"] += 3
                else:
                    expr_metrics["intra_cnot"] += 3

                expr_metrics["noise_accumulate"] += tmp_noise * 3

                tmp_noise_1 = qpu.get_link_noise(path[1], path[2])

                if (tmp_noise_1 > 0.05):
                    expr_metrics["inter_cnot"] += 1
                else:
                    expr_metrics["intra_cnot"] += 1

                expr_metrics["noise_accumulate"] += tmp_noise_1

            else:
                # move away computing qubits
                max_swap_num, swap_count, noise = create_ghz_path(
                    path,
                    qpu,
                    final_time_dag_mech,
                    tmp_dag_mech,
                    dag_node_id,
                    expr_metrics,
                )

                final_time_dag_mech.nodes[dag_node_id]["process_done_time"] = max_pre_time + ceil(
                    len(path)-2
                ) + max_swap_num * 3 + 1

                expr_metrics["cnot_count"] += len(path)-2 + swap_count * 3
                expr_metrics["ancilla_num"] += len(path)-2
                expr_metrics["noise_accumulate"] += noise

                for i in range(len(path)-1):
                    tmp_noise_2 = qpu.get_link_noise(path[i], path[i+1])

                    if (tmp_noise_2 > 0.05):
                        expr_metrics["inter_cnot"] += 1
                    else:
                        expr_metrics["intra_cnot"] += 1

                    expr_metrics["noise_accumulate"] += tmp_noise_2

            diff_idxs = [
                x for x in sorted_indices if x not in non_conflicting_path_idxs
            ]

            for idx1 in diff_idxs:
                dag_node_id1 = sorted_node_dag_ids[idx1]
                path1 = sorted_paths[idx1]
                if (is_two_path_conflict(path, path1)):
                    # 如果他俩冲突的话，就增加一条边，保证DAG的偏序性
                    final_time_dag_mech.add_edge(
                        dag_node_id,
                        dag_node_id1
                    )

        tmp_dag_mech.remove_nodes_from(
            [sorted_node_dag_ids[i] for i in non_conflicting_path_idxs]
        )
        end_time = time.time()
        total_consume_times.append(end_time - start_time)

    # print("time_greedy: ", sum(total_consume_times))

    # max_depth = 0
    # 找出 self.final_depth_dag 出度为0的顶点
    for node in final_time_dag_mech.nodes():
        if (final_time_dag_mech.nodes[node]["process_done_time"] > expr_metrics["completion_time"]):
            expr_metrics["completion_time"] = final_time_dag_mech.nodes[node]["process_done_time"]

    # print("max_time_greedy: ", max_depth)
    return expr_metrics


def is_two_path_conflict(path1, path2) -> bool:
    '''判断两条路径是否存在冲突'''
    links_set = set()
    for i in range(len(path1) - 1):
        u, v = path1[i], path1[i + 1]
        link = (min(u, v), max(u, v))
        links_set.add(link)
    for i in range(len(path2) - 1):
        u, v = path2[i], path2[i + 1]
        link = (min(u, v), max(u, v))
        if link in links_set:
            return True
    return False


def find_conflict(paths):
    '''找到多条路径彼此不冲突的，或者冲突路径中最短的那一条'''
    link_count = {}
    path_links = []
    for path in paths:
        links = set((min(path[i], path[i+1]), max(path[i], path[i+1]))
                    for i in range(len(path)-1))
        path_links.append(links)
        for link in links:
            link_count[link] = link_count.get(link, 0) + 1
    conflicts = [
        any(link_count[link] > 1 for link in links)
        for links in path_links
    ]
    non_conflicting_indices = [
        i for i, conflict in enumerate(conflicts) if not conflict
    ]
    conflicting_indices = [
        i for i, conflict in enumerate(conflicts) if conflict
    ]
    shortest_conflicting_index = min(
        conflicting_indices, key=lambda i: len(paths[i])
    ) if conflicting_indices else None
    return non_conflicting_indices + ([shortest_conflicting_index] if shortest_conflicting_index is not None else [])


def create_ghz_path(
    path, 
    qpu: QPU, 
    final_time_dag_mech, 
    tmp_dag_mech, 
    dag_node_id,
    expr_metrics,
):
    ''' Create a GHZ path by inserting SWAP gates '''
    # path - [物理比特, 物理比特, 物理比特...]
    merged_graph = qpu.merged_graph  # 物理比特拓扑
    map_plan = qpu.map_plan  # { 物理比特：计算比特 ... }

    visited_path_qubits = set()
    max_swap_num = 0

    visited_path_qubits.add(path[0])

    swap_count = 0
    create_ghz_noise = 0

    for i in path[1:-1]:
        visited_path_qubits.add(i)
        if map_plan[i] is not None:  # 存在已映射的计算比特，需移走
            visited = set()
            visited.add(i)
            q = queue.Queue()
            q.put((i, [i]))  # (当前节点, 到达该节点的路径)
            found_path = None

            while not q.empty():
                cur_node_id, cur_path = q.get()
                cur_node_depth = len(cur_path) - 1  # 路径长度-1 即为跳数（深度）

                if map_plan[cur_node_id] is None:  # 找到空闲物理比特
                    max_swap_num = max(max_swap_num, cur_node_depth)
                    found_path = cur_path  # 保存完整路径
                    # BFS 第一次遇到就是最短
                    for i in range(len(found_path)-2, -1, -1):
                        # Move this qubit
                        idx = i + 1

                        qpu.swap_qubit(found_path[idx], found_path[idx-1])
                        # tmp_qubit_pos = map_plan[found_path[idx]]
                        # map_plan[found_path[idx]] = map_plan[found_path[idx-1]]
                        # map_plan[found_path[idx-1]] = tmp_qubit_pos

                        logical_qubit_1 = qpu.map_plan[found_path[idx]]
                        logical_qubit_2 = qpu.map_plan[found_path[idx-1]]

                        if logical_qubit_2 != None:
                            # only tackle the non-auxillary one
                            swapped_dag_node = find_first_dag_node_by_id(
                                tmp_dag_mech,
                                logical_qubit_2
                            )
                            if swapped_dag_node != -1:
                                final_time_dag_mech.add_edge(
                                    dag_node_id,
                                    swapped_dag_node,
                                    snack_time_weight=(len(found_path)-idx)*3,
                                    can_ignore_process_done_on_this_edge=True,
                                )

                        swap_count += 1
                        tmp_noise = qpu.get_link_noise(
                            found_path[idx],
                            found_path[idx-1]
                        )

                        if (tmp_noise > 0.05):
                            expr_metrics["inter_cnot"] += 3
                        else:
                            expr_metrics["intra_cnot"] += 3

                        create_ghz_noise += tmp_noise * 3

                    break

                for neighbor in merged_graph.neighbors(cur_node_id):
                    if (neighbor not in visited) and (neighbor not in visited_path_qubits):
                        visited.add(neighbor)
                        q.put((neighbor, cur_path + [neighbor]))

    return max_swap_num, swap_count, create_ghz_noise


def get_cross_computing_qubit_num(path, qpu: QPU):
    '''获取穿过了的量子比特数'''
    count = 0
    for i in path:
        if (qpu.map_plan[i] != None):
            count += 1
    return count
