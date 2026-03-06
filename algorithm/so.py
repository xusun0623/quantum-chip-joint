from copy import deepcopy
from data_structure.chiplet import QPU
from utils.tool import remove_root_node_from_dag, extract_first_layer, find_first_dag_node_by_id
import time
import random

# 选最短路就好了
def select_sole_path_for_given_CNOTs(qpu: QPU, cnots: list[list]):
    ''' Select path for given CNOT's SD pair '''
    '''获取给定CNOT门所对应的最短路径'''
    arr = []
    for cnot in cnots:
        tmp = qpu.get_k_path_with_qubit_id(
            source_qubit=cnot[0],
            target_qubit=cnot[1],
            k=1
        )
        arr.append(tmp[0])
    return arr


# 调度算法：
#     1. 将量子比特映射到芯片上，这个在初始化QPU的时候已经做过了
#     2. 将DAG里面的门逐层取出，用SWAP将他们调度到一起，对应的Computation Qubit加深度
#     3. 最后测一个总深度
#     4. 统计噪声
def schedule_swap(original_qpu: QPU):
    '''Schedule with SWAP, and return the final depth'''
    '''SWAP调度，计算最后电路完成时间'''
    qpu: QPU = deepcopy(original_qpu)  # 先拷贝一份
    # 在调度的过程中，量子比特的映射会发生变化
    final_time_dag_swap = deepcopy(qpu.circuit_dag.dag_nx)
    tmp_dag_swap = deepcopy(qpu.circuit_dag.dag_nx)

    remove_root_node_from_dag(tmp_dag_swap)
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

    total_consume_times = []

    while has_remaining_cnot:
        # 抽取 Front Layer
        cnots_in_window, tmp_dag_with_attrs, node_id_in_window, _has_remaining_cnot = extract_first_layer(
            tmp_dag_swap)

        # 判断DAG图中是否有剩余的CNOT门没处理
        has_remaining_cnot = _has_remaining_cnot
        if (not has_remaining_cnot):
            break

        # 采样其中一部分CNOT门
        selected_cnots = cnots_in_window
        selected_node_dag_ids = node_id_in_window

        start_time = time.time()

        cnot_paths = select_sole_path_for_given_CNOTs(qpu, selected_cnots)

        # 排序index，调出最短的先满足
        sorted_indices = sorted(
            range(len(cnot_paths)),
            key=lambda i: len(cnot_paths[i])
        )

        # 根据排序后的索引重新排列 selected_cnots 和 selected_node_dag_ids
        sorted_cnots = [selected_cnots[i] for i in sorted_indices]
        sorted_node_dag_ids = [selected_node_dag_ids[i]
                               for i in sorted_indices]
        sorted_paths = [cnot_paths[i] for i in sorted_indices]

        non_conflicting_path_idxs = find_conflict(sorted_paths)

        # print("processed dag：", [sorted_node_dag_ids[i]
        #       for i in non_conflicting_path_idxs])

        for idx in non_conflicting_path_idxs:
            '''For all non-conflicting paths, we process them one by one'''
            dag_node_id = sorted_node_dag_ids[idx]
            path = sorted_paths[idx]
            if random.random()>0.5:
                path = path[::-1]
            max_pre_time = 0
            for pre in final_time_dag_swap.predecessors(dag_node_id):
                _snack_time_weight = 0
                need_consider_process_done = True
                if final_time_dag_swap.has_edge(pre, dag_node_id):
                    if "snack_time_weight" in final_time_dag_swap[pre][dag_node_id]:
                        _snack_time_weight = final_time_dag_swap[pre][dag_node_id]["snack_time_weight"]
                    if "can_ignore_process_done_on_this_edge" in final_time_dag_swap[pre][dag_node_id]:
                        if final_time_dag_swap[pre][dag_node_id]["can_ignore_process_done_on_this_edge"]:
                            need_consider_process_done = False

                max_pre_time = max(
                    max_pre_time,
                    final_time_dag_swap.nodes[pre]["process_done_time"] if need_consider_process_done else 0,
                    final_time_dag_swap.nodes[pre]["process_start_time"] +
                    _snack_time_weight
                )

            final_time_dag_swap.nodes[dag_node_id]["process_start_time"] = max_pre_time

            # move away computing qubits by swap
            # calculate the process done depth
            final_time_dag_swap.nodes[dag_node_id]["process_done_time"] = max_pre_time + (
                len(path)-2)*3+1

            expr_metrics["cnot_count"] += (len(path)-2)*3 + 1

            # process the circuit depth
            for j in range(1, len(path)-1):
                physical_qubit_id = path[j]
                # logical qubit id
                swaped_node_id = qpu.map_plan[physical_qubit_id]
                if swaped_node_id != None:
                    # This place is occupied by a computation qubit
                    swapped_dag_node = find_first_dag_node_by_id(
                        tmp_dag_swap,
                        swaped_node_id,
                    )
                    if swapped_dag_node != -1:
                        final_time_dag_swap.add_edge(
                            dag_node_id,
                            swapped_dag_node,
                            snack_time_weight=j*3,  # release after j*3 time slots
                            # if we can first ignore the process done time
                            can_ignore_process_done_on_this_edge=True,
                        )

            # swap the according qubits
            for j in range(len(path)-1):
                noise = qpu.get_link_noise(path[j], path[j+1])
                expr_metrics["noise_accumulate"] += noise * 3

                if (noise > 0.05):
                    expr_metrics["inter_cnot"] += 3
                else:
                    expr_metrics["intra_cnot"] += 3

                qpu.swap_qubit(path[j], path[j+1])

            tmp_noise = qpu.merged_graph[path[-2]][path[-1]]["noise"]

            if (tmp_noise > 0.05):
                expr_metrics["inter_cnot"] += 1
            else:
                expr_metrics["intra_cnot"] += 1

            expr_metrics["noise_accumulate"] += tmp_noise

            # swap_num += len(path)

            # diff out the paths that is conflict with this path
            diff_idxs = [
                x for x in sorted_indices if x not in non_conflicting_path_idxs
            ]

            for idx1 in diff_idxs:
                dag_node_id1 = sorted_node_dag_ids[idx1]
                path1 = sorted_paths[idx1]
                if (is_two_path_conflict(path, path1)):
                    final_time_dag_swap.add_edge(
                        dag_node_id,
                        dag_node_id1,
                        snack_time_weight=(len(path)-2)*3+1,
                        can_ignore_process_done_on_this_edge=True,
                    )

        tmp_dag_swap.remove_nodes_from(
            [sorted_node_dag_ids[i] for i in non_conflicting_path_idxs]
        )

        end_time = time.time()

        total_consume_times.append(end_time - start_time)

    # print("time_swap: ", sum(total_consume_times))

    # 找出 self.final_depth_dag 出度为0的顶点
    for node in final_time_dag_swap.nodes():
        try:
            final_time_dag_swap.nodes[node]["process_done_time"]
        except:
            continue
        if (final_time_dag_swap.nodes[node]["process_done_time"] > expr_metrics["completion_time"]):
            expr_metrics["completion_time"] = final_time_dag_swap.nodes[node]["process_done_time"]

    return expr_metrics


def is_two_path_conflict(path1, path2) -> bool:
    '''Determine whether there is a conflict between the two paths'''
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
    '''Find paths that are not conflicting, or the shortest conflicting path'''
    '''找到多条路径彼此不冲突的，或者冲突路径中最短的那一条'''
    link_count = {}
    path_links = []
    for path in paths:
        links = set((min(path[i], path[i+1]), max(path[i], path[i+1]))
                    for i in range(len(path)-1))
        path_links.append(links)
        for link in links:
            link_count[link] = link_count.get(link, 0) + 1
    conflicts = [any(link_count[link] > 1 for link in links)
                 for links in path_links]
    non_conflicting_indices = [
        i for i, conflict in enumerate(conflicts) if not conflict]
    conflicting_indices = [
        i for i, conflict in enumerate(conflicts) if conflict]
    shortest_conflicting_index = min(
        conflicting_indices, key=lambda i: len(paths[i])) if conflicting_indices else None
    return non_conflicting_indices + ([shortest_conflicting_index] if shortest_conflicting_index is not None else [])
