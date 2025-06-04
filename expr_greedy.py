from copy import deepcopy
import random
from chiplet import QPU
from tool import remove_root_node_from_dag, extract_first_layer
from math import log2, ceil


# ⭐️ 选路
def select_sole_path_for_given_CNOTs(qpu: QPU, cnots: list[list]):
    '''待优化的地方，针对给定的一批CNOT门（不一定是全部的CNOT门），选择唯一的路径\n
    传入一批CNOT门，为这些门请求选择路径\n
    为每个CNOT节点对，计算唯一的路径
    '''
    arr = []
    for cnot in cnots:
        tmp = qpu.get_k_path_with_qubit_id(
            source_qubit=cnot[0], target_qubit=cnot[1], k=1)
        arr.append(tmp[0])
    return arr


def is_two_path_conflict(path1, path2) -> bool:
    # 将 path1 的所有 link 存入集合，用于快速查找
    links_set = set()

    # 遍历 path1，构建 link 集合
    for i in range(len(path1) - 1):
        u, v = path1[i], path1[i + 1]
        link = (min(u, v), max(u, v))  # 统一存储形式，保证无序性
        links_set.add(link)

    # 遍历 path2，检查是否有 link 已存在于 path1 的 link 集合中
    for i in range(len(path2) - 1):
        u, v = path2[i], path2[i + 1]
        link = (min(u, v), max(u, v))  # 同样统一存储形式
        if link in links_set:
            return True  # 发现交叉的 link

    return False  # 没有发现交叉的 link


def find_conflict(paths):
    link_count = {}  # 用于存储link出现次数
    path_links = []  # 转换为集合的列表来存储每条路径的link

    # 第一步：将每个路径转换为无序的tuple对表示link，并统计link出现的次数
    for path in paths:
        links = set((min(path[i], path[i+1]), max(path[i], path[i+1]))
                    for i in range(len(path)-1))
        path_links.append(links)
        # 统计每个link出现的次数
        for link in links:
            link_count[link] = link_count.get(link, 0) + 1

    # 第二步：记录每条路径是否冲突
    conflicts = [any(link_count[link] > 1 for link in links)
                 for links in path_links]

    # 第三步：提取不冲突路径的索引
    non_conflicting_indices = [
        i for i, conflict in enumerate(conflicts) if not conflict]

    # 第四步：如果有冲突路径，找到其中最短路径的索引；否则返回空列表
    conflicting_indices = [
        i for i, conflict in enumerate(conflicts) if conflict]
    # 找到最短冲突路径的索引
    shortest_conflicting_index = min(
        conflicting_indices, key=lambda i: len(paths[i])) if conflicting_indices else None

    # 返回不冲突的索引列表 + 最短冲突路径的索引（可能为None）
    return non_conflicting_indices + ([shortest_conflicting_index] if shortest_conflicting_index is not None else [])


def get_cross_computing_qubit_num(path, qpu: QPU):
    '''获取穿过了的量子比特数'''
    count = 0
    for i in path:
        if (qpu.map_plan[i] != None):
            count += 1
    return count


def schedule_greedy(original_qpu: QPU):
    '''贪心调度，计算最后电路完成时间'''
    qpu: QPU = deepcopy(original_qpu)  # 先拷贝一份
    # 在调度的过程中，量子比特的映射会发生变化
    # ⭐️
    final_time_dag_greedy = deepcopy(qpu.circuit_dag.dag_nx)

    tmp_dag_greedy = deepcopy(qpu.circuit_dag.dag_nx)
    remove_root_node_from_dag(tmp_dag_greedy)
    has_remaining_cnot = True

    while has_remaining_cnot:
        # 抽取 Front Layer
        cnots_in_window, tmp_dag_with_attrs, node_id_in_window, _has_remaining_cnot = extract_first_layer(
            tmp_dag_greedy)

        # 判断DAG图中是否有剩余的CNOT门没处理
        has_remaining_cnot = _has_remaining_cnot
        if (not has_remaining_cnot):
            break

        # 采样其中一部分CNOT门
        selected_cnots = cnots_in_window
        selected_node_dag_ids = node_id_in_window
        cnot_paths = select_sole_path_for_given_CNOTs(qpu, selected_cnots)

        # 排序index
        sorted_indices = sorted(range(len(cnot_paths)),
                                key=lambda i: len(cnot_paths[i]))

        # 根据排序后的索引重新排列 selected_cnots 和 selected_node_dag_ids
        sorted_cnots = [selected_cnots[i] for i in sorted_indices]
        sorted_node_dag_ids = [selected_node_dag_ids[i]
                               for i in sorted_indices]
        sorted_paths = [cnot_paths[i] for i in sorted_indices]

        non_conflicting_path_idxs = find_conflict(sorted_paths)

        for idx in non_conflicting_path_idxs:
            dag_node_id = sorted_node_dag_ids[idx]
            path = sorted_paths[idx]
            max_pre_time = 0
            for pre in final_time_dag_greedy.predecessors(dag_node_id):
                max_pre_time = max(
                    max_pre_time, final_time_dag_greedy.nodes[pre]["process_done_time"])
            final_time_dag_greedy.nodes[dag_node_id]["process_done_time"] = max_pre_time + log2(
                len(path)) + get_cross_computing_qubit_num(path, qpu)

            diff_idxs = [
                x for x in sorted_indices if x not in non_conflicting_path_idxs]

            for idx1 in diff_idxs:
                dag_node_id1 = sorted_node_dag_ids[idx1]
                path1 = sorted_paths[idx1]
                if (is_two_path_conflict(path, path1)):
                    # 如果他俩冲突的话
                    final_time_dag_greedy.add_edge(
                        dag_node_id, dag_node_id1, weight=1)
        tmp_dag_greedy.remove_nodes_from(
            [sorted_node_dag_ids[i] for i in non_conflicting_path_idxs])

    max_depth = 0
    # 找出 self.final_depth_dag 出度为0的顶点
    for node in final_time_dag_greedy.nodes():
        if (final_time_dag_greedy.nodes[node]["process_done_time"] > max_depth):
            max_depth = final_time_dag_greedy.nodes[node]["process_done_time"]

    print("max_time_greedy: ", max_depth)
