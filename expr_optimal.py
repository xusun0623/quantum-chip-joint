from copy import deepcopy
import random
from chiplet import QPU
from tool import remove_root_node_from_dag, extract_first_layer
import networkx as nx


class Highway:
    '''对应的Highway'''

    def __init__(self, serve_dag_id, generate_time, live_time, ghz_link, last_serve_time):
        self.serve_dag_id: int = serve_dag_id  # 服务的 CNOT 节点
        self.generate_time: int = generate_time  # 开始生成的时间
        self.live_time: int = live_time  # GHZ态的存续时间
        # 相关的ghz链路，tuple中是物理比特ID
        self.ghz_link: list[tuple[int, int]] = ghz_link
        self.last_serve_time: int = last_serve_time  # 上一次服务的完成时间


# ⭐️ 优化选路
def select_path_for_given_CNOTs(qpu: QPU, cnots: list[list], dag_node_ids: list[int]):
    '''针对给定的一批CNOT门，选择唯一的路径'''
    '''传出：一批路径、对应的dag节点ID'''
    '''示例：[[0,3,5,7,9], [1,2,5,6]...], [3,6...]'''

    candidate_paths = []
    max_candidate_num = 3
    for cnot in cnots:
        tmp = qpu.get_k_path_with_qubit_id_without_block(
            source_qubit=cnot[0], target_qubit=cnot[1], k=max_candidate_num)
        candidate_paths.append(tmp)

    cnot_length = len(cnots)
    conflict_graph = nx.Graph()
    for i in range(cnot_length):
        for j in range(max_candidate_num):
            conflict_graph.add_node((i, j))  # 使用 cnot索引 和 candidate索引 作为节点
            conflict_graph.nodes[(
                i, j)]['weight'] = qpu.circuit_dag.dag_nx.nodes[dag_node_ids[i]]["time_weight"]

    def is_two_path_conflict(path1, path2) -> bool:
        # 使用set来判断是否冲突
        set_path1 = set(path1)
        for node in path2:
            if node in set_path1:
                return True
        return False

    # 构建冲突图
    for i in range(cnot_length):
        for j in range(max_candidate_num):
            for _i in range(i, cnot_length):
                for _j in range(max_candidate_num):
                    if (i != _i or j != _j):
                        path = candidate_paths[i][j]
                        _path = candidate_paths[_i][_j]
                        if (is_two_path_conflict(path, _path)):
                            conflict_graph.add_edge((i, j), (_i, _j))

    
    
    return candidate_paths


def shuttle_for_cnot(qpu: QPU, path):
    '''⭐️ 优化调度'''
    '''返回：花费的时间，所需要的额外的Qubit数量'''
    return 0, 0


def schedule_optimal(original_qpu: QPU, callbackSchedulePath=None):
    '''⭐️ 优化调度，计算最后电路完成时间'''
    qpu: QPU = deepcopy(original_qpu)  # 先拷贝一份
    qpu.estimate_critical_value()  # 预估权重
    # ⭐️ 在调度的过程中，量子比特的映射会发生变化
    final_time_dag_optimal = deepcopy(qpu.circuit_dag.dag_nx)

    tmp_dag_optimal = deepcopy(qpu.circuit_dag.dag_nx)
    remove_root_node_from_dag(tmp_dag_optimal)
    has_remaining_cnot = True

    remain_GHZ_highway: list[Highway] = []  # 保留残存的GHZ Highway

    # swap_num = 0
    # ghz_length = 0
    ancilla_num = 0

    while has_remaining_cnot:
        # 抽取 Front Layer
        cnots_in_window, tmp_dag_with_attrs, dag_node_id_in_window, _has_remaining_cnot = extract_first_layer(
            tmp_dag_optimal)

        # 判断DAG图中是否有剩余的CNOT门没处理
        has_remaining_cnot = _has_remaining_cnot
        if (not has_remaining_cnot):
            break

        # ⭐️ 选路，这些路都是 non_conflict 的，以及他们的节点ID
        cnot_paths, dag_node_ids = select_path_for_given_CNOTs(
            qpu, cnots_in_window, dag_node_id_in_window)

        # ⭐️ 要调度的路径
        for idx, cnot_path in enumerate(cnot_paths):
            dag_node_id = dag_node_ids[idx]
            max_pre_time = 0
            for pre in final_time_dag_optimal.predecessors(dag_node_id):
                max_pre_time = max(
                    max_pre_time, final_time_dag_optimal.nodes[pre]["process_done_time"])
            consume_time, ancilla_qubit_num = shuttle_for_cnot(
                qpu, cnot_path, cnot_paths)
            final_time_dag_optimal.nodes[dag_node_id]["process_done_time"] = max_pre_time + consume_time
            ancilla_num += ancilla_qubit_num
        tmp_dag_optimal.remove_nodes_from(dag_node_ids)

    max_depth = 0
    # 找出 self.final_depth_dag 出度为0的顶点
    for node in final_time_dag_optimal.nodes():
        if (final_time_dag_optimal.nodes[node]["process_done_time"] > max_depth):
            max_depth = final_time_dag_optimal.nodes[node]["process_done_time"]

    return max_depth, ancilla_num
