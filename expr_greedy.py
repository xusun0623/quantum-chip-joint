from copy import deepcopy
import random
from chiplet import QPU
from tool import remove_root_node_from_dag, extract_first_layer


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
        # 判断 DAG图中 是否有剩余的CNOT门没处理
        has_remaining_cnot = _has_remaining_cnot
        if (not has_remaining_cnot):
            break
        # idxs = random.sample(range(len(cnots_in_window)), 10 if len(
        #     cnots_in_window) > 10 else len(cnots_in_window))
        # selected_cnots = [cnots_in_window[i]
        #                   for i in idxs]  # 节点中的cnot门，综合线路中的qubit对
        # selected_node_dag_ids = [node_id_in_window[i]
        #                          for i in idxs]  # dag中的节点id，可以直接索引节点
        # # print("process: ", selected_node_dag_ids)
        # 采样其中一部分CNOT门
        selected_cnots = cnots_in_window
        selected_node_dag_ids = node_id_in_window
        # 选中的CNOT路径
        cnot_paths = select_sole_path_for_given_CNOTs(qpu, selected_cnots)
        # 处理dag节点
        for dag_id in selected_node_dag_ids:
            tmp_dag_greedy.nodes[dag_id]["process_done_time"] += random.randint(
                1, 10)
            if (len(list(tmp_dag_greedy.predecessors(dag_id))) != 0):
                max_process_done_time = 0
                for pred_id in tmp_dag_greedy.predecessors(dag_id):
                    if (tmp_dag_greedy.nodes[pred_id]["process_done_time"] > max_process_done_time):
                        max_process_done_time = tmp_dag_greedy.nodes[
                            pred_id]["process_done_time"]
                tmp_dag_greedy.nodes[dag_id]["process_done_time"] += max_process_done_time
            final_time_dag_greedy.nodes[dag_id]["process_done_time"] = tmp_dag_greedy.nodes[dag_id]["process_done_time"]
            # if(self.final_depth_dag.nodes[dag_id]["process_done_time"] == None)
        # print(f"【{selected_cnots}】: {cnot_paths}")
        tmp_dag_greedy.remove_nodes_from(selected_node_dag_ids)
        # print("Selected CNOTs:", selected_cnots)
        # print("Selected Node IDs:", selected_node_ids)

    max_depth = 0
    # 找出 self.final_depth_dag 出度为0的顶点
    for node in final_time_dag_greedy.nodes():
        if (final_time_dag_greedy.nodes[node]["process_done_time"] > max_depth):
            max_depth = final_time_dag_greedy.nodes[node]["process_done_time"]

    print("max_time_greedy: ", max_depth)
