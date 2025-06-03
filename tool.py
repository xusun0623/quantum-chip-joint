from matplotlib import pyplot as plt
import networkx as nx
from networkx.drawing.nx_agraph import graphviz_layout


def draw_a_dag(dag: nx.DiGraph):
    G = dag

    # 获取节点数量
    num_nodes = G.number_of_nodes()

    # 根据节点数量计算图像尺寸
    # 你可以根据实际效果调整比例因子（这里的4和3是示例值）
    base_width, base_height = 20, 16  # 原始设定的图像尺寸
    width_factor, height_factor = base_width / \
        10, base_height / 10  # 每10个节点增加的宽度和高度
    fig_width = base_width + (num_nodes // 10) * width_factor
    fig_height = base_height + (num_nodes // 10) * height_factor

    pos = graphviz_layout(G, prog='dot', args='-Grankdir=LR')
    labels = nx.get_node_attributes(G, 'label')
    edge_labels = nx.get_edge_attributes(G, 'weight')

    plt.figure(figsize=(fig_width, fig_height))
    nx.draw(G, pos, with_labels=True, labels=labels, node_size=2000,
            node_color='skyblue', font_size=10, font_weight='bold')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
    plt.title("DAG Visualization")
    plt.show()
