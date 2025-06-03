from matplotlib import pyplot as plt
import networkx as nx
from networkx.drawing.nx_agraph import graphviz_layout


def draw_a_dag(dag: nx.DiGraph):
    G = dag

    pos = graphviz_layout(G, prog='dot', args='-Grankdir=LR')
    labels = nx.get_node_attributes(G, 'label')
    edge_labels = nx.get_edge_attributes(G, 'weight')
    # plt.figure(figsize=(40, 32))
    plt.figure(figsize=(20, 16))
    nx.draw(G, pos, with_labels=True, labels=labels, node_size=2000,
            node_color='skyblue', font_size=10, font_weight='bold')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
    plt.title("DAG Visualization")
    plt.show()
