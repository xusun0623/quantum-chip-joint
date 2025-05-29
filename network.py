import networkx as nx
import matplotlib.pyplot as plt

# 构建一个量子芯片chiplet
class QuantumChiplet:
    def __init__(self):
        self.chips = [
            QuantumChip(4, chip_type="grid", chip_id=1),
            QuantumChip(4, chip_type="grid", chip_id=2),
            QuantumChip(4, chip_type="grid", chip_id=3),
            QuantumChip(4, chip_type="grid", chip_id=4),
        ]
        print(1)

# 构建一个量子芯片chip
class QuantumChip:
    def __init__(self, size=4, chip_type="grid", chip_id=0):
        self.chip_id = chip_id
        if chip_type == "grid":
            self.grid_graph = None
            # 一个网格状的图
            self.grid_graph = nx.grid_2d_graph(size, size)
            print(self.grid_graph.nodes())
            # 为节点添加属性
            # grid_graph.add_node((0, 0), color="red")
            # grid_graph.add_node((0, 1), weight=5)
            
            # 可视化网格图
            pos = {(i, j): (j, -i) for i in range(size)
                for j in range(size)}  # 设置节点位置为网格形式
            nx.draw(self.grid_graph, pos, node_size=300)
            plt.show()
