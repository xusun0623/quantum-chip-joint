

class DAG:
    def __init__(self):
        # 从qasm文件中读取DAG，并进行优化
        # self.qasm_path = qasm_path
        # self.parse_qasm_file(qasm_path)
        pass
        
    def parse_qasm_file(self, file_path):
        with open(file_path, 'r') as file:
            lines = file.readlines()
        
        # 提取量子比特数
        qubit_line = next(line for line in lines if line.startswith('qubit['))
        num = int(qubit_line.split('[')[1].split(']')[0])
        
        # 提取所有CNOT门
        cx_gates = []
        for line in lines:
            if line.startswith('cx'):
                # 提取括号内的数字
                parts = line.split('q[')
                if len(parts) >= 3:
                    num1 = int(parts[1].split(']')[0])
                    num2 = int(parts[2].split(']')[0])
                    cx_gates.append((num1, num2))
        
        return num, cx_gates

    