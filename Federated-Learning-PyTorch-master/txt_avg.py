# def read_data(file_path):
#     """读取txt文件中的数据，每行包含两列数据，返回一个列表"""
#     with open(file_path, 'r') as file:
#         data = [line.strip().split() for line in file]
#     return [(float(x), float(y)) for x, y in data]
def read_data(file_path):
    """读取txt文件中的数据，每行包含两列数据，返回一个列表，不读取最后一行"""
    with open(file_path, 'r') as file:
        lines = file.readlines()[:-1]  # 排除最后一行
        data = [line.strip().split() for line in lines]
    return [(float(x), float(y)) for x, y in data]
def write_data(file_path, data):
    """将平均后的数据写入新的txt文件，数据格式为整数"""
    with open(file_path, 'w') as file:
        for x, y in data:
            file.write(f"{float(x)}\t{y:.4f}\n")

def average_data(data1, data2, data3):
    """计算两个数据列表对应位置的平均值，返回整数形式"""
    averaged_data = []
    for (x1, y1), (x2, y2), (x3, y3) in zip(data1, data2, data3):
        averaged_data.append(((x1 + x2 + x3) / 3, (y1 + y2 + y3) / 3))
    return averaged_data

def main(file1, file2,file3, output_file):
    data1 = read_data(file1)
    data2 = read_data(file2)
    data3 = read_data(file3)
    averaged_data = average_data(data1, data2,data3)
    write_data(output_file, averaged_data)


# 使用示例
file1 = 'txt/cifar10/控制变量/client selection_1.txt'
file2 = 'txt/cifar10/控制变量/client selection_2.txt'
file3 = 'txt/cifar10/控制变量/client selection_3.txt'
output_file = 'txt/cifar10/控制变量/client selection_avg.txt'
main(file1, file2, file3,output_file)



# def read_data(file_path):
#     """读取txt文件中的数据，每行包含两列数据，返回一个列表"""
#     with open(file_path, 'r') as file:
#         data = [line.strip().split() for line in file]
#     return [(float(x), float(y)) for x, y in data]
#
# def write_data(file_path, data):
#     """将平均后的数据写入新的txt文件，数据格式为整数"""
#     with open(file_path, 'w') as file:
#         for x, y in data:
#             file.write(f"{int(x)}\t{y:.4f}\n")
#
# def average_data(data1, data2):
#     """计算两个数据列表对应位置的平均值，返回整数形式"""
#     averaged_data = []
#     for (x1, y1), (x2, y2) in zip(data1, data2):
#         averaged_data.append(((x1 + x2) / 2, (y1 + y2) / 2))
#     return averaged_data
#
# def main(file1, file2, output_file):
#     data1 = read_data(file1)
#     data2 = read_data(file2)
#     averaged_data = average_data(data1, data2)
#     write_data(output_file, averaged_data)
#
# # 使用示例
# file1 = 'txt/cluster=8_n=90_rho=0.3_dir=0.1/T_acc-cluster=8_n=90_rho=0.5_dir=0.1_rand=0_topK=1_1717485368.0559256.txt'
# file2 = 'txt/cluster=8_n=90_rho=0.3_dir=0.1/T_acc-cluster=8_n=90_rho=0.5_dir=0.1_rand=0_topK=1_1717499573.9518015.txt'
# output_file = 'txt/cluster=8_n=90_rho=0.3_dir=0.1/topk=1_avg.txt'
# main(file1, file2, output_file)


# import os
#
# def read_last_line(filepath):
#     with open(filepath, 'r') as file:
#         lines = file.readlines()
#         last_line = lines[-1].strip()
#         values = last_line.split()
#         return list(map(float, values))
#
# def average_last_lines(filepaths):
#     last_lines_data = [read_last_line(filepath) for filepath in filepaths]
#     # Transpose the data to calculate the average for each column
#     transposed_data = list(zip(*last_lines_data))
#     averages = [sum(column) / len(column) for column in transposed_data]
#     return averages
#
# # Example usage:
# filepaths = [
#     'txt/ρ值mnist/T_acc-cluster=4_n=60_rho=0.99_dir=0.1_rand=0_topK=0_1.txt',
#     'txt/ρ值mnist/T_acc-cluster=4_n=60_rho=0.99_dir=0.1_rand=0_topK=0_2.txt',
#     'txt/ρ值mnist/T_acc-cluster=4_n=60_rho=0.99_dir=0.1_rand=0_topK=0_3.txt',
#     'txt/ρ值mnist/T_acc-cluster=4_n=60_rho=0.99_dir=0.1_rand=0_topK=0_4.txt',
#     'txt/ρ值mnist/T_acc-cluster=4_n=60_rho=0.99_dir=0.1_rand=0_topK=0_5.txt',
#     'txt/ρ值mnist/T_acc-cluster=4_n=60_rho=0.99_dir=0.1_rand=0_topK=0_6.txt'
# ]
#
# averages = average_last_lines(filepaths)
# print("Averages:", averages)
