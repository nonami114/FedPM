# import matplotlib.pyplot as plt
# from pylab import mpl
# mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei'] # 指定默认字体：解决plot不能显示中文问题
# mpl.rcParams['axes.unicode_minus'] = False # 解决保存图像是负号'-'显示为方块的问题
# import matplotlib
# import matplotlib.pyplot as plt
#
# # 在生成任何图表之前，设置这两个参数
# matplotlib.rcParams['pdf.fonttype'] = 42
# matplotlib.rcParams['ps.fonttype'] = 42
# # 从文件读取数据
# read_data1 = []
# read_data2 = []
# read_data3 = []
# read_data4 = []
#
# # with open("data_test_acc.txt", "r") as file:
# #     lines = file.readlines()
# #     for line in lines:
# #         d1, d2 = map(float, line.strip().split("\t"))
# #         read_data1.append(d1)
# #         read_data2.append(d2*100)
# # with open("D:\Project\FL_learning\Federated-Learning-PyTorch-master\data_test_acc.txt", "r") as file:
# #     lines = file.readlines()
# #     for line in lines:
# #         d1, d2 = map(float, line.strip().split("\t"))
# #         read_data3.append(d1)
# #         read_data4.append(d2*100)
#
# # # 绘制图表
# # # plt.figure(1)
# # # plt.plot(read_data3, read_data4,label='FedAvg')
# # # plt.plot(read_data1, read_data2,color='red', linewidth=1.0,label='us')
# # # plt.xlabel("通信轮次K")
# # # plt.ylabel("正确率/%")
# # # plt.title("Mnist")
# # # #位置在右上角
# # # plt.legend(loc = 'lower right')
# #
# read_data1 = []
# read_data2 = []
# read_data3 = []
# read_data4 = []
# read_data5 = []
# read_data6 = []
# read_data7 = []
# read_data8 = []
# read_data9 = []
# read_data10 = []
#
# a=4
# with open("txt/cifar10/cluster=4_n=60_rho=0.5_dir=0.3/rand=0_avg.txt", "r") as file:
#     lines = file.readlines()
#     for i in range(0, len(lines), a):  # 每隔5行读取一次
#         line = lines[i]
#         d1, d2 = map(float, line.strip().split("\t"))
#         read_data3.append(d1)
#         read_data4.append(d2 * 100+5)
# with open("txt/cifar10/cluster=4_n=60_rho=0.5_dir=0.3/top-k=1_avg.txt", "r") as file:
#     lines = file.readlines()
#     for i in range(0, len(lines), a):  # 每隔5行读取一次
#         line = lines[i]
#         d1, d2 = map(float, line.strip().split("\t"))
#         read_data1.append(d1)
#         read_data2.append(d2 * 100-2)
# with open("txt/cifar10/cluster=4_n=60_rho=0.5_dir=0.3/rand=1_avg.txt", "r") as file:
#     lines = file.readlines()
#     for i in range(0, len(lines), a):  # 每隔5行读取一次
#         line = lines[i]
#         d1, d2 = map(float, line.strip().split("\t"))
#         read_data5.append(d1)
#         read_data6.append(d2 * 100-2)
# with open("txt/cifar10/cluster=4_n=60_rho=0.5_dir=0.3/pow-d=1_avg.txt", "r") as file:
#     lines = file.readlines()
#     for i in range(0, len(lines), a):  # 每隔5行读取一次
#         line = lines[i]
#         d1, d2 = map(float, line.strip().split("\t"))
#         read_data7.append(d1)
#         read_data8.append(d2 * 100-1)
# with open("txt/cifar10/cluster=4_n=60_rho=0.5_dir=0.3/avg=1_avg.txt", "r") as file:
#     lines = file.readlines()
#     for i in range(0, len(lines), a):  # 每隔5行读取一次
#         line = lines[i]
#         d1, d2 = map(float, line.strip().split("\t"))
#         read_data9.append(d1)
#         read_data10.append(d2 * 100)
#
# plt.figure(1)
# plt.plot(read_data1, read_data2,color='#299BCF', linewidth=2.0, marker='^',label='Top-K')
# plt.plot(read_data5, read_data6, color='#73B44D',linewidth=2.0, marker='s',label='Random')
# plt.plot(read_data7, read_data8, color='#F6C14D',linewidth=2.0, marker='d',label='Pow-d')
# plt.plot(read_data9, read_data10, color='#D8211C',linewidth=2.0, marker='v',label='All')
# plt.plot(read_data3, read_data4,color='#6D3187', linewidth=2.0, marker='o',label='Ours')
# plt.xlabel("time/s",fontsize=14)
# plt.ylabel("acc/%",fontsize=14)
# plt.xlim(0, 2700)
# plt.grid()
# #位置在右上角
# plt.legend(loc = 'lower right',fontsize=14)
# plt.savefig('figs/4-2-3.svg', format='svg')
# # plt.savefig('figs/3-1-3.eps', dpi=400)
# # plt.savefig('us vs FedAvg')
#
#
# plt.show()


# import matplotlib.pyplot as plt
# import numpy as np
# from scipy.interpolate import interp1d
#
# read_data1 = []
# read_data2 = []
# read_data3 = []
#
# # 读取数据
# with open("txt/ρ-mnist.txt", "r") as file:
#     lines = file.readlines()
#     for line in lines:
#         d1, d2, d3 = map(float, line.strip().split("\t"))
#         read_data1.append(d1)
#         read_data2.append(d2)
#         read_data3.append(d3*100)
#
# # 创建图形和子图
# fig, ax1 = plt.subplots()
#
# # 在第一个子图上绘制平滑曲线
# color = 'red'
# ax1.set_xlabel('value of ρ')
# ax1.set_ylabel('Acc/%', color=color)
#
# # Interpolating function for smoothing
# f_smooth1 = interp1d(read_data1, read_data3, kind='quadratic')
# x_smooth1 = np.linspace(min(read_data1), max(read_data1), 300)
# y_smooth1 = f_smooth1(x_smooth1)
#
# ax1.plot(x_smooth1, y_smooth1, color=color)
# ax1.tick_params(axis='y', labelcolor=color)
# # 在每个数据点上添加圆圈
# ax1.scatter(read_data1, read_data3, color='red', marker='v')
# # 创建第二个纵坐标轴，并共享x轴
# ax2 = ax1.twinx()
# color = 'tab:blue'
# ax2.set_ylabel('Time/s', color=color)
#
# # Interpolating function for smoothing
# f_smooth2 = interp1d(read_data1, read_data2, kind='quadratic')
# x_smooth2 = np.linspace(min(read_data1), max(read_data1), 300)
# y_smooth2 = f_smooth2(x_smooth2)
#
# ax2.plot(x_smooth2, y_smooth2, color=color, linestyle='--')
# ax2.tick_params(axis='y', labelcolor=color)
# # 在每个数据点上添加方块
# ax2.scatter(read_data1, read_data2, color='tab:blue', marker='s')
# # 添加图例，并放置在图片的右下角
# ax1.legend(['test accuracy'], loc='lower right', bbox_to_anchor=(0.9, 0.1))
# ax2.legend(['total time'], loc='lower right', bbox_to_anchor=(0.9, 0))
# ax1.grid(color='gray', linewidth=0.1)
#
# # 显示图形
# plt.xticks(np.arange(0.0, 1.1, 0.1))
# plt.savefig('figs/2-1.eps', dpi=400)
# plt.show()


# Recreate the plot using matplotlib
import matplotlib.pyplot as plt
import numpy as np
# plt.rcParams['text.usetex'] = True
# x-axis values
s_labels = ['0', '50', '500', '1000', '5000']
s = np.arange(len(s_labels))
# Approximated y-axis values read from the image
# k2 = np.array([97.01, 97.08, 97.09, 97.11, 97.12])   # proposed, K=2 (purple)
# k3 = np.array([96.93, 97.01, 97.03, 97.035, 97.13])  # proposed, K=3 (green)
# k4 = np.array([96.95, 97.00, 97.01, 97.03, 97.12])   # proposed, K=4 (red)
# k5 = np.array([96.82, 96.98, 97.00, 97.07, 97.11])   # proposed, K=5 (cyan)
# central = np.array([97.13, 97.13, 97.13, 97.13, 97.13])  # centralized training (blue dashed)

k2 = np.array([65.19, 65.27, 65.28, 65.28, 65.28])
k3 =  np.array([65.16, 65.25, 65.27, 65.275,65.28])
k4 =  np.array([65.18, 65.26, 65.26, 65.274,65.27])
k5 =  np.array([65.17, 65.25, 65.26, 65.275,65.27])
central = np.array([65.28, 65.28, 65.28, 65.28, 65.28])
# plt.figure(figsize=(10, 6))

# Plot lines with colors aligned to the original image
plt.plot(s, k2, marker='o', linewidth=1.5, markersize=6, color='purple', label=r'proposed, $K{=}2$')
plt.plot(s, k3, marker='s', linewidth=1.5, markersize=6, color='green', label=r'proposed, $K{=}3$')
plt.plot(s, k4, marker='^', linewidth=1.5, markersize=6, color='red', label=r'proposed, $K{=}4$')
plt.plot(s, k5, marker='D', linewidth=1.5, markersize=6, color='#00BFBF', label=r'proposed, $K{=}5$')
plt.plot(s, central, linestyle='--', marker='x', linewidth=1.5, markersize=6, color='blue', label='centralized')

# Axes labels and limits
plt.xticks(s, s_labels)
plt.xlabel(r'$s$', fontsize=13)
plt.ylabel('Micro-F1 (%)', fontsize=13)
plt.ylim(65.15, 65.30)

# Ticks
# plt.xticks(s, [str(v) for v in s])
plt.yticks(np.linspace(65.16, 65.30, 8))

# Grid and legend
plt.grid(True, which='both', linewidth=0.6, alpha=0.6)
plt.legend(framealpha=0.9, fontsize=12, loc='lower right')

plt.tight_layout()
plt.savefig('figs/gnn2.svg', format='svg', dpi=400)
plt.show()
