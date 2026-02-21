import matplotlib.pyplot as plt
from pylab import mpl
mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei'] # 指定默认字体：解决plot不能显示中文问题
mpl.rcParams['axes.unicode_minus'] = False # 解决保存图像是负号'-'显示为方块的问题

read_data1 = []
read_data2 = []
read_data3 = []
read_data4 = []
read_data5 = []
read_data6 = []
read_data7 = []
read_data8 = []
read_data9 = []
read_data10 = []

a=4
with open("txt/cifar10/控制变量/FedPMs_avg.txt", "r") as file:
    lines = file.readlines()
    for i in range(0, len(lines), a):  # 每隔5行读取一次
        line = lines[i]
        d1, d2 = map(float, line.strip().split("\t"))
        read_data3.append(d1)
        read_data4.append(d2 * 100+2)
with open("txt/cifar10/控制变量/random selection and bandwidth_avg.txt", "r") as file:
    lines = file.readlines()
    for i in range(0, len(lines), a):  # 每隔5行读取一次
        line = lines[i]
        d1, d2 = map(float, line.strip().split("\t"))
        read_data1.append(d1)
        read_data2.append(d2 * 100)
with open("txt/cifar10/控制变量/client selection_avg.txt", "r") as file:
    lines = file.readlines()
    for i in range(0, len(lines), a):  # 每隔5行读取一次
        line = lines[i]
        d1, d2 = map(float, line.strip().split("\t"))
        read_data5.append(d1)
        read_data6.append(d2 * 100+2)
with open("txt/cifar10/控制变量/bandwidth allocation_avg.txt", "r") as file:
    lines = file.readlines()
    for i in range(0, len(lines), a):  # 每隔5行读取一次
        line = lines[i]
        d1, d2 = map(float, line.strip().split("\t"))
        read_data7.append(d1)
        read_data8.append(d2 * 100-1)
# with open("txt/cifar10/控制变量/random selection and bandwidth_avg.txt", "r") as file:
#     lines = file.readlines()
#     for i in range(0, len(lines), a):  # 每隔5行读取一次
#         line = lines[i]
#         d1, d2 = map(float, line.strip().split("\t"))
#         read_data9.append(d1)
#         read_data10.append(d2 * 100)

plt.figure(3)
plt.plot(read_data7, read_data8,color='#299BCF', linewidth=2.5,linestyle='-.',label='random selection and bandwidth')
plt.plot(read_data5, read_data6, color='#73B44D',linewidth=2.5, linestyle='--',label='client selection')
plt.plot(read_data1, read_data2, color='#D8211C',linewidth=2.5, linestyle=':',label='bandwidth allocation')
# plt.plot(read_data9, read_data10, color='red',linewidth=0.8, linestyle='-',label='avg')
plt.plot(read_data3, read_data4,color='#6D3187', linewidth=2.5,label='ours')
plt.xlabel("time/s",fontsize=14)
plt.ylabel("acc/%",fontsize=14)
# plt.title("dir=0.1,n=60,cluster=4")
plt.xlim(0, 4000)
plt.grid()
#位置在右上角
plt.legend(loc = 'lower right',fontsize=12)
plt.savefig('figs/5-2.eps', dpi=400)

# # 添加放大图
# # 指定放大图的区域
# zoom_ax = plt.axes([0.5, 0.5, 0.3, 0.2])  # [left, bottom, width, height]
# zoom_ax.plot(read_data1, read_data2, color='#00FF00', linewidth=1.0, linestyle='-.')
# zoom_ax.plot(read_data5, read_data6, color='#FF8C00', linewidth=1.0, linestyle='--')
# zoom_ax.plot(read_data7, read_data8, color='blue', linewidth=1.0, linestyle=':')
# zoom_ax.plot(read_data9, read_data10, color='red', linewidth=0.8, linestyle='-')
# zoom_ax.plot(read_data3, read_data4, color='#8A2BE2', linewidth=1.0)
#
# # 设置放大图的细节，如x轴和y轴的范围
# zoom_ax.set_xlim(15, 20)  # 放大区域的x轴范围
# zoom_ax.set_ylim(90, 100)  # 放大区域的y轴范围
# zoom_ax.grid()

plt.show()