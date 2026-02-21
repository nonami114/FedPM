import numpy as np
import matplotlib.pyplot as plt
import math
import random

acc=[]
read_data2=[]
with open("txt/acc_rounds.txt", "r") as file:
    lines = file.readlines()
    for line in lines:
        d1, d2 = map(float, line.strip().split("\t"))
        acc.append(d1)
        read_data2.append(d2)

rounds_acc=read_data2

num_cluster = 3
num_users = 30
num_users_total = 90
B = 5000000  # 系统带宽5MHz
P = 0.2  # 用户发射功率
n0_dbm = -174  # dbm/Hz   噪声功率
cf = 30  # CPU周期数
cn = 2 * pow(10, -28)  # 电容系数
fi = 1 * pow(10, 9)  # 用户CPU频率
rounds = 100  # 通信次数
hi = 1 / 10000000  # 信道功率增益
hik_dbm = -(128.1 + 37.6 * np.log10(0.1 + 0.9));
dBm = 20  # 分贝毫瓦特
hik = 10 ** (hik_dbm / 10) / 1000
n0 = 10 ** (n0_dbm / 10) / 1000

w = 123799872#430000  # 模型权重数据量
proto = 31311872#4000  # 原型数据量
w_bit = w * 4 * 8
# Ri = 1 / 90 * B * np.log2(1 + 10 * np.log10(P * hik / n0))
# ti = w / (1 / 90 * B * np.log2(1 + 10 * np.log10(P * hik / n0)))
# ei = ti * P
#
# print(ti)
# print(ei)

# 计算时间和能耗
T_avg, E_avg = 0, 0
T, E = 0, 0
epoch,T_list,E_list,T_avg_list,E_avg_list=[],[],[],[],[]
for i in range(rounds):
    for j in range(num_cluster):
        random_numbers = np.random.uniform(0.8, 1, 30)
        # 将随机数存储在列表中
        d_sc_avg = random_numbers.tolist()
        for d in d_sc_avg:
            hi_sc_dbm = -(128.1 + 37.6 * np.log10(d))
            hi_sc = 10 ** (hi_sc_dbm / 10) / 1000
            Ri_sc = 1 / 90 * B * np.log2(1 + 10 * np.log10(P * hi_sc / n0))
            ti_sc = w / Ri_sc
            ei_sc = ti_sc * P
            T_avg = T_avg + ti_sc
            E_avg = E_avg + ei_sc

        random_numbers = np.random.uniform(0.8, 1, 1)
        # 将随机数存储在列表中
        d_sc = random_numbers.tolist()
        for d in d_sc:
            hi_sc_dbm = -(128.1 + 37.6 * np.log10(d))
            hi_sc = 10 ** (hi_sc_dbm / 10) / 1000
            Ri_sc = 1 / 90 * B * np.log2(1 + 10 * np.log10(P * hi_sc / n0))
            ti_sc = w / Ri_sc
            ei_sc = ti_sc * P
            T = T + ti_sc
            E = E + ei_sc
        random_numbers = np.random.uniform(0.05, 0.15, 29)
        # 将随机数存储在列表中
        d_cc = random_numbers.tolist()
        for d in d_cc:
            hi_cc_dbm = -(128.1 + 37.6 * np.log10(d))
            hi_cc = 10 ** (hi_cc_dbm / 10) / 1000
            Ri_cc = 1 / 90 * B * np.log2(1 + 10 * np.log10(P * hi_cc / n0))
            ti_cc = proto / Ri_cc
            ei_cc = ti_cc * P
            T = T + ti_cc
            E = E + ei_cc

    T_avg_list.append(T_avg)
    E_avg_list.append(E_avg)
    T_list.append(T)
    E_list.append(E)
    epoch.append(i + 1)
with open("txt/T_avg.txt", "w") as file:
    for d1, d2 in zip(epoch, T_avg_list):
        file.write(f"{d1}\t{d2}\n")
with open("txt/E_avg.txt", "w") as file:
    for d1, d2 in zip(epoch, E_avg_list):
        file.write(f"{d1}\t{d2}\n")
with open("txt/T.txt", "w") as file:
    for d1, d2 in zip(epoch, T_list):
        file.write(f"{d1}\t{d2}\n")
with open("txt/E.txt", "w") as file:
    for d1, d2 in zip(epoch, E_list):
        file.write(f"{d1}\t{d2}\n")


# 计算时间和能耗

# epoch,T_list,E_list,T_avg_list,E_avg_list=[],[],[],[],[]
# for k in range(116):
#     T_avg, E_avg = 0, 0
#     T, E = 0, 0
#     for i in range(int(rounds_acc[k])):
#         print(i)
#         for j in range(num_cluster):
#             random_numbers = np.random.uniform(0.8, 1, 30)
#             # 将随机数存储在列表中
#             d_sc_avg = random_numbers.tolist()
#             for d in d_sc_avg:
#                 hi_sc_dbm = -(128.1 + 37.6 * np.log10(d))
#                 hi_sc = 10 ** (hi_sc_dbm / 10) / 1000
#                 Ri_sc = 1 / 90 * B * np.log2(1 + 10 * np.log10(P * hi_sc / n0))
#                 ti_sc = w / Ri_sc
#                 ei_sc = ti_sc * P
#                 T_avg = T_avg + ti_sc
#                 E_avg = E_avg + ei_sc
#
#             random_numbers = np.random.uniform(0.8, 1, 10)
#             # 将随机数存储在列表中
#             d_sc = random_numbers.tolist()
#             for d in d_sc:
#                 hi_sc_dbm = -(128.1 + 37.6 * np.log10(d))
#                 hi_sc = 10 ** (hi_sc_dbm / 10) / 1000
#                 Ri_sc = 1 / 90 * B * np.log2(1 + 10 * np.log10(P * hi_sc / n0))
#                 ti_sc = w / Ri_sc
#                 ei_sc = ti_sc * P
#                 T = T + ti_sc
#                 E = E + ei_sc
#             random_numbers = np.random.uniform(0.05, 0.15, 29)
#             # 将随机数存储在列表中
#             d_cc = random_numbers.tolist()
#             for d in d_cc:
#                 hi_cc_dbm = -(128.1 + 37.6 * np.log10(d))
#                 hi_cc = 10 ** (hi_cc_dbm / 10) / 1000
#                 Ri_cc = 1 / 90 * B * np.log2(1 + 10 * np.log10(P * hi_cc / n0))
#                 ti_cc = proto / Ri_cc
#                 ei_cc = ti_cc * P
#                 T = T + ti_cc
#                 E = E + ei_cc
#     T_avg_list.append(T_avg)
#     E_avg_list.append(E_avg)
#     T_list.append(T)
#     E_list.append(E)
# with open("txt/T_avg_acc.txt", "w") as file:
#     for d1, d2 in zip(acc, T_avg_list):
#         file.write(f"{d1}\t{d2}\n")
# with open("txt/E_avg_acc.txt", "w") as file:
#     for d1, d2 in zip(acc, E_avg_list):
#         file.write(f"{d1}\t{d2}\n")
# with open("txt/T_acc.txt", "w") as file:
#     for d1, d2 in zip(acc, T_list):
#         file.write(f"{d1}\t{d2}\n")
# with open("txt/E_acc.txt", "w") as file:
#     for d1, d2 in zip(acc, E_list):
#         file.write(f"{d1}\t{d2}\n")

#
#
# import torch
# from torch import nn
# import torch.nn.functional as F
# import numpy as np
# import os
#
# class Mnist_2NN(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.fc1 = nn.Linear(784, 200)
#         self.fc2 = nn.Linear(200, 200)
#         self.fc3 = nn.Linear(200, 10)
#
#     def forward(self, inputs):
#         tensor = F.relu(self.fc1(inputs))
#         tensor = F.relu(self.fc2(tensor))
#         tensor = self.fc3(tensor)
#         return tensor
#
# class CNNMnist(nn.Module):
#     def __init__(self):
#         super(CNNMnist, self).__init__()
#         self.conv1 = nn.Conv2d(20, 10, kernel_size=5)
#         self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
#         self.conv2_drop = nn.Dropout2d()
#         self.fc1 = nn.Linear(320, 50)
#         self.fc2 = nn.Linear(50, 10)
#
#     def forward(self, x):
#         x = F.relu(F.max_pool2d(self.conv1(x), 2))
#         x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
#         x = x.view(-1, x.shape[1]*x.shape[2]*x.shape[3])
#         x1 = F.relu(self.fc1(x))
#         x = F.dropout(x1, training=self.training)
#         x = self.fc2(x)
#         return F.log_softmax(x, dim=1),x1
#
# num_classes = 10
# class AlexNet(nn.Module):
#
#     def __init__(self):
#         super(AlexNet, self).__init__()  # super用法:Cnn继承父类nn.Model的属性，并用父类的方法初始化这些属性
#         self.features = nn.Sequential(
#             nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=2),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2),
#             nn.Conv2d(64, 192, kernel_size=3, padding=2),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2),
#             nn.Conv2d(192, 384, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(384, 256, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=3, stride=2)
#         )
#
#         # classifier
#         self.fc_layers = nn.Sequential(
#             nn.Dropout(0.6),
#             nn.Linear(4096, 2048),
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.6),
#             nn.Linear(2048, 2048),
#             nn.ReLU(inplace=True),
#             nn.Linear(2048, num_classes)
#         )
#
#     def forward(self, x):
#         conv_features = self.features(x)
#         flatten = conv_features.view(conv_features.size(0), -1)
#         fc = self.fc_layers(flatten)
#         return fc
#
# class lenet5(nn.Module):
#     def __init__(self):
#         super(lenet5,self).__init__()
#         self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros')
#         self.pool1 = nn.AvgPool2d(kernel_size=2, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)
#         self.conv2 = nn.Conv2d(6,16,5,1)
#         self.pool2 = nn.AvgPool2d(2)
#         self.fc1 = nn.Linear(4*4*16,120)#注：按原始的minst数据集，输入为图示中的32*32时，此处应该是5*5*16.但是按torchvision.datasets中的输入大小则是28*28，此处为4*4*16。或者直接在Data.DataLoader时将输入transforms到32*32大小
#         self.fc2 = nn.Linear(120,84)
#         self.out = nn.Linear(84,10)
#
#     def forward(self, x):
#         x = self.pool1(F.relu(self.conv1(x)))
#         x = self.pool2(F.relu(self.conv2(x)))
#         x = x.view(x.shape[0], -1)#flatten the output of pool2 to (batch_size, 16 * 4 * 4)，x.shape[0]为batch_size，-1为自适应调整大小
#         x = F.relu(self.fc1(x))
#         x = F.relu(self.fc2(x))
#         x = F.softmax(self.out(x),dim=-1)
#         return x
#
#
# def paras_count(net):
#     """参数量统计"""
#     # Find total parameters and trainable parameters
#     total_params = sum(p.numel() for p in net.parameters())
#     print(f'{total_params:,} total parameters.')
#     total_trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
#     print(f'{total_trainable_params:,} training parameters.')
#     print(total_params * 4 * 8)
#     return total_params, total_trainable_params
#
# if __name__ == "__main__":
#     net = AlexNet()
#     net_1 = CNNMnist()
#     paras_count(net)
#     paras_count(net_1)
