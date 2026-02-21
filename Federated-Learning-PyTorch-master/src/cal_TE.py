import os
import copy
import time
import random
import numpy as np
import cvxpy as cp
from scipy.optimize import linprog
import torch
def cal_object(object_temp,num_users,num_cluster,list_user_num,spm_list,I,n,rho,select_client,u_to_s_distances,u_to_u_distances):
    B = 5000000  # 系统带宽5MHz
    P = 0.2  # 用户发射功率
    n0_dbm = -174  # dbm/Hz   噪声功率
    # rho=0.99
    n0 = 10 ** (n0_dbm / 10) / 1000

    w = 62378344#21840  # 430000 62378344 # 模型权重数据量
    # w = w * 4 * 8

    natural_list = list(range(0, num_users))
    for item in select_client:
        if item in natural_list:
            natural_list.remove(item)
    object = {}
    object_pre={}
    margin={}
    rate={}
    if n == 0:
        hi_sc_dbm = -(128.1 + 37.6 * np.log10(u_to_s_distances[I]))
        hi_sc = 10 ** (hi_sc_dbm / 10)
        Ri_sc = 1 / num_cluster * B * np.log2(1 + 10 * np.log10(P * hi_sc / (1 / num_cluster * B *n0)))
        ti_sc = w / Ri_sc
        for i in natural_list:
            ti_cc=0
            Ri_cc=0
            if u_to_u_distances[i][I]:
                hi_cc_dbm = -(128.1 + 37.6 * np.log10(u_to_u_distances[i][I]))
                hi_cc = 10 ** (hi_cc_dbm / 10)
                Ri_cc = 1 * B * np.log2(1 + 10 * np.log10(P * hi_cc / (B *n0)))
                ti_cc = w / Ri_cc
            R=Ri_sc+Ri_cc
            T=ti_sc+ti_cc
            temp = 0
            for key in spm_list[i].keys():
                temp = temp + spm_list[i][key]
            # print("spm:{}".format(temp))
            # print("insidie time:{}".format(R))
            object[i]=1/(-rho*temp+(1-rho)*T)
            object[i]=rho*temp+(1-rho)*R
            # if object[i]<0:
            #     object[i]=-object[i]
            object_pre[i]=1/(-rho*temp+(1-rho)*T)
            object_pre[i] = rho * temp + (1 - rho) * R
            # print("1R:{}".format(object[i]))
        return object,object_pre
    else:
        hi_sc_dbm = -(128.1 + 37.6 * np.log10(u_to_s_distances[I]))
        hi_sc = 10 ** (hi_sc_dbm / 10)
        Ri_sc = 1 / num_cluster * B * np.log2(1 + P * hi_sc / (1 / num_cluster * B*n0))
        ti_sc = w / Ri_sc

        for i in natural_list:
            ti_cc = 0
            ri_cc=0
            select_client_temp=select_client.copy()+[i]
            # print(select_client_temp)
            for j in select_client_temp:
                if u_to_u_distances[j][I]:
                    hi_cc_dbm = -(128.1 + 37.6 * np.log10(u_to_u_distances[j][I]))
                    hi_cc = 10 ** (hi_cc_dbm / 10)
                    Ri_cc = 1 / (len(select_client_temp)-1) * B * np.log2(1 + P * hi_cc / (1 / (len(select_client_temp)-1) * B*n0))
                    ti_cc = ti_cc + w / Ri_cc
                    ri_cc = ri_cc + Ri_cc
            T=ti_sc+ti_cc
            R=Ri_sc+ri_cc
            # print(len(select_client_temp),R)
            R=R/100000000
            temp = 0
            total_num = {}  # 存储选择的用户各类别数据总数
            client_num = {}
            total_all_num=0

            # 初始化类别总数的字典
            category_totals = {}

            # 遍历每个用户的数据
            for user_data in list_user_num:
                for category, count in user_data.items():
                    if category in category_totals:
                        category_totals[category] += count
                    else:
                        category_totals[category] = count

            # 计算全部类别的总数
            total_count = sum(category_totals.values())

            # 计算每一类数据的总数
            for item in select_client_temp:
                client_num[item]=0
                for key in range(10):
                    if key in total_num:
                        if list_user_num[item].get(key) is not None:
                            total_num[key] = total_num[key] + list_user_num[item][key]
                            client_num[item] = client_num[item]+list_user_num[item][key]
                    else:
                        total_num[key] = 0
                        if list_user_num[item].get(key) is not None:
                            total_num[key] = total_num[key] + list_user_num[item][key]
                            client_num[item] = client_num[item] + list_user_num[item][key]
            for item in select_client_temp:
                total_all_num=total_all_num+client_num[item]
            # 计算总spm
            for item in select_client_temp:
                for key in spm_list[item].keys():
                    if total_num[key] != 0 and key in list_user_num[item]:
                        temp = temp + (category_totals[key]/total_count)*(list_user_num[item][key] / total_num[key])* spm_list[item][key]#(client_num[item]/total_all_num)*
            # object[i]=(1/(-rho*temp+(1-rho)*T))/object_temp
            object[i]=(rho*temp+(1-rho)*R)/object_temp
            object[i] = torch.round(object[i] * 100) / 100  # 保留两位小数
            # if object[i]<0:
            #     object[i]=-object[i]
            # object_pre[i] = 1/(-rho*temp+(1-rho)*T)
            object_pre[i] = rho * temp + (1 - rho) * R
            object_pre[i] = torch.round(object_pre[i] * 100) / 100
            # print(select_client_temp,i,"spm:{}".format(temp))
            # print("inside time:{}".format(R))
            # print("object:{}".format(object_pre[i]))
            # print("1R:{}".format(object_pre[i]))
            margin[i]=temp
            rate[i]=R*100000000
        return object,object_pre,margin,rate

def cal_T_serv(I,u_to_s_distances):
    hi_sc_dbm = -(128.1 + 37.6 * np.log10(u_to_s_distances[I]))
    hi_sc = 10 ** (hi_sc_dbm / 10)
    return hi_sc

def cal_A(I,i,u_to_u_distances):
    hi_cc_dbm = -(128.1 + 37.6 * np.log10(u_to_u_distances[i][I]))
    hi_cc = 10 ** (hi_cc_dbm / 10)
    return hi_cc

def cal_T_inside(I,i,u_to_u_distances,ratio_spectrum_inside):
    B = 5000000  # 系统带宽5MHz
    P = 0.2  # 用户发射功率
    n0_dbm = -174  # dbm/Hz   噪声功率
    n0 = 10 ** (n0_dbm / 10) / 1000

    w = 62378344  # 430000  # 模型权重数据量
    # w = w * 4 * 8
    hi_cc_dbm = -(128.1 + 37.6 * np.log10(u_to_u_distances[i][I]))
    hi_cc = 10 ** (hi_cc_dbm / 10)
    R = ratio_spectrum_inside* B * np.log2(1 + P * hi_cc / (ratio_spectrum_inside* B *n0))
    T = w/R
    return T
def cal_T_outside(i,u_to_s_distances,spectrum_ratio_out):
    B = 5000000  # 系统带宽5MHz
    P = 0.2  # 用户发射功率
    n0_dbm = -174  # dbm/Hz   噪声功率

    n0 = 10 ** (n0_dbm / 10) / 1000

    w = 62378344  # 430000  # 模型权重数据量
    # w = w * 4 * 8
    hi_sc_dbm = -(128.1 + 37.6 * np.log10(u_to_s_distances[i]))
    hi_sc = 10 ** (hi_sc_dbm / 10)
    Ri_sc = spectrum_ratio_out[i] * B * np.log2(1 +P * hi_sc / (spectrum_ratio_out[i] * B *n0))
    T = w/Ri_sc
    return T
def cal_T_avg(I,u_to_s_distances,n):
    B = 5000000  # 系统带宽5MHz
    P = 0.2  # 用户发射功率
    n0_dbm = -174  # dbm/Hz   噪声功率

    n0 = 10 ** (n0_dbm / 10) / 1000

    w = 62378344  # 430000  # 模型权重数据量
    # w = w * 4 * 8
    hi_sc_dbm = -(128.1 + 37.6 * np.log10(u_to_s_distances[I]))
    hi_sc = 10 ** (hi_sc_dbm / 10)
    Ri_sc = 1/n * B * np.log2(1 + P * hi_sc / (1/n * B*n0))
    T = w/Ri_sc
    return T

def cal_T_pow(I,u_to_s_distances,n):
    B = 5000000/4  # 系统带宽5MHz
    P = 0.2  # 用户发射功率
    n0_dbm = -174  # dbm/Hz   噪声功率

    n0 = 10 ** (n0_dbm / 10) / 1000

    w = 62378344  # 430000  # 模型权重数据量
    # w = w * 4 * 8
    hi_sc_dbm = -(128.1 + 37.6 * np.log10(u_to_s_distances[I]))
    hi_sc = 10 ** (hi_sc_dbm / 10)
    Ri_sc = 1/n * B * np.log2(1 + P * hi_sc / (1/n * B*n0))
    T = w/Ri_sc
    return T

def is_feasible(T_mid, B_in, P, h, N_0):
    K = len(P)
    c = np.ones(K)
    A = []
    b = []

    for k in range(K):
        A_row = np.zeros(K)
        A_row[k] = -1 / (np.log2(1 + (P[k] * h[k]) / (B_in * N_0)) / (P[k] * h[k] / (B_in * N_0 + P[k] * h[k])))
        A.append(A_row)
        b.append(-T_mid)

    A_ub = np.vstack(A)
    b_ub = np.array(b)

    bounds = [(0, 1) for _ in range(K)]

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

    return result.success, result.x
def maximize_sum_log(B_in, P, h, N_0, epsilon=1e-6):
    K = len(P)
    T_low = 0
    T_high = np.sum([B_in * np.log2(1 + (P[k] * h[k]) / (B_in * N_0)) for k in range(K)])

    best_beta = None

    while T_high - T_low > epsilon:
        T_mid = (T_low + T_high) / 2
        feasible, beta = is_feasible(T_mid, B_in, P, h, N_0)

        if feasible and np.sum(beta) <= 1:
            T_low = T_mid
            best_beta = beta
        else:
            T_high = T_mid

    return T_low, best_beta


def R_k(beta_k, B_in, P_k, h_k, N_0):
    return beta_k * B_in * np.log2(1 + (P_k * h_k) / (beta_k * B_in * N_0))
def cal_ratio(K,h):
    # Example usage:
    B_in = 5000000  # Bandwidth in Hz
    P = [0.2]*K  # Power for each user
    # h = [1, 0.5, 1.5]  # Channel gain for each user

    # h = np.array([10 ** (-10), 10 ** (-9), 10 ** (-11)])  # 信道增益
    N_0 = -174  # 噪声功率谱密度
    N_0 = 10 ** (N_0 / 10) / 1000

    max_value, beta_values = maximize_sum_log(B_in, P, h, N_0)
    return beta_values

