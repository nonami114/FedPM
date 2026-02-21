#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

# python src/federated_main.py --model=alex --dataset=cifar --gpu=0 --iid=0 --epochs=100

import os
import copy
import time
import random
import numpy as np
from tqdm import tqdm
from tensorboardX import SummaryWriter
import torch
from torch import nn

from options import args_parser
from update import LocalUpdate, test_inference
from models import MLP, CNNMnist, CNNFashion_Mnist, CNNCifar, AlexNetCifar
from utils import get_dataset, average_weights, exp_details, get_dataset_proto, proto_aggregation, agg_func, \
    aggmargin_func, find_combinations, min_max_normalization
from cal_TE import cal_object, cal_T_serv, cal_A, cal_T_inside, cal_T_outside,cal_T_avg,cal_ratio,cal_T_pow
from user_create import create_user,cluster_users_and_calculate_distances

if __name__ == '__main__':
    start_time = time.time()

    # define paths
    path_project = os.path.abspath('..')
    logger = SummaryWriter('../logs')
    args = args_parser()
    exp_details(args)

    if args.gpu_id:
        torch.cuda.set_device(0)
    device = 'cuda' if args.gpu else 'cpu'
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.dataset == 'cifar':
        n_list = np.random.randint(max(2, 3), min(args.num_classes, 8),
                                   args.num_users)  # 3~8
        k_list = np.random.randint(49, 52, args.num_users)  # 49~52
    elif args.dataset == 'mnist':
        n_list = np.random.randint(max(2, 1), min(args.num_classes, 6),
                                   args.num_users)  # 2~6
        k_list = np.random.randint(59, 62, args.num_users)  # 59~62

    # load dataset and user groups
    # train_dataset, test_dataset, user_groups = get_dataset(args)
    train_dataset, test_dataset, user_groups, list_user_num = get_dataset_proto(args, n_list, k_list)
    # BUILD MODEL
    if args.model == 'cnn':
        # Convolutional neural network
        if args.dataset == 'mnist':
            global_model = CNNMnist(args=args)
        elif args.dataset == 'fmnist':
            global_model = CNNFashion_Mnist(args=args)
        elif args.dataset == 'cifar':
            global_model = CNNCifar(args=args)

    elif args.model == 'mlp':
        # Multi-layer preceptron
        img_size = train_dataset[0][0].shape
        len_in = 1
        for x in img_size:
            len_in *= x
            global_model = MLP(dim_in=len_in, dim_hidden=64,
                               dim_out=args.num_classes)
    elif args.model == 'alex':
        if args.dataset == 'cifar':
            global_model = AlexNetCifar(args=args)
    else:
        exit('Error: unrecognized model')

    # Set the model to train and send it to device.
    global_model.to(device)
    global_model.train()
    print(global_model)
    # copy weights
    global_weights = global_model.state_dict()

    # 随机生成用户
    region_distances_to_server, region_user_distances = cluster_users_and_calculate_distances(args.num_users,args.cluster)
    list_user_num_temp = list_user_num[0].copy()
    def flatten_dict(d):
        flat_list = []

        def recurse(t):
            if isinstance(t, dict):
                for key, value in t.items():
                    recurse(value)
            else:
                flat_list.append(t)

        recurse(d)
        return flat_list

    user_groups_temp = flatten_dict(user_groups.copy())

    # 初始化结果列表
    user_groups_list = []
    list_user_num_list = []
    # 上一个分割点的初始值为0
    previous_index = 0
    # 遍历分割点并生成子数组
    for i in region_distances_to_server:
        user_groups_list.append(user_groups_temp[previous_index:previous_index + len(i)].copy())
        list_user_num_list.append(list_user_num_temp[previous_index:previous_index + len(i)].copy())
        previous_index = previous_index + len(i)
    num_cluster = len(region_distances_to_server)


    # Training
    train_epoch = []
    train_loss, train_accuracy = [], []
    val_acc_list, net_list = [], []
    cv_loss, cv_acc = [], []
    print_every = 1
    val_loss_pre, counter = 0, 0
    num,total_margin,R = 0,0,0

    T_total = 0
    T_list=[]

    rho=0.5
    avg =0
    random1=0
    top_k=0
    pow_d=0

    for epoch in tqdm(range(args.epochs)):

        local_weights, local_losses = [], []
        local_weights_proto = []
        print(f'\n | Global Training Round : {epoch + 1} |\n')

        global_model.train()
        m = max(int(args.frac * args.num_users), 1)
        idxs_users = np.random.choice(range(args.num_users), m, replace=False)
        B = []
        head = []
        distance = []
        t_avg = []
        t_inside = []
        for idx_clus in range(num_cluster):
            cluster_weights = []
            cluster_protos_list = {}
            cluster_loss_list= {}
            num_users = len(region_distances_to_server[idx_clus])
            if epoch == 0:
                for i in range(num_users):
                    print(i, list_user_num_list[idx_clus][i])

            for idxs in range(num_users):
                local_model = LocalUpdate(args=args, dataset=train_dataset,
                                          idxs=user_groups_list[idx_clus][idxs], logger=logger)
                protos, margin, loss = local_model.get_margin(model=copy.deepcopy(global_model))
                cluster_loss_list[idxs] = loss
                # features_flatten = protos.reshape(protos.shape[0], -1)
                agg_protos = agg_func(protos)  # 每一个client的prototype,其中有各个类别,是字典格式
                agg_margin = aggmargin_func(margin)
                # print(idxs, agg_margin)
                cluster_protos_list[idxs] = agg_protos  # 为字典格式
            # 计算每一个cluster中的average prototype
            cluster_protos = proto_aggregation(cluster_protos_list)
            cluster_protos = {key: min_max_normalization(value) for key, value in cluster_protos.items()}
            # print(cluster_protos)
            # 比较每一个client与average prototype的距离,使用MSE,并添加最小距离的用户的权重
            loss_mse = nn.MSELoss()
            # loss_mse = nn.PairwiseDistance(p=2) #欧式距离

            # 计算SPM
            spm_list = []  # 储存每一个用户的spm
            for i in range(len(cluster_protos_list)):
                cluster_protos_list[i] = {key: min_max_normalization(value) for key, value in
                                          cluster_protos_list[i].items()}
                spm_dict = {}
                for key in cluster_protos.keys():
                    d_same = loss_mse(cluster_protos[key].data, cluster_protos_list[i][key].data)
                    d_differ = 0
                    num_key = 0
                    for key_differ in cluster_protos.keys():
                        if key_differ != key:
                            d_differ = d_differ + loss_mse(cluster_protos[key_differ].data,
                                                           cluster_protos_list[i][key].data)
                            num_key = num_key + 1
                    d_differ = d_differ / num_key
                    # print(key,d_same,d_differ)
                    spm = (d_differ - d_same) / (d_differ + d_same)
                    spm_dict[key] = spm
                    # print('用户：{} 标签：{} SPM：{}'.format(i,key,spm))
                spm_list.append(spm_dict)

            # print(spm_list)
            if avg == 0:
                # 解决子问题1
                select_client = []
                max_object,max_margin,max_R = 0,0,0  # a large num
                object_dict_choose = {}

                for I in range(num_users):  # 遍历选择簇首
                    object = 1
                    select_client_temp = [I]
                    for n in range(1, num_users):  # 决定选择用户数量
                        object_dict, object_pre,margin_dict,rate = cal_object(object, num_users, num_cluster, list_user_num_list[idx_clus],
                                                             spm_list, I, n,rho,
                                                             select_client_temp, region_distances_to_server[idx_clus],
                                                             region_user_distances[idx_clus])
                        # print(object_dict)
                        # 提取键和对应的权重
                        keys = list(object_dict.keys())
                        weights = list(object_dict.values())

                        # 按照权重进行概率抽取
                        random.seed(None)
                        random_choice = random.choices(keys, weights=weights, k=1)[0]
                        # random_choice =max(object_dict, key=object_dict.get)
                        # select_client_temp.append(max(object_dict, key=object_dict.get))
                        select_client_temp.append(random_choice)
                        if not select_client:
                            select_client = select_client_temp.copy()
                        else:
                            if object_pre[random_choice] > max_object+0.05:
                                select_client = select_client_temp.copy()
                                max_object = object_pre[random_choice]
                                max_margin = margin_dict[random_choice]
                                max_R=rate[random_choice]
                                # max_object = max(object_pre.values())

                        object = object_dict[random_choice]
                        # print(max(object_pre.values()))
                        # print(select_client_temp)

                total_margin=total_margin+max_margin
                num=num+len(select_client)
                R=R+max_R

                if select_client!=[]:
                    distance.append(region_distances_to_server[idx_clus][select_client[0]])
                    if random1==1:
                        select_client=random.sample(range(num_users), len(select_client))
                    if top_k==1:
                        d= {}
                        # print(select_client[0])
                        for i in range(num_users):
                            d[i]=region_distances_to_server[idx_clus][i]
                        sorted_keys = sorted(d, key=d.get)
                        select_client = sorted_keys[:len(select_client)]
                    # pow-d
                    if pow_d == 1:
                        select_client = sorted(cluster_loss_list, key=cluster_loss_list.get, reverse=True)[:len(select_client)]
                    random.seed(args.seed)
                    print("第{}个簇选择的用户:".format(idx_clus+1), select_client)

                    # 分配频谱spectrum
                    if len(select_client)>1:
                        changdu = len(select_client[1:])
                        A = np.zeros(changdu)
                        ratio_spectrum_inside = {}
                        for i, j in zip(range(changdu), select_client[1:]):
                            A[i] = cal_A(select_client[0], j, region_user_distances[idx_clus])
                        ratio_spectrum = cal_ratio(len(select_client[1:]), A)

                        # 生成随机数
                        random_values = [random.random() for _ in range(len(select_client[1:]))]
                        # 计算总和
                        total = sum(random_values)
                        # 将每个随机数除以总和，使其加起来等于1
                        ratio_spectrum = [value / total for value in random_values]
                        ratio_spectrum = [1 / changdu] * changdu
                        # print(ratio_spectrum)

                        for i, j in zip(range(changdu), select_client[1:]):
                            t_inside.append(cal_T_inside(select_client[0], j, region_user_distances[idx_clus],
                                                         ratio_spectrum[i]))
                            # print(t_inside)
                    head.append(select_client[0])
                    B.append(cal_T_serv(select_client[0], region_distances_to_server[idx_clus]))

            else:
                #FedAvg
                select_client=[i for i in range(num_users)]
                for i in select_client:
                    t_avg.append(cal_T_avg(i, region_distances_to_server[idx_clus], args.num_users))


            # 抽取的client进行local update
            for idxs in select_client:
                local_model = LocalUpdate(args=args, dataset=train_dataset,
                                          idxs=user_groups_list[idx_clus][idxs], logger=logger)
                w, loss = local_model.update_weights(model=copy.deepcopy(global_model), global_round=epoch,
                                                     idx_clus=idx_clus, idxs=idxs)
                local_weights.append(copy.deepcopy(w))
                local_losses.append(copy.deepcopy(loss))
        if avg==0:
            # print(t_inside)
            T_total = T_total + max(t_inside)
            t_outside = []
            ratio_spectrum = cal_ratio(len(B), B)

            # 生成随机数
            random_values = [random.random() for _ in range(len(B))]
            # 计算总和
            total = sum(random_values)
            # 将每个随机数除以总和，使其加起来等于1
            ratio_spectrum = [value / total for value in random_values]
            # # ratio_spectrum = [1 / len(B)] * len(B)


            for i in range(len(B)):
                t_outside.append(cal_T_outside(i, distance, ratio_spectrum))
            if t_outside!=[]:
                T_total = T_total + max(t_outside)
            print('end:',T_total)
        else:
            T_total = T_total + max(t_avg)
            print('end:',T_total)
        # update global weights
        # local_weights_list = local_weights_proto
        # update global weights 使用Fedavg
        # global_weights = average_weights(local_weights)
        # 使用FedProto
        # global_weights = average_weights(local_weights_list)
        global_weights = average_weights(local_weights)
        # update global weights
        global_model.load_state_dict(global_weights)

        loss_avg = sum(local_losses) / len(local_losses)
        train_loss.append(loss_avg)
        #


        # Test inference after completion of training
        test_acc, test_loss = test_inference(args, global_model, test_dataset)
        # if test_acc==0.1:
        #     break

        print(f' \n Results after {epoch + 1} global rounds of training:')
        # print("|---- Avg Train Accuracy: {:.2f}%".format(100*train_accuracy[-1]))
        print("|---- Test Accuracy: {:.2f}%\n".format(100 * test_acc))
        train_accuracy.append(test_acc)
        train_epoch.append(epoch + 1)
        T_list.append(T_total)
        # 将数据写入文件
        # with open("./finals/data_test_acc_dir=0.1_rho=0.05_random={}_{}.txt".format(random1,start_time), "w") as file:
        #     for d1, d2 in zip(train_epoch, train_accuracy):
        #         file.write(f"{d1}\t{d2}\n")
        with open("./finals/T_acc-cluster={}_n={}_rho={}_dir={}_avg={}_rand={}_topK={}_pow-d={}_{}.txt".format(num_cluster,args.num_users,rho,args.dir,avg,random1,top_k,pow_d,start_time), "w") as file:
            for d1, d2 in zip(T_list, train_accuracy):
                file.write(f"{d1}\t{d2}\n")

    # Saving the objects train_loss and train_accuracy:
    # file_name = '../save/objects/{}_{}_{}_C[{}]_iid[{}]_E[{}]_B[{}].pkl'.\
    #     format(args.dataset, args.model, args.epochs, args.frac, args.iid,
    #            args.local_ep, args.local_bs)
    #
    # with open(file_name, 'wb') as f:
    #     pickle.dump([train_loss, train_accuracy], f)
    #
    with open("./finals/T_acc-cluster={}_n={}_rho={}_dir={}_avg={}_rand={}_topK={}_pow-d={}_{}.txt".format(num_cluster,args.num_users,rho,args.dir,
                                                                                                            avg,random1,top_k,pow_d,start_time),
              "a") as file:
        file.write(f"{num}\t{total_margin}\t{R}\n")
    print('\n Total Run Time: {0:0.4f}'.format(time.time() - start_time))

"""
cd project/FedProto/Federated-Learning-PyTorch-master
conda activate pytorch
python src/federated_main.py --model=alex --dataset=cifar --gpu=0 --iid=0 --epochs=100
python src/federated_main.py --model=cnn --dataset=mnist --gpu=0 --iid=0 --epochs=100
"""