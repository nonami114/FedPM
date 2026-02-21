#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import copy
import torch
import os
from torchvision import datasets, transforms
import numpy as np
import random
from sampling import mnist_iid, mnist_noniid, mnist_noniid_unequal
from sampling import cifar_iid, cifar_noniid


def get_dataset(args):
    """ Returns train and test datasets and a user group which is a dict where
    the keys are the user index and the values are the corresponding data for
    each of those users.
    """

    if args.dataset == 'cifar':
        data_dir = '../data/cifar/'
        apply_transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True,
                                       transform=apply_transform)

        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True,
                                      transform=apply_transform)

        # sample training data amongst users
        if args.iid:
            # Sample IID user data from Mnist
            user_groups = cifar_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from Mnist
            if args.unequal:
                # Chose uneuqal splits for every user
                raise NotImplementedError()
            else:
                # Chose euqal splits for every user
                user_groups = cifar_noniid(train_dataset, args.num_users)

    elif args.dataset == 'mnist' or 'fmnist':
        if args.dataset == 'mnist':
            data_dir = '../data/mnist/'
        else:
            data_dir = '../data/fmnist/'

        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])

        train_dataset = datasets.MNIST(data_dir, train=True, download=True,
                                       transform=apply_transform)

        test_dataset = datasets.MNIST(data_dir, train=False, download=True,
                                      transform=apply_transform)

        # sample training data amongst users
        if args.iid:
            # Sample IID user data from Mnist
            user_groups = mnist_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from Mnist
            if args.unequal:
                # Chose uneuqal splits for every user
                user_groups = mnist_noniid_unequal(train_dataset, args.num_users)
            else:
                # Chose euqal splits for every user
                user_groups = mnist_noniid(train_dataset, args.num_users)

    elif args.dataset =='imagenette':
        transform_train = transforms.Compose([
            transforms.Resize((64, 64)),  # Imagenette图像较大，调整为64x64
            transforms.RandomCrop(size=64, padding=8),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),  # Imagenette的标准化参数
        ])

        transform_test = transforms.Compose([
            transforms.Resize((64, 64)),  # 调整测试图像大小
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),  # Imagenette的标准化参数
        ])

        # 加载Imagenette数据集
        data_base_path = '../data'
        imagenette_path = os.path.join(data_base_path, 'imagenette2')

        # 检查数据集是否存在
        if not os.path.exists(os.path.join(imagenette_path, 'train')) or not os.path.exists(
                os.path.join(imagenette_path, 'val')):
            print("Imagenette dataset not found. Downloading...")

            # 创建目录
            os.makedirs(data_base_path, exist_ok=True)

            # 下载Imagenette数据集
            import subprocess
            import urllib.request
            import tarfile

            try:
                # 方法1: 使用wget命令（如果可用）
                try:
                    subprocess.run([
                        'wget',
                        'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz',
                        '-P', data_base_path
                    ], check=True)
                except (subprocess.CalledProcessError, FileNotFoundError):
                    # 方法2: 使用urllib作为备选
                    print("wget not available, using urllib...")
                    tgz_url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz"
                    tgz_path = os.path.join(data_base_path, "imagenette2.tgz")

                    # 显示下载进度
                    def download_progress(count, block_size, total_size):
                        percent = int(count * block_size * 100 / total_size)
                        print(f"\rDownloading: {percent}%", end='', flush=True)

                    urllib.request.urlretrieve(tgz_url, tgz_path, reporthook=download_progress)
                    print("\nDownload completed.")

                # 解压文件
                tgz_path = os.path.join(data_base_path, "imagenette2.tgz")
                print("Extracting...")
                with tarfile.open(tgz_path, 'r:gz') as tar:
                    tar.extractall(path=data_base_path)

                # 清理压缩文件
                os.remove(tgz_path)
                print("Imagenette dataset downloaded and extracted successfully.")

            except Exception as e:
                print(f"Error downloading Imagenette: {e}")
                print("Please manually download Imagenette using:")
                print("cd /home/ouyang/gradient_freezing/Code_CIFAR10/data/")
                print("wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz")
                print("tar -xzf imagenette2.tgz")
                raise

        # 现在加载数据集
        # train_set = torchvision.datasets.ImageFolder(
        #     root=os.path.join(imagenette_path, 'train'),
        #     transform=transform_train
        # )
        #
        # test_set = torchvision.datasets.ImageFolder(
        #     root=os.path.join(imagenette_path, 'val'),
        #     transform=transform_test
        # )
        #
        # test_loader = dataloader.DataLoader(
        #     dataset=test_set,
        #     batch_size=128,
        #     shuffle=True
        # )

    return train_dataset, test_dataset, user_groups



def get_dataset_proto(args, n_list, k_list):
    if args.dataset == 'cifar':
        data_dir = '../data/cifar/'
        trans_cifar10_train = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                                  transforms.RandomHorizontalFlip(),
                                                  transforms.ToTensor(),
                                                  transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                                       std=[0.229, 0.224, 0.225])])
        trans_cifar10_val = transforms.Compose([transforms.ToTensor(),
                                                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                                     std=[0.229, 0.224, 0.225])])
        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            transforms.RandomHorizontalFlip()
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True,transform=train_transform)
        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True,transform=test_transform)
        dir=2
        if dir==0:
            user_groups,list_user_num = cifar_noniid_plus(args,train_dataset, args.num_users, args.num_cluster, n_list, k_list)
        elif dir==1:
            user_groups, list_user_num = cifar_noniid_shard(train_dataset,args.num_users, args.num_cluster)
        else:
            user_groups, list_user_num = cifar_noniid_dir(train_dataset,args.num_users, args.num_cluster,args.dir)
        # user_groups = cifar_noniid_lt(args,train_dataset, args.num_users, n_list, k_list)
        # user_groups = cifar_noniid(train_dataset, args.num_users)

    elif args.dataset == 'mnist' or 'fmnist':
        if args.dataset == 'mnist':
            data_dir = '../data/mnist/'
        else:
            data_dir = '../data/fmnist/'

        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])

        train_dataset = datasets.MNIST(data_dir, train=True, download=True,
                                       transform=apply_transform)

        test_dataset = datasets.MNIST(data_dir, train=False, download=True,
                                      transform=apply_transform)

        # sample training data amongst users
        if args.iid:
            # Sample IID user data from Mnist
            user_groups = mnist_iid(train_dataset, args.num_users)
        else:
            user_groups, list_user_num = mnist_noniid_dir(train_dataset, args.num_users, args.num_cluster, args.dir)
    return train_dataset, test_dataset, user_groups,list_user_num

def mnist_noniid(args, dataset, num_users, num_cluster, n_list, k_list):
    """
    Sample non-I.I.D client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return:
    """

    # 60,000 training imgs -->  200 imgs/shard X 300 shards
    num_shards, num_imgs = 10, 6000
    idx_shard = [i for i in range(num_shards)]
    dict_users = {}
    idxs = np.arange(num_shards*num_imgs)
    labels = dataset.train_labels.numpy()
    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]
    label_begin = {}
    cnt=0
    for i in idxs_labels[1,:]:
        if i not in label_begin:
                label_begin[i] = cnt
        cnt+=1

    # classes_list = []
    # classes_list_gt = []
    list_1 = []
    list_2 = []
    k_len_clus = args.train_clus_shots_max
    k_len = args.train_shots_max
    list_user_num=[]  # 用户的样本数据库
    for j in range(num_cluster):
        dict_users[j] = {}
        classes_list = []
        classes_list_gt = []
        list_cluster_num=[]
        for i in range(num_users):
            dict_user_num={}
            n = n_list[i]
            k = k_list[i]
            classes = random.sample(range(0, args.num_classes), n)
            classes = np.sort(classes)
            print("cluster:{:d} user {:d}: {:d}-way {:d}-shot".format(j+1, i + 1, n, k))
            print("classes:", classes)
            user_data = np.array([])
            for each_class in classes:
                begin = j*k_len_clus + i * k_len + label_begin[each_class.item()]
                user_data = np.concatenate((user_data, idxs[begin: begin + k]), axis=0)
            dict_users[j][i] = user_data

            for each_class in classes:
                dict_user_num[each_class.item()]= k

            classes_list.append(classes)
            classes_list_gt.append(classes)
            list_cluster_num.append(dict_user_num)

        list_1.append(classes_list)
        list_2.append(classes_list_gt)
        list_user_num.append(list_cluster_num)
    # print(list_user_num)
    # print(dict_users[0][0])
    return dict_users,list_user_num  # , list_1, list_2

def mnist_noniid_dir(dataset,num_users, num_cluster,dir):

    labels = np.array(dataset.targets)
    num_items = int(len(dataset) / num_cluster)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]

    # Loop through each cluster
    for i in range(num_cluster):
        # Randomly sample `num_items` indices without replacement
        sampled_idxs = np.random.choice(all_idxs, num_items, replace=False)

        # Create a dictionary to store class-wise indices
        class_dict = {}
        for idx in sampled_idxs:
            # Extract class label from dataset
            label = dataset[idx][1]  # Assuming dataset is a list of tuples (image, label)

            # Add index to the corresponding class in the dictionary
            if label not in class_dict:
                class_dict[label] = set()
            class_dict[label].add(idx)

        # Update the main dictionary with the class-wise dictionary
        # dict_users[i] = class_dict

        dict_users[i] = Dirichlet(class_dict,num_users,dir)

        # Update the list of all indices by removing the sampled indices
        all_idxs = list(set(all_idxs) - set(sampled_idxs))

    # Initialize a list to store counts of samples for each class within each user and cluster
    user_class_counts = []

    # Loop through each user
    for i in range(num_cluster):
        for user_index, data_indices in dict_users[i].items():
            # Initialize a dictionary to store counts for each class within the current user and cluster
            class_counts = {}
            # Loop through each data index in the current user and cluster
            for data_index in data_indices:
                # Get the class label for the data
                data_label = labels[data_index]
                # Update the count for the current class
                class_counts[data_label] = class_counts.get(data_label, 0) + 1
            # Append the class counts for the current user and cluster to the list
            user_class_counts.append(class_counts)

    # Organize user_class_counts into user_num
    user_num = []
    for j in range(num_cluster):
        user_cluster_num = []
        for i in range(num_users):
            user_cluster_num.append(user_class_counts[i + j * num_users])
        user_num.append(user_cluster_num)

    return dict_users, user_num
def cifar_noniid_plus(args, dataset, num_users, num_cluster, n_list, k_list):
    """
    Sample non-I.I.D client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return:
    """
    # 60,000 training imgs -->  200 imgs/shard X 300 shards
    num_shards, num_imgs = 10, 5000
    dict_users = {}
    idxs = np.arange(num_shards * num_imgs)
    labels = np.array(dataset.targets)
    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]
    label_begin = {}
    cnt = 0
    for i in idxs_labels[1, :]:
        if i not in label_begin:
            label_begin[i] = cnt
        cnt += 1
    print(label_begin)

    # classes_list = []
    # classes_list_gt = []
    list_1 = []
    list_2 = []
    k_len_clus = args.train_clus_shots_max
    k_len = args.train_shots_max
    list_user_num=[]  # 用户的样本数据库
    for j in range(num_cluster):
        dict_users[j] = {}
        classes_list = []
        classes_list_gt = []
        list_cluster_num=[]
        for i in range(num_users):
            dict_user_num={}
            n = n_list[i]
            k = k_list[i]
            classes = random.sample(range(0, args.num_classes), n)
            classes = np.sort(classes)
            print("cluster:{:d} user {:d}: {:d}-way {:d}-shot".format(j+1, i + 1, n, k))
            print("classes:", classes)
            user_data = np.array([])
            for each_class in classes:
                begin = j*k_len_clus + i * k_len + label_begin[each_class.item()]
                user_data = np.concatenate((user_data, idxs[begin: begin + k]), axis=0)
            dict_users[j][i] = user_data

            for each_class in classes:
                dict_user_num[each_class.item()]= k

            classes_list.append(classes)
            classes_list_gt.append(classes)
            list_cluster_num.append(dict_user_num)

        list_1.append(classes_list)
        list_2.append(classes_list_gt)
        list_user_num.append(list_cluster_num)
    print(list_user_num)
    # print(dict_users[0][0])
    return dict_users,list_user_num  # , list_1, list_2

def cifar_noniid_lt(args, dataset, num_users, n_list, k_list):
    """
    Sample non-I.I.D client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return:
    """
    # 60,000 training imgs -->  200 imgs/shard X 300 shards
    num_shards, num_imgs = 10, 5000
    dict_users = {}
    idxs = np.arange(num_shards * num_imgs)
    labels = np.array(dataset.targets)
    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]
    label_begin = {}
    cnt = 0
    for i in idxs_labels[1, :]:
        if i not in label_begin:
            label_begin[i] = cnt
        cnt += 1


    classes_list = []
    classes_list_gt = []
    k_len = args.train_shots_max
    for i in range(num_users):
        n = n_list[i]
        k = k_list[i]
        classes = random.sample(range(0, args.num_classes), n)
        classes = np.sort(classes)
        print("user {:d}: {:d}-way {:d}-shot".format(i + 1, n, k))
        print("classes:", classes)
        user_data = np.array([])
        for each_class in classes:
            begin = i * k_len + label_begin[each_class.item()]
            user_data = np.concatenate((user_data, idxs[begin: begin + k]), axis=0)
        dict_users[i] = user_data
        classes_list.append(classes)
        classes_list_gt.append(classes)
    # print("classes:", dict_users)
    # print(dict_users[0])
    return dict_users  # , classes_list, classes_list_gt

def cifar_noniid_dir(dataset,num_users, num_cluster,dir):
    # num_shards, num_imgs = 10, 5000
    # idxs = np.arange(num_shards * num_imgs)
    # labels = np.array(dataset.targets)
    # # sort labels
    # idxs_labels = np.vstack((idxs, labels))
    # idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    # idxs = idxs_labels[0, :]
    # my_dict = {}
    # for i in range(10):
    #     my_list=[]
    #     for j in range(5000):
    #         my_list.append(idxs[5000 * i + j])
    #     my_dict[i]=my_list
    # dict_users,list_user_num = Dirichlet(my_dict, num_users*num_cluster,num_users,num_cluster)
    # return dict_users,list_user_num

    labels = np.array(dataset.targets)
    num_items = int(len(dataset) / num_cluster)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]

    # Loop through each cluster
    for i in range(num_cluster):
        # Randomly sample `num_items` indices without replacement
        sampled_idxs = np.random.choice(all_idxs, num_items, replace=False)

        # Create a dictionary to store class-wise indices
        class_dict = {}
        for idx in sampled_idxs:
            # Extract class label from dataset
            label = dataset[idx][1]  # Assuming dataset is a list of tuples (image, label)

            # Add index to the corresponding class in the dictionary
            if label not in class_dict:
                class_dict[label] = set()
            class_dict[label].add(idx)

        # Update the main dictionary with the class-wise dictionary
        # dict_users[i] = class_dict

        dict_users[i] = Dirichlet(class_dict,num_users,dir)

        # Update the list of all indices by removing the sampled indices
        all_idxs = list(set(all_idxs) - set(sampled_idxs))

    # Initialize a list to store counts of samples for each class within each user and cluster
    user_class_counts = []

    # Loop through each user
    for i in range(num_cluster):
        for user_index, data_indices in dict_users[i].items():
            # Initialize a dictionary to store counts for each class within the current user and cluster
            class_counts = {}
            # Loop through each data index in the current user and cluster
            for data_index in data_indices:
                # Get the class label for the data
                data_label = labels[data_index]
                # Update the count for the current class
                class_counts[data_label] = class_counts.get(data_label, 0) + 1
            # Append the class counts for the current user and cluster to the list
            user_class_counts.append(class_counts)

    # Organize user_class_counts into user_num
    user_num = []
    for j in range(num_cluster):
        user_cluster_num = []
        for i in range(num_users):
            user_cluster_num.append(user_class_counts[i + j * num_users])
        user_num.append(user_cluster_num)

    return dict_users, user_num

def cifar_noniid_shard(dataset,num_users, num_cluster):
    classOfLabel = 10
    shard = 2
    user_num = num_users*num_cluster
    num_shards, num_imgs = 10, 5000
    idxs = np.arange(num_shards * num_imgs)
    labels = np.array(dataset.targets)
    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]
    my_dict = {}
    for i in range(10):
        my_list = []
        for j in range(5000):
            my_list.append(idxs[5000 * i + j])
        my_dict[i] = my_list

    if (shard * user_num) % classOfLabel != 0:
        print("无效数据划分")
        interClassShardNum = 0
    else:
        interClassShardNum = int((shard * user_num) / classOfLabel)  # 表示每个类别的数据需要进一步细分为多少块
    shard_index = [[] for i in range(classOfLabel * interClassShardNum)]
    for i in range(classOfLabel):
        shard_index_temp = np.random.permutation(my_dict[i])
        nnj = np.size(shard_index_temp)
        for ii in range(interClassShardNum):
            shard_index[i * interClassShardNum + ii] = shard_index_temp[int(nnj / interClassShardNum) * ii:
                                                                        int(nnj / interClassShardNum) * (ii + 1)]
    order = np.arange(classOfLabel * interClassShardNum)
    np.random.shuffle(order)
    print(order)
    group = {}
    for i in range(user_num):
        group[i] = []
        local_data = None
        local_label = None
        for ii in range(shard):
            index_temp = shard_index[order[i * shard + ii]]
            group[i].extend(shard_index[order[i * shard + ii]])

    # 初始化一个字典，用于存储每个用户中每一类标签的样本数
    user_class_counts = []
    # 遍历每个用户
    for user_index, data_indices in group.items():
        # 初始化一个字典，用于存储当前用户中每一类标签的样本数
        class_counts = {}

        # 遍历当前用户的每一个数据索引
        for data_index in data_indices:
            # 获取数据对应的类别
            data_label = labels[data_index]

            # 统计类别的样本数
            class_counts[data_label] = class_counts.get(data_label, 0) + 1

        # 将统计结果添加到用户索引中
        user_class_counts.append(class_counts)

    user_group = {}
    user_num = []
    for j in range(num_cluster):
        user_group[j] = {}
        user_cluster_num = []

        for i in range(num_users):
            user_cluster_num.append(user_class_counts[i + j * num_users])  # 应该是num_users
            user_group[j][i] = group[i + j * num_users]

        user_num.append(user_cluster_num)

    # print(user_group)
    # print(user_num)
    return user_group,user_num

def average_weights(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg


def agg_func(protos):
    """
    Returns the average of the weights.
    """

    for [label, proto_list] in protos.items():
        if len(proto_list) > 1:
            proto = 0 * proto_list[0].data
            for i in proto_list:
                proto += i.data
            protos[label] = proto / len(proto_list)
        else:
            protos[label] = proto_list[0]

    return protos

def aggmargin_func(margin):
    """
    Returns the average of the weights.
    """

    for [label, proto_list] in margin.items():
        if len(proto_list) > 1:
            proto = 0 * proto_list[0].data
            for i in proto_list:
                proto += i.data
            margin[label] = proto / len(proto_list)
        else:
            margin[label] = proto_list[0]

    return margin

def proto_aggregation(local_protos_list):
    agg_protos_label = dict()
    for idx in local_protos_list:
        local_protos = local_protos_list[idx]
        for label in local_protos.keys():
            if label in agg_protos_label:
                agg_protos_label[label].append(local_protos[label])
            else:
                agg_protos_label[label] = [local_protos[label]]

    for [label, proto_list] in agg_protos_label.items():
        if len(proto_list) > 1:
            proto = 0 * proto_list[0].data
            zero = 0 * proto_list[0].data
            n=0
            for i in proto_list:
                proto += i.data
                if torch.equal(i.data,zero):
                    n=n+1
            agg_protos_label[label] = proto / (len(proto_list)-n)
        else:
            agg_protos_label[label] = proto_list[0].data

    return agg_protos_label

def find_combinations(lst, n, result, prefix=None):
    if prefix is None:
        prefix = []
    if n == 0:
        result.append(prefix[:])
        return
    for i in range(len(lst)):
        find_combinations(lst[i+1:], n-1, result, prefix + [lst[i]])


def min_max_normalization(tensor):
    # Find the minimum and maximum values
    min_val = torch.min(tensor)
    max_val = torch.max(tensor)

    # Perform min-max normalization
    if max_val!=0:
        normalized_tensor = (tensor - min_val) / (max_val - min_val)
    else:
        normalized_tensor = tensor

    return normalized_tensor

def Dirichlet(y_train, n_parties,alpha, K=10,  min_require_size = 1):
    '''
    K: 类别数
    n_parties: 用户数
    min_require_size: 确保用户是有数据的，至少有min_require_size个数据
    '''
    np.random.seed(1235)
    min_size = 0
    N = len(y_train[0])
    party2dataidx = {}
    while min_size < min_require_size:
        idx_batch = [[] for _ in range(n_parties)]

        for k in range(K):
            idx_k = list(y_train[k])
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(alpha, n_parties))
            # 在前面的for循环中，万一用户的数据已经超过 N / n_parties 则不再分配数据，令概率为0
            # proportions = np.array([p * (len(idx_j) < N / n_parties) for p, idx_j in zip(proportions, idx_batch)])
            # 对上面修改后的分布进行归一化
            proportions = proportions / proportions.sum()
            # 根据比例数据的累计和计算分割点
            proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            # np.split 按照分割点分割为多个子数组，之后再将这些多个子数组分别分配给用户
            idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
            # 确保用户是有数据的，至少有min_require_size个数据
            min_size = min([len(idx_j) for idx_j in idx_batch])

    for j in range(n_parties):
        np.random.shuffle(idx_batch[j])
        party2dataidx[j] = idx_batch[j]

    return party2dataidx

# def Dirichlet(y_train, n_parties,num_users,num_cluster, K=10, alpha=0.3, min_require_size = 1):
#     '''
#     K: 类别数
#     n_parties: 用户数
#     min_require_size: 确保用户是有数据的，至少有min_require_size个数据
#     '''
#     np.random.seed(1235)
#     min_size = 0
#     N = len(y_train[0])
#     party2dataidx = {}
#     while min_size < min_require_size:
#         idx_batch = [[] for _ in range(n_parties)]
#         list_num=[{} for _ in range(n_parties)]
#         for k in range(K):
#             idx_k = y_train[k]
#             np.random.shuffle(idx_k)
#             proportions = np.random.dirichlet(np.repeat(alpha, n_parties))
#             # 在前面的for循环中，万一用户的数据已经超过 N / n_parties 则不再分配数据，令概率为0
#             # proportions = np.array([p * (len(idx_j) < N / n_parties) for p, idx_j in zip(proportions, idx_batch)])
#             # 对上面修改后的分布进行归一化
#             proportions = proportions / proportions.sum()
#             # 根据比例数据的累计和计算分割点
#             proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
#             # np.split 按照分割点分割为多个子数组，之后再将这些多个子数组分别分配给用户
#             idxtolist = np.split(idx_k, proportions)
#             for key in range(n_parties):
#                 list_num[key][k]=len(idxtolist[key])
#             idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
#
#
#             # 确保用户是有数据的，至少有min_require_size个数据
#             min_size = min([len(idx_j) for idx_j in idx_batch])
#     for j in range(n_parties):
#         np.random.shuffle(idx_batch[j])
#         party2dataidx[j] = idx_batch[j]
#
#     user_group={}
#     user_num=[]
#     for j in range(num_cluster):
#         user_group[j]={}
#         user_cluster_num = []
#
#         for i in range(num_users):
#             user_cluster_num.append(list_num[i+j*num_users])  # 应该是num_users
#             user_group[j][i]=party2dataidx[i+j*num_users]
#
#         user_num.append(user_cluster_num)
#
#
#     return user_group,user_num


def exp_details(args):
    print('\nExperimental details:')
    print(f'    Model     : {args.model}')
    print(f'    Optimizer : {args.optimizer}')
    print(f'    Learning  : {args.lr}')
    print(f'    Global Rounds   : {args.epochs}\n')

    print('    Federated parameters:')
    if args.iid:
        print('    IID')
    else:
        print('    Non-IID')
    print(f'    Fraction of users  : {args.frac}')
    print(f'    Local Batch size   : {args.local_bs}')
    print(f'    Local Epochs       : {args.local_ep}\n')
    return
