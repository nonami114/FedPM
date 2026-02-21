import numpy as np
import random
#
# # 区域编号函数
# def get_region_index(x, y, small_square_side, num_regions_per_side):
#     row = int(y // small_square_side)
#     col = int(x // small_square_side)
#     return row * num_regions_per_side + col
#
# # 计算每个用户与服务器的距离
# def calculate_distance(user, server):
#     return np.sqrt((user[0] - server[0]) ** 2 + (user[1] - server[1]) ** 2)
#
# def create_user(n_users):
#     # 设置正方形边长和用户数量
#     side_length = 1.2  # km
#
#     # 服务器位置（正方形中心）
#     server_position = (side_length / 2, side_length / 2)
#
#     users = []
#     distances_to_server = []
#
#     # 生成随机用户位置，确保距离服务器50m外
#     while len(users) < n_users:
#         x, y = random.uniform(0, side_length), random.uniform(0, side_length)
#         user = (x, y)
#         distance_to_server = calculate_distance(user, server_position)
#         if distance_to_server > 0.05:
#             users.append(user)
#             distances_to_server.append(distance_to_server)
#
#     # 将正方形区域划分为9个相同的小正方形区域
#     num_regions_per_side = 2
#     small_square_side = side_length / num_regions_per_side
#
#     # 生成二维列表记录每个区域中的距离信息
#     region_distances_to_server = [[] for _ in range(num_regions_per_side ** 2)]
#
#     # 生成二维列表记录每个区域中用户之间的距离信息
#     region_user_distances = [[[] for _ in range(n_users)] for _ in range(num_regions_per_side ** 2)]
#
#     # 将用户距离信息添加到相应的区域
#     user_regions = [[] for _ in range(num_regions_per_side ** 2)]
#     for user, distance_to_server in zip(users, distances_to_server):
#         region_index = get_region_index(user[0], user[1], small_square_side, num_regions_per_side)
#         region_distances_to_server[region_index].append(distance_to_server)
#         user_regions[region_index].append(user)
#
#     # 计算并记录每个区域中的用户与用户的距离
#     for region_index, region_users in enumerate(user_regions):
#         n_region_users = len(region_users)
#         region_user_distances[region_index] = [[0] * n_region_users for _ in range(n_region_users)]
#         for i in range(n_region_users):
#             for j in range(i + 1, n_region_users):
#                 user_distance = calculate_distance(region_users[i], region_users[j])
#                 region_user_distances[region_index][i][j] = user_distance
#                 region_user_distances[region_index][j][i] = user_distance
#
#     return region_distances_to_server, region_user_distances

import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


# 计算每个用户与服务器的距离
def calculate_distance(user, server):
    return np.sqrt((user[0] - server[0]) ** 2 + (user[1] - server[1]) ** 2)


# 生成用户数据
def create_user(n_users, side_length=1.2):
    # 服务器位置（正方形中心）
    server_position = (side_length / 2, side_length / 2)

    users = []
    distances_to_server = []

    # 生成随机用户位置，确保距离服务器50m外
    while len(users) < n_users:
        x, y = random.uniform(0, side_length), random.uniform(0, side_length)
        user = (x, y)
        distance_to_server = calculate_distance(user, server_position)
        if distance_to_server > 0.05:
            users.append(user)
            distances_to_server.append(distance_to_server)

    return users, distances_to_server


# 封装函数：生成用户、进行KMeans分簇、计算距离
def cluster_users_and_calculate_distances(n_users, n_clusters):
    # 生成用户数据
    users, distances_to_server = create_user(n_users)

    # 将用户位置转换为numpy数组
    user_positions = np.array(users)

    # 使用KMeans进行地理位置分簇
    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(user_positions)
    labels = kmeans.labels_

    # 初始化新的分簇距离列表
    cluster_distances_to_server = [[] for _ in range(n_clusters)]
    cluster_user_distances = [[] for _ in range(n_clusters)]

    # 按照KMeans的分簇结果计算每个簇中用户到服务器的距离和用户之间的距离
    cluster_users = [[] for _ in range(n_clusters)]
    for user, distance_to_server, label in zip(users, distances_to_server, labels):
        cluster_distances_to_server[label].append(distance_to_server)
        cluster_users[label].append(user)

    # 计算并记录每个簇中的用户与用户的距离
    for cluster_index, cluster in enumerate(cluster_users):
        n_cluster_users = len(cluster)
        user_distances = [[0] * n_cluster_users for _ in range(n_cluster_users)]
        for i in range(n_cluster_users):
            for j in range(i + 1, n_cluster_users):
                user_distance = calculate_distance(cluster[i], cluster[j])
                user_distances[i][j] = user_distance
                user_distances[j][i] = user_distance
        cluster_user_distances[cluster_index] = user_distances

    return cluster_distances_to_server, cluster_user_distances



