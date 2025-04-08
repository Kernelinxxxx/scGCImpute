import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import math
import networkx as nx
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics import jaccard_score, accuracy_score
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler


def take_norm(data, cellwise_norm=True, log1p=True):
    data_norm = data.copy()
    # data_norm = data_norm.astype('float')
    if cellwise_norm:
        libs = data.sum(axis=1)
        norm_factor = np.diag(np.median(libs) / libs)
        data_norm = np.dot(norm_factor, data_norm)

    if log1p:
        data_norm = np.log2(data_norm + 1.)
    return data_norm


def get_cluster_label(data, n_cluster, n_cell, n_gene, npc=15):
    if n_cluster > 1:
        n = np.min((n_cell, n_gene))
        pca = PCA(n_components=n)
        pcs = pca.fit_transform(data)
        var = (pca.explained_variance_ratio_).cumsum()
        npc_raw = (np.where(var > 0.7))[0].min()  # number of PC used in K-means
        if npc_raw > npc:
            npc_raw = npc
        pcs = pcs[:, :npc_raw]
        # K-means clustering on PCs
        kmeans = KMeans(n_clusters=n_cluster, random_state=1).fit(StandardScaler().fit_transform(pcs))
        clustering_label = kmeans.labels_

    return pcs, clustering_label


def get_sigma(e_hat_adjacency, num_cell, num_gene, alpha=0.3):
    sigma = 5
    num_zeros = np.sum(e_hat_adjacency)
    zero_rate = num_zeros / (num_cell * num_gene)
    if zero_rate < 0.4:
        impute_min = np.sqrt(num_zeros * 0.3 * 1)
        impute_max = np.sqrt(num_zeros * 0.3 * 4)
    elif zero_rate > 0.4 and zero_rate < 0.7:
        impute_min = np.sqrt(num_zeros * 0.2 * 1)
        impute_max = np.sqrt(num_zeros * 0.2 * 4)
    else:
        impute_min = np.sqrt(num_zeros * 0.1 * 1)
        impute_max = np.sqrt(num_zeros * 0.1 * 4)

    for i in range(100):
        similarity_min = np.exp(-impute_max / (2 * sigma ** 2)) + alpha
        similarity_max = np.exp(-impute_min / (2 * sigma ** 2)) + alpha - 0.15
        if similarity_min > 0.9 and similarity_max > 0.9:
            out_sigma = sigma
            break
        else:
            sigma += 1

    return out_sigma


def get_data_info(cell_row_data):
    e_adjacency = (cell_row_data > 0) + 0
    e_hat_adjacency = (cell_row_data == 0) + 0

    num_cell = cell_row_data.shape[0]
    num_gene = cell_row_data.shape[1]

    return num_cell, num_gene, e_adjacency, e_hat_adjacency


def knn_get_adj(filter_data, raw_num_cell, top_k):
    adj_matrix = np.zeros((raw_num_cell, raw_num_cell))
    for i in range(raw_num_cell):
        distances = []
        for j in range(raw_num_cell):
            if i != j:
                dist_i_j = np.sqrt(np.sum(np.square(filter_data[i] - filter_data[j])))
                distances.append((j, dist_i_j))

        distances.sort(key=lambda x: x[1])
        neighbors = [distances[m][0] for m in range(top_k)]

        for neighbor in neighbors:
            adj_matrix[i][neighbor] = 1

    adj_matrix = (adj_matrix + adj_matrix.T) / 2

    return adj_matrix


def symmetric_normalized_laplacian(adjacency_matrix, raw_num_cell):
    # 计算A撇
    num_diag = []
    for t in range(raw_num_cell):
        num_diag.append(1)
    diag_matrix = np.diag(num_diag)
    A_pie = adjacency_matrix + diag_matrix

    # 计算度矩阵
    degree_matrix = np.diag(np.sum(A_pie, axis=1))

    # 计算 D^(-0.5) 矩阵
    degree_matrix_sqrt_inv = np.linalg.inv(np.sqrt(degree_matrix))

    # 计算对称归一化拉普拉斯矩阵
    symmetric_normalized_laplacian = np.dot(degree_matrix_sqrt_inv, np.dot(A_pie, degree_matrix_sqrt_inv))

    return symmetric_normalized_laplacian
