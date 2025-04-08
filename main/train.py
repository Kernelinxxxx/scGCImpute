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
from utils import get_data_info,get_cluster_label,knn_get_adj,symmetric_normalized_laplacian,get_sigma, take_norm
from GKloss import GKLoss
from aeGCN import GCN
from preprocessing import get_final_DR_matrix


def train_in_cpu(data, mid_dim_1, mid_dim_2, latent_dim,
                 num_cluster=9, top_k=5, alpha=0.3, num_epoch=2100, update_t=300):

    norm_cell_row_data = take_norm(data)
    tensor_norm_data = torch.tensor(norm_cell_row_data, dtype=torch.float32)
    num_cell, num_gene, e_adjacency, e_hat_adjacency = get_data_info(norm_cell_row_data)

    init_dim = num_gene

    tensor_e_adjacency = torch.tensor(e_adjacency)
    tensor_e_hat_adjacency = torch.tensor(e_hat_adjacency)

    sigma = get_sigma(e_hat_adjacency, num_cell, num_gene)

    imputes = []

    for i in range(3):
        print("num_cluster = {}".format(num_cluster - 1 + i))
        pca_filter_data, pre_label = get_cluster_label(norm_cell_row_data, n_cluster=num_cluster - 1 + i,
                                                       n_cell=num_cell, n_gene=num_gene)
        pca_knn_adj = knn_get_adj(pca_filter_data, raw_num_cell=num_cell, top_k=top_k)
        laplacian_matrix = symmetric_normalized_laplacian(pca_knn_adj, raw_num_cell=num_cell)
        tensor_laplacian_matrix = torch.tensor(laplacian_matrix, dtype=torch.float32)

        tensor_pre_label = torch.tensor(pre_label, dtype=torch.int64)
        gcn_model = GCN(init_dim, mid_dim_1, mid_dim_2, latent_dim, num_cluster - 1 + i)
        citerion_1 = nn.NLLLoss()
        citerion_2 = nn.MSELoss()
        citerion_3 = GKLoss(alpha=alpha, sigma=sigma)
        optimizer = torch.optim.Adam(gcn_model.parameters(), lr=0.001)

        for t in range(num_epoch + 1):
            class_out, impute_out = gcn_model(tensor_norm_data, tensor_laplacian_matrix)

            if t / update_t > 4:
                loss_1 = citerion_1(class_out, tensor_pre_label)
                loss_2 = citerion_2(impute_out * tensor_e_adjacency, tensor_norm_data * tensor_e_adjacency)
                loss_3 = citerion_3(impute_out * tensor_e_hat_adjacency)

                if loss_3 < -1.0:
                    loss = 0.9 * loss_1 + 0.1 * loss_2
                else:
                    loss = 0.9 * loss_1 + 0.1 * (loss_2 + loss_3)
            else:
                loss = citerion_1(class_out, tensor_pre_label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if t > 0 and t % update_t == 0 and t / update_t <= 3:
                array_imp_out = impute_out.detach().numpy()
                # pca_filter_data, new_pre_label = get_cluster_label(array_imp_out, n_cluster=num_cluster-1+i, n_cell=num_cell, n_gene=num_gene)
                pca_filter_data = PCA(n_components=15).fit_transform(array_imp_out)
                # top_k += 5
                new_knn_adj = knn_get_adj(pca_filter_data, raw_num_cell=num_cell, top_k=top_k)
                new_laplacian_daj = symmetric_normalized_laplacian(new_knn_adj, raw_num_cell=num_cell)
                tensor_laplacian_matrix = torch.tensor(new_laplacian_daj, dtype=torch.float32)
                # new_pre_label
            if t % update_t == 0:
                print("Epoch = {}, loss = {}".format(t, loss))

        imputes.append(impute_out.detach())

    impute = torch.zeros((num_cell, num_gene))
    for i in range(3):
        impute += imputes[i]

    imp_data = impute / 3

    imp_array_data = imp_data.numpy()

    return imp_array_data, e_adjacency, e_hat_adjacency


def complete_train(data,
                   mid_dim_1,
                   mid_dim_2,
                   latent_dim,
                   num_cluster=9,
                   top_k=5,
                   alpha=0.3,
                   num_epoch=2100,
                   update_t=300,
                   EM_iter=50,
                   statis="ZINB",
                   output_path="../output/scGCImpute_imp.csv",
                   save_mtx_path="../output/constraint_matrix.csv"):
    num_cell = data.shape[0]
    norm_cell_row_data = take_norm(data)
    imp_array_data, e_adjacency, e_hat_adjacency = train_in_cpu(data,
                                                                mid_dim_1,
                                                                mid_dim_2,
                                                                latent_dim,
                                                                num_cluster,
                                                                top_k, alpha,
                                                                num_epoch,
                                                                update_t)

    final_DR_matrix = get_final_DR_matrix(data, EM_iter, statis=statis, save_mtx_path=save_mtx_path)

    final_imp = e_adjacency * norm_cell_row_data + (1 - final_DR_matrix) * imp_array_data * e_hat_adjacency

    cell_name_list = []
    for i in range(num_cell):
        cell_name_list.append("Cell{}".format(i+1))
    cell_name = np.array(cell_name_list)

    df = pd.DataFrame(final_imp.T, columns=cell_name)
    df.to_csv(output_path, index=False)

    return final_imp

