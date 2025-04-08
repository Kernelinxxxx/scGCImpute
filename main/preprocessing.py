import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.stats import nbinom, norm
from scipy.optimize import minimize
from scipy.special import gammaln
from statis import zinb_pmf, em_algorithm, NB_neg_log_likelihood
from utils import get_data_info


def get_final_DR_matrix(counts, EM_iter=50, statis="ZINB", save_mtx_path="../output/constraint_matrix.csv"):
    num_cell, num_gene, e_adjacency, e_hat_adjacency = get_data_info(counts)

    if statis == "ZINB":
        # cell as sample
        params_list = []
        for i in range(num_cell):
            [mu_estimate, beta_estimate, p_estimate] = em_algorithm(counts[i], max_iter=EM_iter)
            params_list.append([mu_estimate, beta_estimate, p_estimate])

        DR_list = []
        for i in range(num_cell):
            mu, beta, p = params_list[i]
            dropout_rate = ((1 - p) * nbinom.pmf(0, beta, 1 / (1 + beta * mu))) / (
                        p + (1 - p) * nbinom.pmf(0, beta, 1 / (1 + beta * mu)))
            DR_list.append(dropout_rate)

        DR_array = np.array(DR_list)
        DR = np.expand_dims(DR_array, axis=1)

        # gene as sample
        params_list_gene = []
        for i in range(num_gene):
            [mu_estimate, beta_estimate, p_estimate] = em_algorithm(counts.T[i], max_iter=EM_iter)
            params_list_gene.append([mu_estimate, beta_estimate, p_estimate])

        DR_list_gene = []
        for i in range(num_gene):
            mu, beta, p = params_list_gene[i]
            dropout_rate = ((1 - p) * nbinom.pmf(0, beta, 1 / (1 + beta * mu))) / (
                        p + (1 - p) * nbinom.pmf(0, beta, 1 / (1 + beta * mu)))
            DR_list_gene.append(dropout_rate)

        gene_DR_array = np.array(DR_list_gene)
        gene_DR = np.expand_dims(gene_DR_array, axis=1)

        cell_min_rate = np.min(DR_array)
        cell_max_rate = np.max(DR_array)
        norm_cell_DR = (DR - cell_min_rate) / (cell_max_rate - cell_min_rate)
        norm_cell_DR_matrix = e_hat_adjacency * norm_cell_DR

        gene_min_rate = np.min(gene_DR_array)
        gene_max_rate = np.max(gene_DR_array)
        norm_gene_DR = (gene_DR - gene_min_rate) / (gene_max_rate - gene_min_rate)
        norm_gene_DR_matrix = (e_hat_adjacency.T) * norm_gene_DR

        final_DR_matrix = 0.5 * (norm_cell_DR_matrix + norm_gene_DR_matrix.T)

    elif statis == "NB":
        params_list = []
        for i in range(num_cell):
            sample_mean_r = (np.mean(counts[i])).astype(np.int32)
            initial_params = np.array(sample_mean_r, 0.5)
            result = minimize(NB_neg_log_likelihood, initial_params, args=(counts[i],),
                              bounds=[(0.001, None), (0.001, 0.999)])
            [r_estimate, p_estimate] = result.x
            params_list.append([r_estimate, p_estimate])

        DR_list = []
        for i in range(num_cell):
            r, p = params_list[i]
            dropout_rate = np.exp(gammaln(r) - gammaln(r) - gammaln(1) + r * np.log(p))
            DR_list.append(dropout_rate)

        DR_array = np.array(DR_list)
        DR = np.expand_dims(DR_array, axis=1)

        params_list_gene = []
        for i in range(num_gene):
            sample_mean_r = (np.mean(counts.T[i])).astype(np.int32)
            initial_params = [sample_mean_r, 0.5]
            result = minimize(NB_neg_log_likelihood, initial_params, args=(counts.T[i],),
                              bounds=[(0.001, None), (0.001, 0.999)])
            [r_estimate, p_estimate] = result.x
            params_list_gene.append([r_estimate, p_estimate])

        DR_list_gene = []
        for i in range(num_gene):
            r, p = params_list_gene[i]
            dropout_rate = np.exp(gammaln(r) - gammaln(r) - gammaln(1) + r * np.log(p))
            DR_list_gene.append(dropout_rate)

        gene_DR_array = np.array(DR_list_gene)
        gene_DR = np.expand_dims(gene_DR_array, axis=1)

        cell_min_rate = np.min(DR_array)
        cell_max_rate = np.max(DR_array)
        norm_cell_DR = (DR - cell_min_rate) / (cell_max_rate - cell_min_rate)
        norm_cell_DR_matrix = e_hat_adjacency * norm_cell_DR

        gene_min_rate = np.min(gene_DR_array)
        gene_max_rate = np.max(gene_DR_array)
        norm_gene_DR = (gene_DR - gene_min_rate) / (gene_max_rate - gene_min_rate)
        norm_gene_DR_matrix = (e_hat_adjacency.T) * norm_gene_DR

        final_DR_matrix = 0.5 * (norm_cell_DR_matrix + norm_gene_DR_matrix.T)

    else:
        raise KeyError("At present, only 'ZINB' and 'NB' are available for fitting the data distribution, and we will continue to improve them in the future.")

    cell_name_list = []
    for i in range(num_cell):
        cell_name_list.append("V{}".format(i + 1))
    cell_name = np.array(cell_name_list)

    df = pd.DataFrame(final_DR_matrix.T, columns=cell_name)
    df.to_csv(save_mtx_path, index=False)

    return final_DR_matrix
