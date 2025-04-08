import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import nbinom, norm
from scipy.optimize import minimize
from scipy.special import gammaln

# ZINB
def zinb_pmf(x, mu, beta, p):
    return (1 - p) * nbinom.pmf(x, beta, 1 / (1 + beta * mu)) + p * norm.pdf(x, loc=0,
                                                                             scale=np.sqrt(mu + p * mu ** 2))

# EM算法
def em_algorithm(data, max_iter):
    # 初始化模型参数
    mu = np.mean(data)
    beta = 1
    p = 0.5

    for _ in range(max_iter):
        # E步骤
        zero_probs = p * norm.pdf(0, loc=0, scale=np.sqrt(mu + p * mu ** 2)) / zinb_pmf(0, mu, beta, p)
        non_zero_probs = (1 - p) * nbinom.pmf(data, beta, 1 / (1 + beta * mu)) / zinb_pmf(data, mu, beta, p)

        # M步骤
        def neg_log_likelihood(params):
            mu, beta, p = params
            return -np.sum(np.log(zinb_pmf(data, mu, beta, p)))

        result = minimize(neg_log_likelihood, [mu, beta, p], method='L-BFGS-B')
        mu, beta, p = result.x

    return mu, beta, p


# NB
def NB_neg_log_likelihood(params, data):
    r, p = params
    # 保证r大于0且p在0和1之间
    if r <= 0 or not (0 < p < 1):
        return np.inf
    # 计算对数似然
    return -np.sum(nbinom.logpmf(data, r, p))

