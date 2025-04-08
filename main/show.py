import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from utils import take_norm


cellinfo = pd.read_csv("../dataset/five_groups_label.csv")
Y = cellinfo.values
len_Y = Y.shape[0]

label = []
for i in range(len_Y):
    if Y[i] == "Group1":
        label.append(0)
    elif Y[i] == "Group2":
        label.append(1)
    elif Y[i] == "Group3":
        label.append(2)
    elif Y[i] == "Group4":
        label.append(3)
    elif Y[i] == "Group5":
        label.append(4)

array_label = np.array(label)
unique_label = np.unique(array_label)
num_class = len(unique_label)

# complete data
fd_true_data = pd.read_csv("../dataset/complete_data_with_rowname.csv", index_col=0)
true_data = fd_true_data.values
true_gene_row_data = true_data.astype(np.float32)
norm_true_data = take_norm(true_gene_row_data.T)

# dropout data
fd_data = pd.read_csv("../dataset/dropout_50_percent.csv", header=0)
data = fd_data.values
gene_row_data = data.astype(np.float32)
array_data = (gene_row_data.T).astype(np.int32)
cell_row_data = take_norm(gene_row_data.T)

# impute data
fd_imp_data = pd.read_csv("../output/scGCImpute_imp.csv")
imp_data = fd_imp_data.values
imp_gene_row_data = imp_data.astype(np.int32)
final_imp = imp_gene_row_data.T

# true data figure
pca_true_data = PCA(n_components=50).fit_transform(norm_true_data)
tsne_true_data = TSNE(n_components=2).fit_transform(pca_true_data)

fig = plt.figure(figsize=(4,4))
for i in range(num_class):
    plt.scatter(tsne_true_data[array_label==unique_label[i],0],
                tsne_true_data[array_label==unique_label[i],1],
                s=5,label = unique_label[i] )
plt.title('True data')
plt.xticks([])
plt.yticks([])

ax = plt.gca()
ax.spines['top'].set_color('none')
ax.spines['bottom'].set_color('none')
ax.spines['left'].set_color('none')
ax.spines['right'].set_color('none')

plt.show()

# dropout data figure
pca_raw_data = PCA(n_components=50).fit_transform(cell_row_data)
tsne_raw_data = TSNE(n_components=2).fit_transform(pca_raw_data)

fig = plt.figure(figsize=(4,4))
for i in range(num_class):
    plt.scatter(tsne_raw_data[array_label==unique_label[i],0],
                tsne_raw_data[array_label==unique_label[i],1],
                s=5,label = unique_label[i] )
plt.title('Raw data')
plt.xticks([])
plt.yticks([])

ax = plt.gca()
ax.spines['top'].set_color('none')
ax.spines['bottom'].set_color('none')
ax.spines['left'].set_color('none')
ax.spines['right'].set_color('none')

plt.show()

# impute figure
pca_data = PCA(n_components=50).fit_transform(final_imp)
tsne_data = TSNE(n_components=2).fit_transform(pca_data)

fig = plt.figure(figsize=(4,4))
for i in range(num_class):
    plt.scatter(tsne_data[array_label == unique_label[i], 0],
                tsne_data[array_label == unique_label[i], 1],
                s=5, label=unique_label[i])
plt.title('scGCImpute')
plt.xticks([])
plt.yticks([])

ax = plt.gca()
ax.spines['top'].set_color('none')
ax.spines['bottom'].set_color('none')
ax.spines['left'].set_color('none')
ax.spines['right'].set_color('none')

plt.show()
