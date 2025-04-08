import numpy as np
import pandas as pd

from train import complete_train
from parse import parse_args

import warnings
warnings.filterwarnings("ignore")


argument = parse_args()

fd_data = pd.read_csv(argument.input_path)
data = fd_data.values
gene_row_data = data.astype(np.int32)
array_data = gene_row_data.T

final_imp = complete_train(array_data,
                           mid_dim_1=argument.mid_dim_1,
                           mid_dim_2=argument.mid_dim_2,
                           latent_dim=argument.latent_dim,
                           num_cluster=argument.num_cluster,
                           top_k=argument.top_k,
                           alpha=argument.alpha,
                           num_epoch=argument.num_epoch,
                           update_t=argument.update_t,
                           EM_iter=argument.EM_iter,
                           statis=argument.statis,
                           output_path=argument.output_path,
                           save_mtx_path=argument.save_mtx_path)
