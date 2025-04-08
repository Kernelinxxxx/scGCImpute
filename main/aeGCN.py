import torch
import torch.nn as nn
import math


class GraphConvolution(nn.Module):
    def __init__(self, init_dim, mid_dim_1, mid_dim_2, latent_dim, use_bias=True):
        super(GraphConvolution, self).__init__()

        self.init_dim = init_dim
        self.mid_dim_1 = mid_dim_1
        self.mid_dim_2 = mid_dim_2
        self.latent_dim = latent_dim
        self.use_bias = use_bias

        self.weight_1 = nn.Parameter(torch.Tensor(init_dim, mid_dim_1))
        self.weight_2 = nn.Parameter(torch.Tensor(mid_dim_1, mid_dim_2))
        self.weight_3 = nn.Parameter(torch.Tensor(mid_dim_2, latent_dim))

        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.relu3 = nn.ReLU()

        if self.use_bias:
            self.bias_1 = nn.Parameter(torch.Tensor(mid_dim_1))
            self.bias_2 = nn.Parameter(torch.Tensor(mid_dim_2))
            self.bias_3 = nn.Parameter(torch.Tensor(latent_dim))
        else:
            self.register_parameter("bias_1", None)
            self.register_parameter("bias_2", None)
            self.register_parameter("bias_3", None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv_1 = 1. / math.sqrt(self.weight_1.size(1))
        stdv_2 = 1. / math.sqrt(self.weight_2.size(1))
        stdv_3 = 1. / math.sqrt(self.weight_3.size(1))

        self.weight_1.data.uniform_(-stdv_1, stdv_1)
        self.weight_2.data.uniform_(-stdv_2, stdv_2)
        self.weight_3.data.uniform_(-stdv_3, stdv_3)

        if self.use_bias:
            self.bias_1.data.uniform_(-stdv_1, stdv_1)
            self.bias_2.data.uniform_(-stdv_2, stdv_2)
            self.bias_3.data.uniform_(-stdv_3, stdv_3)

    def forward(self, input_data, adj):
        output_1 = self.relu1(torch.matmul(adj, torch.matmul(input_data, self.weight_1)) + self.bias_1)
        output_2 = self.relu2(torch.matmul(adj, torch.matmul(output_1, self.weight_2)) + self.bias_2)
        output_3 = self.relu3(torch.matmul(adj, torch.matmul(output_2, self.weight_3)) + self.bias_3)

        return output_3


class GCN(nn.Module):
    def __init__(self, init_dim, mid_dim_1, mid_dim_2, latent_dim, num_cluster):
        super(GCN, self).__init__()

        self.encoder_gc = GraphConvolution(init_dim, mid_dim_1, mid_dim_2, latent_dim, use_bias=True)
        self.decoder_gc = GraphConvolution(latent_dim, mid_dim_2, mid_dim_1, init_dim, use_bias=True)

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, num_cluster),
            nn.LogSoftmax(dim=1)
        )
        """
        self.fc = nn.Sequential(
            nn.Linear(init_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, init_dim),
            nn.ReLU(inplace=True)
        )
        """

    def forward(self, x, adj):
        gc_hidden_out = self.encoder_gc(x, adj)
        calss_out = self.classifier(gc_hidden_out)
        gc_restore_out = self.decoder_gc(gc_hidden_out, adj)
        # output = self.fc(gc_restore_out)

        return calss_out, gc_restore_out
