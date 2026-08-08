import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import copy
import matplotlib.pyplot as plt
from dm01_input import *
from dm02_encoder_element import *

class SublayerConnection(nn.Module):
    def __init__(self,d_model,dropout=0.1):
        super().__init__()
        self.norm = LayerNormalization(d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self,x,sublayer):
        return self.norm(self.dropout(sublayer(x))+x)

x = use_position()

def mulit_sublayer(x):
    mulit_atten = MultiHeadAttention(512,8)
    return mulit_atten(x,x,x)

def fnn_sublayer(x):
    ffn = FeedForward(512,2048)
    return ffn(x)

if __name__ == "__main__":
    sub_mulit = SublayerConnection(512)
    sub_fnn = SublayerConnection(512)
    res1 = sub_mulit(x, mulit_sublayer)
    print(res1, res1.shape)
    res2 = sub_fnn(x, fnn_sublayer)
    print(res2, res2.shape)