import torch
import torch.nn as nn
import numpy as np
import math
import matplotlib.pyplot as plt

class Embedding(nn.Module):
    def __init__(self,vocab_size,d_model):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embd = nn.Embedding(vocab_size,d_model)
    def forward(self,x):
        return self.embd(x)*math.sqrt(self.d_model)
    
def dm01_embedding():
    vocab_size , d_model = 1000,512
    my_embed = Embedding(vocab_size,d_model)
    x = torch.tensor([
        #['我','爱','你'],
        #['你','爱','我']
        [1,2,3],
        [3,2,1]
    ])
    res = my_embed(x)
    print(res,res.shape)

class PositionalEncodeing(nn.Module):
    def __init__(self,d_model,dropout,max_len=60):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len,d_model)
        position = torch.arange(0,max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0,d_model,2)*(-math.log(10000.0)/d_model))
        print(div_term.shape)
        position_value = position * div_term
        pe[:,0::2] = torch.sin(position_value)
        pe[:,1::2] = torch.cos(position_value)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe',pe)
    def forward(self,x):
        x = x+self.pe[:,:x.size(1)]
        return self.dropout(x)
def use_position():
    vocab_szie,d_model = 1000,512
    my_embed = Embedding(vocab_szie,d_model)
    x = torch.tensor([
        #['我','爱','你'],
        #['你','爱','我']
        [1,2,3],
        [3,2,1]
    ])
    embed = my_embed(x)
    my_pos = PositionalEncodeing(512,0.1,60)
    pos_x = my_pos(embed)
    return pos_x
if __name__ == "__main__":
    #dm01_embedding()
    res = use_position()
    print(res)