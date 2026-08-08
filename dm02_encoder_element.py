import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import copy
import matplotlib.pyplot as plt
from dm01_input import *

def dm01_test_triu():
    arr = [
        [1,1,1,1,1],
        [2,2,2,2,2],
        [3,3,3,3,3],
        [4,4,4,4,4],
        [5,5,5,5,5]
    ]
    print(np.triu(arr))
    print(np.triu(arr,k=1))
    print(np.triu(arr,k=2))
def dm02_test_triu(size):
    temp = np.triu(m=np.ones((1,size,size)),k=1).astype('uint8')
    print(temp)
    return torch.from_numpy(1-temp)
def dm03_test_mask():
    plt.figure(figsize=(5,5))
    plt.imshow(dm02_test_triu(5)[0])
    plt.show()
def my_attention(query,key,value,mask=None,dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query,key.transpose(-2,-1))/math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask==0,-1e9)
    p_atten = F.softmax(scores,dim=-1)
    if dropout is not None:
        p_atten = dropout(p_atten)
    return torch.matmul(p_atten,value),p_atten
def use_attention():
    position_x = use_position()
    query = key = value = position_x
    res1,p_atten1 = my_attention(query,key,value)
    print(res1)
    print(p_atten1)
    mask = torch.zeros(2,3,3)
    res2,p_atten2 = my_attention(query,key,value,mask)
    print(res2)
    print(p_atten2)
def clones(module,N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])
class MultiHeadAttention(nn.Module):
    def __init__(self,embed_dim,head,dropout=0.1):
        super().__init__()
        assert embed_dim % head == 0
        self.d_k = embed_dim // head
        self.head = head
        self.linear = clones(nn.Linear(embed_dim,embed_dim),4)
        self.dropout = nn.Dropout(p=dropout)
        self.atten = None
    def forward(self,query,key,value,mask = None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        self.batch = query.size(0)
        query,key,value =[
            model(x).view(self.batch,-1,self.head,self.d_k).transpose(1,2)
            for model,x in zip(self.linear,(query,key,value))
        ]
        x,self.atten = my_attention(query,key,value,mask,self.dropout)
        atten_x = x.transpose(1,2).contiguous().view(self.batch,-1,self.head*self.d_k)
        return self.linear[-1](atten_x)
def use_mulithead():
    my_atten = MultiHeadAttention(512,8)
    pos_x = use_position()
    print(pos_x.shape)
    query = key = value = pos_x
    mask = torch.zeros(2,3,3)
    res = my_atten(query,key,value,mask)
    print(res,res.shape)
    return res
class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff,dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model,d_ff)
        self.linear2 = nn.Linear(d_ff,d_model)
        self.dropout = nn.Dropout(p=dropout)
    def forward(self,x):
        x = self.linear1(x)
        x = self.dropout(F.relu(x))
        x = self.linear2(x)
        return x
def use_ff():
    atten_x = use_mulithead()
    my_ff = FeedForward(512,2048)
    res = my_ff(atten_x)
    print(res,res.shape)
    return res
class LayerNormalization(nn.Module):
    def __init__(self,features,eps=1e-6):
        super().__init__()
        self.a = nn.Parameter(torch.ones(features))
        self.b = nn.Parameter(torch.zeros(features))
        self.eps = eps
    def forward(self,x):
        x_mean = x.mean(-1,keepdim = True)
        x_std = x.std(-1,keepdim = True)
        return self.a*(x-x_mean)/(x_std*self.eps)+self.b
def use_ln():
    my_ffn = use_ff()
    my_ln = LayerNormalization(512)
    res = my_ln(my_ffn)
    print(res,res.shape)
    return res
if __name__ == "__main__":
    #dm01_test_triu()
    #print(dm02_test_triu(5)[0])
    #dm03_test_mask()
    #use_attention()
    #clones(module,5)
    #res = use_mulithead()
    #res = use_ff()
    res = use_ln()