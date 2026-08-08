from dm03_encoder_sublayer import *
from dm01_input import *
from dm02_encoder_element import *

class EncoderLayer(nn.Module):
    def __init__(self,d_model,self_atten,feed_forward,dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.self_atten = self_atten
        self.feed_forward = feed_forward
        self.dropout = nn.Dropout(dropout)
        self.sublayer = clones(SublayerConnection(d_model,dropout),2)

    def forward(self,x,mask):
        x = self.sublayer[0](x , lambda x : self.self_atten(x,x,x,mask))
        x = self.sublayer[1](x , lambda x: self.feed_forward(x))
        return x

def use_encoder_layer():
    pos_x = use_position()
    mulit_head = MultiHeadAttention(512,8)
    feed_forward = FeedForward(512,2048)
    encoderlayer = EncoderLayer(512,mulit_head,feed_forward)
    mask = torch.zeros(2,3,3)
    output = encoderlayer(pos_x,mask)
    print(f'编码器层对象：{output},编码器的形状{output.shape}')
    print(encoderlayer)
if __name__ == "__main__":
    use_encoder_layer()
