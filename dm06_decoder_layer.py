from dm05_encoder import *
import copy
import math
class DecoderLayer(nn.Module):
    def __init__(self,d_model,self_atten,src_atten,feed_forward,dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.self_atten = self_atten
        self.src_atten = src_atten
        self.feed_forward = feed_forward
        self.layers = clones(SublayerConnection(d_model,dropout),3)
    def forward(self,x,encoder_output,source_mask,target_mask):
        x = self.layers[0](x,lambda x:self.self_atten(x,x,x,target_mask))
        x = self.layers[1](x,lambda x:self.src_atten(x,encoder_output,encoder_output,source_mask))
        x = self.layers[2](x, lambda x:self.feed_forward(x))
        return x
def use_decoder_layer():
    y = torch.LongTensor([
        [1,2,3],
        [5,6,7]
    ])
    my_embed = Embedding(1000,512)
    embed_y = my_embed(y)
    my_position = PositionalEncodeing(512,0.1,60)
    pos_y = my_position(embed_y)
    mulit_atten = MultiHeadAttention(512,8)
    self_atten = copy.deepcopy(mulit_atten)
    src_atten = copy.deepcopy(mulit_atten)
    feed_forward = FeedForward(512,2048)
    encoder_output = use_encoder()
    source_mask = torch.zeros(2,3,3)
    target_mask = torch.zeros(2,3,3)
    my_decoder_layer = DecoderLayer(512,self_atten,src_atten,feed_forward)
    res = my_decoder_layer(pos_y,encoder_output,source_mask,target_mask)
    print(res.shape)
    print(my_decoder_layer)
if __name__ == "__main__":
    use_decoder_layer()