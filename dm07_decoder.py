from dm06_decoder_layer import *


class Decoder(nn.Module):
    def __init__(self,layer,N):
        super().__init__()
        self.layers = clones(layer,N)
        self.norm = LayerNormalization(layer.d_model)
    def forward(self,x,encoder_output,source_mask,target_mask):
        for layer in self.layers:
            x = layer(x,encoder_output,source_mask,target_mask)
        return self.norm(x)
def use_decoder():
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
    my_decoder = Decoder(my_decoder_layer,6)
    res = my_decoder(pos_y,encoder_output,source_mask,target_mask)
    print(res.shape)
    print(my_decoder_layer)
    return res
if __name__ == "__main__":
    use_decoder()
