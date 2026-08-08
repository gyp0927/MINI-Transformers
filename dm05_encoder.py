from dm03_encoder_sublayer import *
from dm01_input import *
from dm02_encoder_element import *
from dm04_encoder_layer import *

class Encoder(nn.Module):
    def __init__(self,layer,N):
        super().__init__()
        self.layers = clones(layer,N)
        self.norm = LayerNormalization(layer.d_model)
    def forward(self,x,mask):
        for layer in self.layers:
            x = layer(x,mask)
        return self.norm(x)
def use_encoder():
    x = use_position()

    mulit_head = MultiHeadAttention(512,8)

    feed_forward = FeedForward(512,2048)

    encoder_layer = EncoderLayer(512,mulit_head,feed_forward)

    encoder = Encoder(encoder_layer,6)

    mask = torch.zeros(2,3,3)

    encoder_out = encoder(x,mask)
    print(encoder_out)
    print(encoder_out.shape)
    return encoder_out
if __name__ == "__mian__":
    use_encoder()