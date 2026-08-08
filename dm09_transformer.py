from dm08_output import *


class Transform(nn.Module):
    def __init__(self,source_embed,encoder,target_embed,decoder,generator):
        super().__init__()
        self.source_embed = source_embed
        self.encoder = encoder
        self.target_embed = target_embed
        self.decoder = decoder
        self.generator = generator
    def forward(self,source_x,target_y,source_mask,target_mask):
        encoder_result = self.encode(source_x,source_mask)
        decoder_result = self.decode(target_y,encoder_result,source_mask,target_mask)
        out = self.generator(decoder_result)
        return out
    def encode(self,source_x,source_mask):
        embed_x = self.source_embed(source_x)
        return self.encoder(embed_x,source_mask)
    def decode(self,target_y,encoder_result,source_mask,target_mask):
        embed_y = self.target_embed(target_y)
        return self.decoder(embed_y,encoder_result,source_mask,target_mask)
def use_transform():
    c = copy.deepcopy
    source_embed = Embedding(1000,512)
    source_pos = PositionalEncodeing(512,0.1,500)
    self_atten = MultiHeadAttention(512,8)
    ff = FeedForward(512,2048)
    dropout_p = 0.2
    my_encoder_layer = EncoderLayer(512,self_atten,ff,dropout_p)
    my_encoder = Encoder(my_encoder_layer,6)

    target_embed = Embedding(1000,512)
    target_pos = PositionalEncodeing(512,0.1,500)
    self_atten1 = c(self_atten)
    source_atten = c(self_atten)
    ff1 = c(ff)
    my_decoder_layer = DecoderLayer(512,self_atten1,source_atten,ff1,dropout_p)
    my_decoder = Decoder(my_decoder_layer,6)

    gen = Generator(512,1000)

    my_transform = Transform(
        nn.Sequential(
            source_embed,source_pos
        ),
        my_encoder,
        nn.Sequential(
            target_embed,target_pos
        ),
        my_decoder,
        gen
    )
    print(my_transform)
    source_x = torch.LongTensor([[1,2,3],[4,5,6]])
    target_y = torch.LongTensor([[1,5,4],[6,9,7]])
    source_mask = torch.zeros(2,3,3)
    target_mask = torch.zeros(2,3,3)
    res = my_transform(source_x,target_y,source_mask,target_mask)
    print(res)
    print(res.shape)
if __name__ == '__main__':
    use_transform()
