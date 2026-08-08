from dm07_decoder import *


class Generator(nn.Module):
    def __init__(self,d_model,vocab_size):
        super().__init__()
        self.linear = nn.Linear(d_model,vocab_size)
    def forward(self,x):
        x = self.linear(x)
        return F.log_softmax(x,dim=-1)
def use_gen():
    res = use_decoder()
    gen = Generator(512,1000)
    out = gen(res)
    print(out.shape,out)
    log_probs = out[0,0]
    probs = torch.exp(log_probs)
    print(probs)
    print(torch.sum(probs))
if __name__ == '__main__':
    use_gen()