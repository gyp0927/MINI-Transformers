import torch




torch.manual_seed(23)
input =torch.randint(1,10,(5,5))
print(f'input:{input},shape:{input.shape}')

mask = torch.tensor([
    [1,0,0,0,0],
    [2,3,0,0,0],
    [2,5,6,0,0],
    [6,5,7,5,0],
    [9,5,6,4,3]
])
mask[mask!=0]=1
print(mask,mask.shape)
res = torch.masked_fill(input,mask==0,-1e9)
print(res)