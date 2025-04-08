import torch
import torch.nn as nn

import substitution as ss
import embedding as em

class Axiom(nn.Module):
    def __init__(self, ary, emb_size, hidden_size, depth):
        super().__init__()
        layers = [nn.Linear(emb_size*ary, hidden_size)]
        for _ in range(depth):
            layers += [nn.Linear(hidden_size, hidden_size)]
            layers += [nn.ReLU()]
        layers += [nn.Linear(hidden_size, emb_size)]
        self.ary = ary
        self.model = nn.Sequential(*layers)

    def forward(self, *args):
        return self.model(torch.cat(args,dim=-1))

def sample(batch_size, max_depth, max_ary=3):
    return [[ss.sample_ast(max_depth) for _ in range(max_ary)] for _ in range(batch_size)]

emb_size = 64
k = 5
d = 5
lr = 0.001
batch_size = 20
max_depth = 5

ax_simp   = Axiom(2, emb_size, k*emb_size, d)
ax_frege  = Axiom(3, emb_size, k*emb_size, d)
ax_transp = Axiom(2, emb_size, k*emb_size, d)
enc       = em.Encoder(len(ss.symbols), emb_size)
dec       = em.Decoder(emb_size, len(ss.symbols))

embedding = em.embedder(enc)
unembed = em.train_unembedder(dec)

opt = torch.optim.Adam(
    (list(ax_simp.parameters()) +
     list(ax_frege.parameters()) +
     list(ax_transp.parameters()) +
     list(enc.parameters()) +
     list(dec.parameters())),
    lr=0.001
)
mse = nn.MSELoss()
collect  = lambda node: torch.cat(em.collect(node),dim=-1)
loss = lambda ast, yp: (
    mse(embedding(ast), yp) +
    mse(collect(em.tokenize_ast(ast)), collect(unembed(yp,ast)))
)

i=0
while True:
    x = sample(batch_size, max_depth)
    opt.zero_grad()
    l = 0
    for ph,ps,ch in x:
        phe,pse,che = embedding(ph),embedding(ps),embedding(ch)
        ast = ss.ax_simp(ph,ps)
        yp  = ax_simp(phe,pse)
        l  += loss(ast, yp)
        ast = ss.ax_frege(ph,ps,ch)
        yp  = ax_frege(phe,pse,che)
        l  += loss(ast,yp)
        ast = ss.ax_transp(ph,ps)
        yp  = ax_transp(phe,pse)
        l  += loss(ast,yp)
        i += 1
    if i%10==0:
        print(l.detach().numpy())
        print('🐱 ' + em.pp(ph))
        print('😿 ' + em.pp(em.unembed(dec,phe)))
    l.backward()
    opt.step()

# TODO:
# - non-train decoder, how's it looking..
# - try axioms that take the sum of the embedding of their arguments
