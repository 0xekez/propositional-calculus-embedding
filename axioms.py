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

emb_size = 25
k = 3
d = 3
lr = 0.001
batch_size = 10
max_depth = 5

ax_simp   = Axiom(2, emb_size, k*emb_size, d)
ax_frege  = Axiom(3, emb_size, k*emb_size, d)
ax_transp = Axiom(2, emb_size, k*emb_size, d)
lstm      = em.LSTMCell(len(ss.symbols), emb_size)

embedding = em.embedder(lstm)

opt = torch.optim.Adam(
    (list(ax_simp.parameters()) +
     list(ax_frege.parameters()) +
     list(ax_transp.parameters()) +
     list(lstm.parameters())),
    lr=0.001
)
diff = nn.MSELoss()

for _ in range(1000):
    x = sample(batch_size, max_depth)
    opt.zero_grad()
    loss = 0
    for ph,ps,ch in x:
        phe,pse,che = embedding(ph),embedding(ps),embedding(ch)
        y  = embedding(ss.ax_simp(ph,ps))
        yp = ax_simp(phe,pse)
        loss += diff(y,yp)
        y  = embedding(ss.ax_frege(ph,ps,ch))
        yp = ax_frege(phe,pse,che)
        loss += diff(y,yp)
        y  = embedding(ss.ax_transp(ph,ps))
        yp = ax_transp(phe,pse)
        loss += diff(y,yp)
    loss.backward()
    opt.step()
    print(loss.detach().numpy())
