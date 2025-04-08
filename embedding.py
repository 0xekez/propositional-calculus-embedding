import math
import torch
import torch.nn as nn

import substitution as ss

tokenize_ast = lambda node: ss.node(torch.tensor([[x==ss.label(node) for x in ss.symbols]],
                                                     dtype=torch.float32),
                                        *[tokenize_ast(n) for n in ss.children(node)])

def embedder(encoder):
    embed = lambda node: encoder(ss.label(node), [embed(n) for n in ss.children(node)])
    return lambda node: embed(tokenize_ast(node))

# during unembedding training, we force the resulting tree to have the
# same shape as ground truth.
def train_unembedder(decoder):
    def unembed(embedding, truth):
        x, c = decoder(embedding)
        return ss.node(x, *[unembed(e, t) for e,t in zip(c, ss.children(truth))])
    return unembed

def unembed(decoder, embedding):
    x, (lc,rc) = decoder(embedding)
    symb = ss.symbols[x.argmax()]
    children = []
    if symb == '-':
        children += [unembed(decoder, rc)]
    elif symb == '->':
        children += [unembed(decoder, lc), unembed(decoder, rc)]
    return ss.node(symb, *children)

def pp(node):
    children = ss.children(node)
    label = ss.label(node)
    l = '' if len(children)<1 else f' {pp(children[0])}'
    r = '' if len(children)<2 else f' {pp(children[1])}'
    return f'({label}{l}{r})'

def collect(node):
    return [ss.label(node)] + [x for c in ss.children(node) for x in collect(c)]

# Decode/Encode blocks from _Efficient generator of mathematical
# expressions for symbolic regression_ by Sebastian Mežnar, Sašo
# Džeroski, & Ljupčo Todorovski.
#
# https://github.com/smeznar/HVAE/blob/c02a1ca3717050257790258f9b01b4e9e0c048ae/src/model.py
class Encoder(nn.Module):
    def __init__(self, n_symbols, embed_size):
        super().__init__()
        self.embed_size = embed_size
        self.wir = nn.Linear(n_symbols, embed_size)
        self.whr = nn.Linear(2*embed_size, embed_size)
        self.wiz = nn.Linear(n_symbols, embed_size)
        self.whz = nn.Linear(2 * embed_size, embed_size)
        self.win = nn.Linear(n_symbols, embed_size)
        self.whn = nn.Linear(2 * embed_size, embed_size)
        torch.nn.init.xavier_uniform_(self.wir.weight)
        torch.nn.init.xavier_uniform_(self.whr.weight)
        torch.nn.init.xavier_uniform_(self.wiz.weight)
        torch.nn.init.xavier_uniform_(self.whz.weight)
        torch.nn.init.xavier_uniform_(self.win.weight)
        torch.nn.init.xavier_uniform_(self.whn.weight)

    def forward(self, x, children):
        assert len(children) <= 2
        children = [
            children[i] if i < len(children) else torch.zeros((1, self.embed_size)) for i in range(2)
        ]
        h = torch.cat(children, dim=1)
        r = torch.sigmoid(self.wir(x) + self.whr(h))
        z = torch.sigmoid(self.wiz(x) + self.whz(h))
        n = torch.tanh(self.win(x) + r * self.whn(h))
        return (1 - z) * n + (z / 2) * children[0] + (z / 2) * children[1]

class Decoder(nn.Module):
    def __init__(self, embed_size, n_symbols):
        super().__init__()
        self.embed_size = embed_size
        self.h2o = nn.Linear(embed_size, n_symbols)
        self.wir = nn.Linear(in_features=n_symbols, out_features=2*embed_size)
        self.whr = nn.Linear(in_features=embed_size, out_features=2*embed_size)
        self.wiz = nn.Linear(in_features=n_symbols, out_features=2*embed_size)
        self.whz = nn.Linear(in_features=embed_size, out_features=2*embed_size)
        self.win = nn.Linear(in_features=n_symbols, out_features=2*embed_size)
        self.whn = nn.Linear(in_features=embed_size, out_features=2*embed_size)
        torch.nn.init.xavier_uniform_(self.wir.weight)
        torch.nn.init.xavier_uniform_(self.whr.weight)
        torch.nn.init.xavier_uniform_(self.wiz.weight)
        torch.nn.init.xavier_uniform_(self.whz.weight)
        torch.nn.init.xavier_uniform_(self.win.weight)
        torch.nn.init.xavier_uniform_(self.whn.weight)

    def forward(self, h):
        x = self.h2o(h).sigmoid()
        r = torch.sigmoid(self.wir(x) + self.whr(h))
        z = torch.sigmoid(self.wiz(x) + self.whz(h))
        n = torch.tanh(self.win(x) + r * self.whn(h))
        dh = h.repeat(1, 2)
        out = (1 - z) * n + z * dh
        return x, torch.split(out, self.embed_size, dim=1)

# training

def sample(batch_size, max_depth, max_ary=3):
    return [ss.sample_ast(max_depth) for _ in range(batch_size)]

batch_size = 20
max_depth = 5
emb_size = 64

crs = nn.MSELoss()
enc = Encoder(len(ss.symbols), emb_size)
dec = Decoder(emb_size, len(ss.symbols))

emb = embedder(enc)
unemb = train_unembedder(dec)

opt = torch.optim.Adam(list(enc.parameters())+list(dec.parameters()), lr=0.001)

agg = lambda node: torch.cat(collect(node),dim=-1)
def loss(ast, emb):
    y = agg(tokenize_ast(ast))
    fx = agg(unemb(emb,ast))
    return crs(y, fx)

i=0
while True:
    i += 1
    x = sample(batch_size, max_depth)
    opt.zero_grad()
    l = 0
    for ast in x:
        l += loss(ast, emb(ast))
    l.backward()
    opt.step()
    if i%10 == 0:
        print(l.detach().numpy())
