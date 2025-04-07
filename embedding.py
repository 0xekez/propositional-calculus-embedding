import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import substitution as ss

def embedder(lstm):
    tokenize_ast = lambda node: ss.node(torch.tensor([[x==ss.label(node) for x in ss.symbols]],
                                                     dtype=torch.float32),
                                        *[tokenize_ast(n) for n in ss.children(node)])
    embed = lambda node: lstm(ss.label(node), [embed(n) for n in ss.children(node)])
    return lambda node: embed(tokenize_ast(node))[0]

# child-sum tree LSTM
# I won't even pretend to understand this.
class LSTMCell(nn.Module):
    def __init__(self, input_size, emb_size, bias=True):
        super().__init__()
        self.emb_size = emb_size
        stdv = 1.0 / math.sqrt(emb_size)
        self.in_linear = nn.Linear(input_size, 3 * emb_size, bias=bias)
        self.h_linear = nn.Linear(emb_size, 3 * emb_size, bias=False)
        nn.init.uniform_(self.in_linear.weight, -stdv, stdv)
        nn.init.uniform_(self.h_linear.weight, -stdv, stdv)
        if bias:
            nn.init.zeros_(self.in_linear.bias)
            self.f_x = nn.Linear(input_size, emb_size, bias=bias)
            self.f_h = nn.Linear(emb_size, emb_size, bias=False)
            nn.init.uniform_(self.f_x.weight, -stdv, stdv)
            nn.init.uniform_(self.f_h.weight, -stdv, stdv)
        if bias:
            nn.init.zeros_(self.f_x.bias)

    def forward(self, x, child_states):
        if len(child_states) == 0:
            h_sum = torch.zeros(x.size(0), self.emb_size, dtype=x.dtype, device=x.device)
            c_sum = torch.zeros(x.size(0), self.emb_size, dtype=x.dtype, device=x.device)
        else:
            h_sum = sum(h for h, c in child_states)
            c_sum = 0
            for h, c in child_states:
                f = torch.sigmoid(self.f_x(x) + self.f_h(h))
                c_sum = c_sum + f * c
        gates = self.in_linear(x) + self.h_linear(h_sum)
        i_gate, o_gate, u_gate = gates.chunk(3, dim=1)
        i = torch.sigmoid(i_gate)
        o = torch.sigmoid(o_gate)
        u = torch.tanh(u_gate)
        new_c = i * u + c_sum
        new_h = o * torch.tanh(new_c)
        return new_h.contiguous(), new_c.contiguous()
