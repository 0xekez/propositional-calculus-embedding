The idea of this experiment was to learn an embedding of propositional
logic expressions wherein applying its axioms is differentiable.

In line with _Programming with a Differentiable Forth Interpreter_ by
Bošnjak et. al. the idea was, equippied with differentiable axiom
application, we might be able to use standard optimization methods to
find proofs.

For example, in Metamath, proofs are done via substitution. So there
is a clean notion of "output", namely the result of the sequence of
substitutions. There is also a clean notion of goal, the theorem you
are trying to prove. In the embedding space, the mean squared error of
these is your loss, and with the right construction you might be able
to take the derivative to the tree of axiom applications w.r.t. the
loss then use standard optimization methods to find proofs.

A cornerstone of something like this (I think?) is the embedding
`embedding.py`. Running `python3 embedding.py` will try and learn an
embedding for predicate logic formulas. The approach follows
_Efficient generator of mathematical expressions for symbolic
regression_ by Mežnar et. al..

My hypothesis is for any of this to work, the embedding needs to be
fairly accurate. But the experiment in `embedding.py` shows this is
not easy. After training for a while, we fit reasonably well, but the
average case is like these two examples:

start:          (¬ch → ps) → ¬(ps → ph)
unembed(embed): (¬ps → ps) → ¬ps

start:          ch → (ps → ¬¬ps)
unembed(embed): ch → (ps → ¬ps)

These are close! And it is pretty cool the network can learn this
embedding. But logic is so precise I just don't see much promise for
an embedding like this. Moreover, from my review of related work,
(c.f. the conclusion of [Bošnjak's
thesis](https://discovery.ucl.ac.uk/id/eprint/10121772/13/matko_bosnjak_thesis.pdf),
try actually running [SATNet](https://github.com/locuslab/SATNet), or
read [my analysis](https://percisely.xyz/gradient-trouble) of its
parity result) I have a sense the loss landscapes for these
"born-discrete" problems is too treacherous for modern gradient
descent algorithms.
