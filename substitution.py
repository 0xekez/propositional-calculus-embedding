import random

def node(label, *children):
    return (label,)+children

def children(node):
    _,*y=node
    return y

def label(node):
    return node[0]

vars = ['ph', 'ps', 'ch']
symbols = [*vars, '-', '->']

def sample_ast(max_depth):
    match (random.choice(['var','-','->']), max_depth):
        case ('var',_) | (_,0):
            return node(random.choice(vars))
        case ('-',md):
            return node('-', sample_ast(md-1))
        case ('->',md):
            return node('->', sample_ast(md-1), sample_ast(md-1))
        case _:
            assert False

def equal(ast1, ast2):
    return (
        label(ast1) == label(ast2)
        and len(children(ast1)) == len(children(ast2))
        and all(equal(x, y) for x, y in zip(children(ast1), children(ast2)))
    )

# ph & (ph -> ps)
# => ps
def ax_mp(ph,ph_ps):
    assert label(ph_ps)=='->' and equal(children(ph_ps)[0],ph), f'unmatched {ph}, {ph_ps}'
    return children(ph_ps)[1]

# ph -> (ps -> ph)
def ax_simp(ph,ps):
    return node('->',ph,node('->',ps,ph))

# (ph -> (ps -> ch)) -> ((ph -> ps) -> (ph -> ch))
def ax_frege(ph,ps,ch):
    return node('->',node('->',ph,node('->',ps,ch)),node('->',node('->',ph,ps),node('->',ph,ch)))

# (-ph -> -ps) -> (ps -> ph)
def ax_transp(ph,ps):
    return node('->',node('->',node('-',ph),node('-',ps)),node('->',ps,ph))
