"""Independent Fraction/Walsh check of the dense two-rule design in Appendix A.

Uses generic Gaussian elimination and reconstructs the multilinear polynomial
from all 256 signed label vectors, independently of the Node coefficient code.
No external dependencies. Use --manuscript dense_designs_compact.tex to check
the four input matrices and published rounded values against the manuscript.
"""
from fractions import Fraction as F
from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path
import argparse
import json
import re


def matrix(rows):
    return [[F(x) for x in row.split()] for row in rows]


def dot(a, b):
    return sum((x*y for x, y in zip(a, b)), F(0))


def transpose(a):
    return list(map(list, zip(*a)))


def mm(a, b):
    return [[dot(row, col) for col in transpose(b)] for row in a]


def inverse(a):
    n = len(a)
    aug = [row[:] + [F(i == j) for j in range(n)] for i, row in enumerate(a)]
    for j in range(n):
        p = next(i for i in range(j, n) if aug[i][j])
        aug[j], aug[p] = aug[p], aug[j]
        pivot = aug[j][j]
        aug[j] = [v/pivot for v in aug[j]]
        for i in range(n):
            if i != j:
                t = aug[i][j]
                aug[i] = [v-t*w for v, w in zip(aug[i], aug[j])]
    return [row[n:] for row in aug]


def dec(x):
    with localcontext() as c:
        c.prec = 60
        return str(Decimal(x.numerator)/Decimal(x.denominator))


ZA = matrix(['1/2 1/4', '1/3 -1/2', '-1/4 2/3', '3/5 1/5'])
ZB = matrix(['1/3 2/5', '-1/2 1/4', '2/3 -1/3', '1/5 3/5'])
WA = matrix(['1/3 1/2', '-1/2 1/3', '1/4 3/5', '-3/5 1/4'])
WB = matrix(['1/2 -1/4', '2/5 1/3', '-1/3 3/5', '1/4 -1/2'])


def q_matrix(z, w):
    gram = mm(transpose(z), z)
    h = [[v/16 + 10*F(i == j) for j, v in enumerate(row)] for i, row in enumerate(gram)]
    l = [[v/8 for v in row] for row in mm(inverse(h), transpose(z))]
    return mm(w, l)


QA, QB = q_matrix(ZA, WA), q_matrix(ZB, WB)
C = [[-(a-b)/8 for a, b in zip(ra, rb)] for ra, rb in zip(QA, QB)]
R = [[(a-b)/32 for a, b in zip(ra, rb)]
     for ra, rb in zip(mm(transpose(QA), QA), mm(transpose(QB), QB))]


def direct_value(x):
    train, test = x[:4], x[4:]
    a, b = [dot(row, train) for row in QA], [dot(row, train) for row in QB]
    return sum((-y*(aa-bb)/8 + (aa*aa-bb*bb)/32
                for y, aa, bb in zip(test, a, b)), F(0))


paths = list(product((-1, 1), repeat=8))
values = [direct_value(x) for x in paths]
c0 = sum(values, F(0))/256
linear = [sum((t*x[i] for x, t in zip(paths, values)), F(0))/256 for i in range(8)]
quadratic = {(i, j): sum((t*x[i]*x[j] for x, t in zip(paths, values)), F(0))/256
             for i in range(8) for j in range(i+1, 8)}
assert not any(linear)
assert c0 == sum(R[i][i] for i in range(4))
assert all(values[k] == c0 + sum(v*x[i]*x[j] for (i,j),v in quadratic.items())
           for k,x in enumerate(paths))
u = [F(2, 5)]*4
h0 = c0 + sum(quadratic[i,j]*u[i]*u[j] for i in range(4) for j in range(i+1,4))
Cu = [dot(row, u) for row in C]
root = [-h0*(1 if a > 0 else -1)/sum(map(abs, Cu)) for a in Cu]
mu = u + root
b = [sum(v*mu[j if i == k else i] for (i,j),v in quadratic.items() if k in (i,j))
     for k in range(8)]

# Verify the tie and gradient by product-law expectations, without differentiating
# the matrix expression (whose diagonal must first be reduced using x_i**2=1).
def probability(x):
    p = F(1)
    for xx, m in zip(x, mu):
        p *= (1 + xx*m)/2
    return p
weights = [probability(x) for x in paths]
tie = sum((p*t for p,t in zip(weights,values)), F(0))
gradient = [sum((p*t*(x[i]-mu[i])/(1-mu[i]**2)
                for x,p,t in zip(paths,weights,values)), F(0)) for i in range(8)]
assert tie == 0 and gradient == b
# Differentiate the displayed matrix formula after moving the diagonal to c0.
matrix_train = [dot(column, root) + 2 * sum(R[i][j] * u[j] for j in range(4) if j != i)
                for i, column in enumerate(transpose(C))]
assert matrix_train + Cu == gradient
train_norm = sum(map(abs, matrix_train))
eval_norm = sum(map(abs, Cu))
B1 = train_norm + eval_norm
S1 = sum(map(abs, quadratic.values()))
d = [sum(abs(v) for (i,j),v in quadratic.items() if k in (i,j)) for k in range(8)]
D2 = dot(d,d)
g = B1*B1/(32*S1)
with localcontext() as c:
    c.prec = 60
    ddec=lambda a: Decimal(a.numerator)/Decimal(a.denominator)
    kmin=32*ddec(D2)*Decimal(20).ln()/ddec(g)**2
    lhs=(2*ddec(D2)*Decimal(20).ln()/Decimal(24442334)).sqrt()
    rhs=ddec(g)/4
    assert lhs < rhs
    details={'K_dispersion_threshold':str(kmin), 'K_used':24442334,
             'dispersion_lhs':str(lhs), 'g_over_4':str(rhs), 'slack':str(rhs-lhs)}
quantities = dict(h0=h0, c0=c0, train_gradient_l1=train_norm, eval_gradient_l1=eval_norm,
                  B1=B1, S1=S1, D2=D2, g=g)
result={'method':'Fraction arithmetic, matrix gradient, Walsh expansion and exact product-law gradient',
        'decimal':{k:dec(v) for k,v in quantities.items()},
        'exact':{k:str(v) for k,v in quantities.items()},
        'evaluation_means':list(map(dec,root)), 'gradient':list(map(dec,b)),
        'checks':{'all_256_polynomial_values':True,'exact_tie':tie==0,
                  'matrix_gradient':matrix_train+Cu==b,
                  'product_law_gradient':gradient==b,'original_replication_valid':lhs<rhs},
        **details}

def check_manuscript(path):
    source = path.read_text(encoding="utf-8")
    for name, expected in (("Z_A", ZA), ("Z_B", ZB), ("W_A", WA), ("W_B", WB)):
        pattern = re.escape(name) + r"\s*=\s*\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}"
        displayed = re.search(pattern, source, re.S)
        assert displayed, f"Missing matrix {name}"
        observed = [[F(cell.strip()) for cell in row.split("&")]
                    for row in displayed[1].split(r"\\")]
        assert observed == expected, f"Matrix {name} differs from the appendix"
    for pattern, quantity in ((r"B_1\\approx\s*(\.[0-9]+)", B1),
                              (r"g=B_1\^2/\(32S_1\)\\approx\s*([0-9.]+)\\times10\^\{(-[0-9]+)\}", g)):
        match = re.search(pattern, source)
        assert match, f"Rounded value missing for {pattern}"
        exponent = int(match[2]) if match.lastindex == 2 else 0
        printed = Decimal(match[1]).scaleb(exponent)
        unit = Decimal(1).scaleb(printed.as_tuple().exponent)
        assert Decimal(dec(quantity)).quantize(unit) == printed, f"Rounding mismatch at {match[0]}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.manuscript:
        check_manuscript(args.manuscript)
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
