"""Build the study forecasts using paid answers and local, frozen encoder outputs.

Use fixed_forecasts for an existing paid training union. For new population
pools, opening_forecasts queries a callable and bills all answers once. Public
input layouts and the two stages of the experiment are described in AUXILIARY.md.
"""

import math
import re
from types import SimpleNamespace as NS
import numpy as np
from scipy.linalg import cho_solve, cho_factor, solve
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import softmax, expit, logit
from feature_map import transform


def ids(objects, r):
    return (np.asarray(objects, dtype=int)[:, None] * r + np.arange(r)).ravel()


def design(data, domain, k):
    if domain not in ("image", "text") or k not in (2, 3):
        raise ValueError("The study uses image or text data and two or three encoders")
    tags = ("small", "base", "large")[:k]
    raw = [transform(data, domain, name) for name in tags]
    n = len(raw[0])
    r = 6 if domain == "image" else 8
    if any(x.shape[:2] != (n, r) or not np.isfinite(x).all() for x in raw):
        raise ValueError("Inconsistent feature maps")
    return NS(r=r, raw=raw, domain=domain, N=n)


def kernel(d, k, power=1, amt=1.0, dtype="float64", center=True):
    # The content kernel excludes the attribute offsets.
    xs = []
    for x in d.raw[:k]:
        if d.domain == "text":
            # use the published per-feature coordinates, average kernels over all attributes
            h = np.sqrt(np.mean(x[:, :, : -d.r] ** 2, axis=1)) * np.sign(x[:, 0, : -d.r])
        else:
            h = x[:, 0, : -d.r]
        h = h / np.linalg.norm(h, axis=1, keepdims=True).clip(min=1.0e-10)
        xs.append(h)
    Z = np.hstack(xs).astype(dtype) / np.sqrt(k)
    if center:
        Z -= Z.mean(0)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1.0e-10)
    G = Z @ Z.T
    if amt != 1.0:
        G = np.exp(amt * (G - 1.0))
    if power == 2:
        G = G @ G
    return G / np.mean(G.diagonal())


def krr(G, d, rows, ledger, ridge=1.0, floor=0.003, format="raw", residual=False):
    # Leave-one-out predictions with an unpenalized intercept.
    X = ledger.s[ids(rows, d.r)].reshape(-1, d.r)
    assert np.isin(X, [-1, 1]).all()
    Y = (1.0 + X) / 2
    T = G[np.ix_(rows, rows)] + ridge * np.eye(len(rows))
    A = cho_solve(cho_factor(T), np.eye(len(T)))
    qc = A.sum(0)
    b = qc @ Y / qc.sum()
    P = A - np.outer(qc, qc) / qc.sum()
    alpha = P @ Y
    raw = G[:, rows] @ alpha + b
    loo = Y - alpha / P.diagonal()[:, None]
    if format == "raw":
        return (raw, loo) if residual else raw
    if format == "logit":
        # ridge calibration internally estimated from LOO predictions only
        cols = d.r
        shift = logit(np.clip((Y.sum(0) + 0.7) / (len(Y) + 1.4), 0.002, 0.998))
        known = Y.mean(0)
        scale = np.sqrt(np.maximum(0.5 / (len(Y) + 1.0), known * (1 - known)))

        def make(u):
            v = (u - known) / scale
            return np.stack(
                [
                    v,
                    v / (0.35 + abs(v)),
                    np.maximum(0, v),
                    np.minimum(0, v),
                    v * scale,
                    logit(np.clip(u, 0.003, 0.997)) - shift,
                ],
                -1,
            )

        D = make(loo).reshape(len(rows) * cols, -1)

        def fun(w):
            x = (D @ w).reshape(Y.shape) + shift
            dif = expit(x) - Y
            return np.sum(np.logaddexp(x, 0.0) - x * Y) + 0.5 * (w @ w), D.T @ dif.ravel() + w

        w = minimize(fun, np.zeros(D.shape[1]), jac=True, method="BFGS").x
        pred = expit(make(raw) @ w + shift)
        return pred.clip(floor, 1.0 - floor)
    raise ValueError("Unrecognized output type")


def labels(d, a, rows):
    Y = 0.5 * (a.s[ids(rows, d.r)].reshape(-1, d.r) + 1.0)
    assert ((Y == 1.0) | (Y == 0.0)).all()
    return Y


def calibrate(d, a, rows, L, bias, pen=0.6, specific=0.0, weight=1.0, penbias=None):
    y = labels(d, a, rows)
    X = L[rows]
    u = X.shape[-1]

    def f(w):
        z = bias + w[u : u + d.r] + X @ w[:u]
        if specific:
            z += np.einsum("ncf,cf->nc", X, w[u + d.r :].reshape(d.r, u))
        dq = expit(z) - y
        grad = np.r_[(X * dq[:, :, None]).sum((0, 1)), dq.sum(0)]
        if specific:
            grad = np.r_[grad, (X * dq[:, :, None]).sum(0).ravel()]
        return np.sum(np.logaddexp(0.0, z) - z * y) + 0.5 * (w * w) @ reg, grad + w * reg

    reg = np.r_[
        np.full(u, pen),
        np.full(d.r, pen if penbias is None else penbias),
        np.full(d.r * u if specific else 0, specific),
    ]
    w = minimize(
        f,
        np.zeros(len(reg)),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1.0e-10, "maxiter": 200},
    ).x
    z = bias + w[u : u + d.r] + L @ w[:u]
    if specific:
        z += np.einsum("ncf,cf->nc", L, w[u + d.r :].reshape(d.r, u))
    return z


def nearest_scores(d, sim, rows, Y, power=2):
    R = sim[:, rows].copy()
    R[rows, np.arange(len(rows))] = -np.inf
    idx = np.argsort(-R, axis=1)[:, :50]
    W = Y[idx]
    S = np.take_along_axis(R, idx, axis=1)

    def local(b):
        wt = np.exp(b * (S - S[:, [0]]))
        wt /= wt.sum(1, keepdims=True)
        return (W * wt[:, :, None]).sum(1)

    rest = np.broadcast_to(S[:, :, None], W.shape)
    pos = np.max(np.where(W, rest, -2.0), axis=1)
    neg = np.max(np.where(W, -2.0, rest), axis=1)
    return np.stack(
        [W[:, :10].mean(1), W.mean(1), local(24), local(8), np.maximum(pos, 0.0) - neg, neg], -1
    )


ATTRS = ("admiration", "amusement", "anger", "approval", "curiosity", "gratitude", "joy", "sadness")
WORDS = [
    [
        "admiration, respect or praise",
        "Great job, that is so impressive.",
        "This person is amazing. I admire their talent.",
        "You look beautiful and wonderful.",
        "A nice compliment. That is cool. Well done!",
        "They are the best, absolutely awesome.",
    ],
    [
        "amusement, funny or joking",
        "This is hilarious, I am laughing.",
        "I laughed out loud at that joke.",
        "lol lmao haha that was funny",
        "This made me smile and chuckle.",
        "A sarcastic joke, a silly pun.",
    ],
    [
        "anger, fury or outrage",
        "I am angry. This makes me so mad.",
        "What the hell? These people are awful.",
        "I hate this so much.",
        "Get the hell out of here you idiot.",
        "I am furious that they did that.",
    ],
    [
        "approval, acceptance or agreement",
        "I agree, you are absolutely right.",
        "Yes. I am glad you are doing this.",
        "That is a good idea. I think so too.",
        "I like this. I completely support it.",
        "Yeah that is true. This makes sense.",
    ],
    [
        "curiosity, interested to know",
        "I am curious what happened.",
        "Can you tell me the reason for this?",
        "How does that work? Why did they do that?",
        "I wonder where i can find this.",
        "What do you mean? Who is it?",
    ],
    [
        "gratitude, appreciation or thanks",
        "Thank you so much, this is really helpful.",
        "Thanks! I really appreciate the help.",
        "Many thanks for the information.",
        "I am grateful to you for saying that.",
        "Thank you for the advice, cheers.",
    ],
    [
        "joy, pleasure or happiness",
        "I am really happy and smiling.",
        "I am glad it worked out. What a great day.",
        "This makes me so happy. I feel good!",
        "That was so much fun!",
        "I am overjoyed and delighted.",
    ],
    [
        "sadness, grief or heartbreak",
        "I am sad. This makes me want to cry.",
        "That is really depressing and heartbreaking.",
        "I am sorry for your loss.",
        "I miss them and feel so lonely.",
        "Such a shame, this is tragic.",
    ],
]
ENTAILMENT = [
    [
        "I admire them.",
        "I think that's really great.",
        "I am complimenting or praising someone.",
        "This person deserves praise.",
    ],
    [
        "I am amused.",
        "I think that is funny.",
        "I am laughing or making a joke.",
        "This makes me laugh.",
    ],
    [
        "I feel angry.",
        "I am furious about it.",
        "I am expressing anger or rage.",
        "I am mad at someone.",
    ],
    [
        "I approve of that.",
        "I agree with someone.",
        "I am expressing agreement or support.",
        "I think that is right.",
    ],
    [
        "I am curious.",
        "I want to know the answer.",
        "I am asking a question.",
        "I would like more information.",
    ],
    [
        "I am grateful.",
        "I am thanking someone.",
        "I appreciate what someone did for me.",
        "Thank you.",
    ],
    [
        "I feel joy.",
        "I am happy about that.",
        "I am feeling pleased or delighted.",
        "It makes me happy.",
    ],
    [
        "I feel sad.",
        "I am unhappy about this.",
        "I am feeling sadness or grief.",
        "This makes me want to cry.",
    ],
]


def lexicon(texts):
    patterns = [
        r"\bbeaut\w*|\b(amazing|gorgeous|impressive|best|incredible|excellent|awesome|brilliant|stunning|cute|talented|pretty|great|lovely|good|nice|cool|perfect|amaze|impressed|phenomenal|outstanding|congrats|respect|smart)\b",
        r"\b(l+o+l+\w*|l+ma+o+\w*|h[ae]h[ae]\w*|laugh\w*|jok\w+|funny|comedy|hilar\w+|lmfao|rofl|crack\w*)\b|😂|🤣",
        r"\b(hate\w*|fuc\w*|angry|anger|outrage\w*|furious|mad|stupid|idiot\w*|moron\w*|shit\w*|damn\w*|piss\w*|hell|wtf|rage|trash|ass\w*|bitch\w*|disgust\w*|sick)\b",
        r"\b(okay|agree\w*|yes|yeah|exactly|true|great|good|well|right|should|like|absolutely|love|approve\w*|same|definitely|cool|certainly|too|nice|solid|better|yep|correct|true|sure)\b",
        r"\?|\b(who|what\w*|how|where|when|why|wonder\w*|curiou\w*|asking|question|which|anyone|know|interesting)\b",
        r"\b(thank\w*|thx|ty|appreciat\w*|grateful|kind|gratitude|cheers|help\w*|advice|gold)\b",
        r"\b(happ\w+|glad|smile\w*|joy\w*|great|love\w*|yay|fun|enjoy\w*|nice|good|pleas\w*|best|bless\w*|excite\w*|wonderful)\b|😊|😃",
        r"\b(sad\w*|lost|cry\w*|broke\w*|unfortunat\w*|sorry|depress\w*|poor|heartbreak\w*|tears|hurt\w*|miss\w*|die\w*|death|trag\w*|pain\w*|sucks|grief|bad|upset|alone|wish)\b|😭|😢",
    ]
    counts = np.array([[len(re.findall(q, t.lower())) for q in patterns] for t in texts])
    return np.log1p(counts) / np.log(2.0)


def words(texts):
    wds = {}
    ids0 = [0]
    idx = []
    for s in texts:
        t = re.findall(r"[a-z]+|[!?]+|[^\w\s]", s.lower())
        u = set(t + [a + " " + b for a, b in zip(t, t[1:])])
        for w in sorted(u):
            idx.append(wds.setdefault(w, len(wds)))
        ids0.append(len(idx))
    x = csr_matrix((np.ones(len(idx)), idx, ids0), shape=(len(texts), len(wds)))
    df = x.sum(0).A[0]
    freq = np.sqrt(np.log(1.0 + len(texts) / (1.0 + df)))
    t = x.multiply(freq)
    norm = np.sqrt(np.maximum(0.01, t.multiply(t).sum(1).A))
    mat = t.multiply(1.0 / norm)
    return (mat @ mat.T).toarray()


def stdraw(u, relative=True):
    d = u - u.mean(0)
    if relative:
        d = d - d.mean(1, keepdims=True)
    return d / (d.std(0) + 1e-6)


def descr(d, k):
    assert d.domain == "text"
    # A public statistic. The noun templates were used when the maps were made.
    # Recover the cosine from elementwise products and the known indicator scale.
    features = []
    for x in d.raw[:k]:
        u = x[:, :, : -d.r].sum(-1) / np.sqrt(x.shape[-1] - d.r) * 0.5 / x[:, :, -d.r :].sum(-1)
        u -= u.mean(axis=0)
        t = u - u.mean(axis=1, keepdims=True)
        features.append([u / (u.std(axis=0) + 1e-6), t / (t.std(axis=0) + 1e-6)])
    return np.stack(features).mean(0)


def cues(values):
    q = np.asarray(values, dtype=float)
    if q.ndim != 4 or q.shape[1:] != (8, 3, 4):
        raise ValueError("Expected object x emotion x NLI category x statement")
    z = softmax(q, axis=2)[:, :, 1]
    out = []
    for aa in [
        q[:, :, 1] - q[:, :, 0],
        q[:, :, 1] - q[:, :, 2],
        q[:, :, 1],
        z,
        np.log(z.clip(min=0.000001)),
    ]:
        for dd in [aa, aa - aa.mean(1, keepdims=True)]:
            vec = dd / (0.001 + dd.std((0, 1)))
            out.extend([vec, vec.mean(2, keepdims=True), vec.max(2, keepdims=True)])
    return np.concatenate(out, 2)


def phrases():
    return [
        [f"The author of this comment feels {attr}.", f"This text expresses {attr}.", *WORDS[j]]
        for j, attr in enumerate(ATTRS)
    ]


def language_features(data, language, full=False):
    comments = language["comments"]
    n = len(comments)
    mm = [data[name].astype(float) for name in ("small", "base")]
    if any(len(m) != n for m in mm):
        raise ValueError("Misaligned text features")
    co = []
    for e, tag in zip(mm, ["small", "base"]):
        desc = np.asarray(language[tag + "_templates"], dtype=float)
        if desc.shape != (8, len(phrases()[0]), e.shape[1]):
            raise ValueError("Template layout")
        co.append(np.einsum("ij,klj->ikl", e, desc, optimize=True))
    L = []
    a0 = np.mean([stdraw(u, False) for u in co], 0)
    a1 = np.mean([stdraw(u, True) for u in co], 0)
    lex = lexicon(comments)
    each = [
        a0[:, :, :2].mean(-1),
        a1[:, :, :2].mean(-1),
        a0[:, :, 2:].mean(-1),
        a1[:, :, 2:].mean(-1),
        a0[:, :, 2:].max(-1),
        a1[:, :, 2:].max(-1),
        lex,
    ]
    L.extend(each)
    L.extend([a1[:, :, j] for j in range(a1.shape[2])])
    L.extend([u - u.max(1)[:, None] for u in each[-3:]])
    L.extend([np.maximum(0.0, u) for u in each])
    L.extend([np.minimum(0.0, u) for u in each])
    L.extend([np.clip(u, -1.0, 1.0) for u in each])
    out = NS(text=L, small=cues(language["small_nli"]), base=cues(language["base_nli"]))
    if len(out.small) != n or len(out.base) != n:
        raise ValueError("Misaligned NLI scores")
    if full:
        mats = []
        for m in mm:
            z = m - m.mean(0)
            z /= np.linalg.norm(z, axis=1, keepdims=True) + 1.0e-9
            mats.append(z @ z.T)
        x = np.mean(mats, axis=0)
        word = words(comments)
        out.grams = [
            (x, 0.1),
            (x, 0.8),
            (np.exp(2.0 * (x - 1.0)), 0.3),
            (word, 0.35),
            (x + 0.72 * word, 0.22),
            (kernel(full, 2), 0.25),
        ]
    return out


def fixed_forecasts(data, domain, k, *, language=None):
    """Return a sign mean for each unpaid position in increasing row order."""
    d = design(data, domain, k)
    rows = np.unique(np.concatenate([data["train" + str(j)] for j in range(5)]))
    a = NS(s=np.asarray(data["paid"]).ravel())
    if (
        a.s.size != d.N * d.r
        or not np.isin(a.s, (-1, 0, 1)).all()
        or not np.all(abs(a.s[ids(rows, d.r)]) == 1)
    ):
        raise ValueError("The training union must be paid")
    if domain == "image":
        G = kernel(d, k, 1, 2.0)
        mean = 2.0 * krr(G, d, rows, a, 0.42, format="logit").ravel() - 1.0
    else:
        z = language_features(data, language)
        feats = np.stack(z.text, -1)
        y = labels(d, a, rows)
        p = (y.sum(0) + 0.7) / (len(y) + 1.4)
        u, v = descr(d, k)
        mu = (2.0 * expit(logit(p) + v + 0.4 * u - 0.55) - 1.0).clip(-0.99, 0.99).ravel()
        prior = logit(np.clip(0.5 * (mu + 1.0), 0.001, 0.999))
        offset = logit((y.sum(0) + 0.5) / (len(y) + 1.0))

        def fit(X, pen):
            return calibrate(d, a, rows, X, offset, pen, 0.0, penbias=2.0).ravel()

        value = 0.25 * (fit(feats, 32.0) + prior + fit(z.small, 24.0) + fit(z.base, 24.0))
        value = 0.75 * value + 0.25 * fit(np.concatenate([z.small, z.base, feats], axis=-1), 24.0)
        value += 0.85 * feats[:, :, 6].ravel() - 0.15
        value = (value.reshape(-1, d.r) + 0.55 * (offset.mean() - offset)).ravel()
        mean = np.tanh(0.5 * value)
    return mean[a.s == 0].clip(-0.995, 0.995)


def score_data(d, a, rows, Z):
    y = labels(d, a, rows)
    v = (y.sum(0) + 0.8) / (len(rows) + 1.6)
    q = np.sqrt(v * (1.0 - v) + 0.002)
    G = Z.grams[0][0]
    ll = []
    for t, alpha in Z.grams:
        b, loo = krr(t, d, rows, a, ridge=alpha, format="raw", residual=True)
        b[rows] = loo
        ll.extend([(b - v) / q, b - v, (b - 0.27).clip(min=0.0) * 2])
    nn = nearest_scores(d, G, rows, y)
    ll.extend(nn.transpose(2, 0, 1))
    return np.stack(ll, -1), logit(v)


def start_text(d, a, rows, data, language):
    z = language_features(data, language, full=d)
    ll, bias = score_data(d, a, rows, z)
    both = np.concatenate([ll, np.stack(z.text, -1)], 2)
    base = 0.4 * calibrate(d, a, rows, both, bias, 36.0, 0.0, penbias=1.5) + 0.6 * calibrate(
        d, a, rows, both, bias, 8.0, 12.0, penbias=1.5
    )
    offset = logit((labels(d, a, rows).sum(0) + 0.7) / (len(rows) + 1.4))
    terms = [
        calibrate(d, a, rows, X, offset, 12.0, 0.0, penbias=1.5).ravel() for X in (z.small, z.base)
    ]
    initial = 0.5 * (base.ravel() + np.mean(terms, axis=0))
    return initial, NS(z=z, ll=ll, bias=bias)


def update_text(d, a, base, stored):
    """Only paid signs can contribute to the second fit."""
    zj = stored.z
    ll, oldbias = stored.ll, stored.bias
    st = a.s.reshape(-1, d.r)
    J = np.flatnonzero(a.s)
    y = (1.0 + st) * 0.5
    answer = st > 0
    lex = zj.text[6]
    no_other = np.maximum(answer.sum(1, keepdims=True) - answer, 0)
    block = (no_other > 0).astype(float)
    stats = [lex, lex.clip(max=1.0), block, lex * block]
    for ker, pen in [zj.grams[0], zj.grams[2], zj.grams[3]]:
        val = np.zeros(st.shape)
        for j in range(d.r):
            ix = np.flatnonzero(st[:, j])
            y0 = y[ix, j]
            a0 = y0.mean()
            K = ker[np.ix_(ix, ix)] + pen * np.eye(len(ix))
            inv = solve(K, np.eye(len(ix)), assume_a="pos")
            w = inv @ (y0 - a0)
            val[:, j] = ker[:, ix] @ w + a0
            val[ix, j] = y0 - w / np.diag(inv)
        stats.extend([val, 4.0 * val.clip(min=0.0), (val - 0.5).clip(min=0.0) * 2])
    S = np.stack(stats, -1)
    u = zj.small
    v = zj.base
    x = np.stack(zj.text, -1)

    def calc(X, pen, offset=4.0, selected_weight=0.6):
        f = X.reshape(len(a.s), -1)
        m = f.shape[1]
        x = f[J]
        r = J % d.r
        t = y.ravel()[J]
        weight = np.where(J < d.P * d.r, selected_weight, 1.0)

        def obj(w):
            v = oldbias[r] + x @ w[:m] + w[m:][r]
            res = (expit(v) - t) * weight
            grad = np.r_[res @ x, np.bincount(r, res, minlength=d.r)] + reg * w
            return np.sum(weight * (np.logaddexp(0.0, v) - t * v)) + 0.5 * ((w * w) @ reg), grad

        reg = np.r_[np.full(m, pen), np.full(d.r, offset)]
        sol = minimize(
            obj,
            np.zeros(len(reg)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 320, "ftol": 1.0e-11},
        )
        w = sol.x
        return (X @ w[:m] + oldbias + w[m:]).ravel()

    init = base - 0.5 * block.ravel()
    mixed = calc(np.concatenate([u, v, x, S, ll], 2), 48.0)
    return (init + mixed) / 2.0


def location(d, k, a, rows):
    Y = (a.s[ids(rows, d.r)].reshape(-1, d.r) + 1.0) * 0.5
    assert ((Y == 1) | (Y == 0)).all()
    m = (Y.sum(0) + 0.75) / (len(rows) + 1.5)
    scale = np.sqrt(m * (1.0 - m) + 0.004)
    gg = kernel(d, k, 1, 1.0)
    centers = []
    for kernel0, penalty in [
        (gg, 0.3),
        (gg @ gg / np.mean((gg**2).sum(1)), 0.35),
        (np.exp(2.0 * (gg - 1.0)), 0.25),
    ]:
        v, loo = krr(kernel0, d, rows, a, penalty, format="raw", residual=True)
        v[rows] = loo
        centers.append(v)
    z = np.stack(centers, -1)
    feat = [
        (z - m[:, None]) / scale[:, None],
        np.maximum(z - 0.5, 0.0) * 3.0,
        (z - m[:, None]) * 3.0,
        nearest_scores(d, gg, rows, Y) * 2.0,
    ]
    F = np.concatenate(feat, 2)
    design = F[rows]
    b = logit(m)
    feat_count = F.shape[2]

    def target(x):
        z = design @ x[:feat_count] + x[feat_count:] + b
        delta = expit(z) - Y
        return np.sum(np.logaddexp(z, 0.0) - z * Y) + 0.8 * x @ x, np.r_[
            np.sum(design * delta[:, :, None], (0, 1)), delta.sum(0)
        ] + 1.6 * x

    pars = minimize(target, np.zeros(feat_count + d.r), jac=True, method="BFGS").x
    gl = F @ pars[:feat_count] + pars[feat_count:] + b
    preds = expit(gl)
    return preds


def make_multi(d, a, rows, X, mode=0, steps=240, pen=0.03):
    import torch as th

    yy = labels(d, a, rows)
    Y = th.as_tensor(yy.astype(np.float32), device=X.device)
    m, f, r = X.shape
    dtr = X[rows]
    n = len(yy)
    c = len(yy[0])
    w = th.zeros(r, c, device=X.device, requires_grad=True)
    b = th.tensor(
        logit((yy.sum(0) + 0.5) / (n + 1)), device=X.device, dtype=w.dtype, requires_grad=True
    )
    opt = th.optim.Adam([w, b], lr=0.19)

    def logit0(data, beta):
        s = data @ w
        if beta == 0.0:
            return s.mean(1) + b
        return (th.logsumexp(beta * s, 1) - math.log(f)) / beta + b

    snap = {}
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        heat = min(1.0, (i + 1) / 40.0)
        F = logit0(dtr, mode * heat)
        val = (
            th.nn.functional.binary_cross_entropy_with_logits(F, Y, reduction="sum")
            + 0.5 * pen * w.square().sum()
        )
        val.backward()
        opt.step()
        if i + 1 in [60, 135, steps]:
            with th.no_grad():
                s = X @ w
                out = logit0(X, mode)
                snap[i + 1] = NS(
                    center=out.cpu().numpy().astype(float),
                    h=s.mean(1).cpu().numpy().astype(float),
                    maximum=s.amax(1).cpu().numpy().astype(float),
                )
    return snap[steps]


def stand(src, idx, avg):
    import torch as th

    x = th.as_tensor(np.array(src[idx], copy=True), device=avg.device).float() - avg
    return th.nn.functional.normalize(x, dim=-1).half()


def patch_scores(b, features, rows, device, passes=180):
    import torch as th

    labels = 0.5 * (b.a.s.reshape(-1, b.d.r)[rows].astype(float) + 1.0)
    assert np.isin(labels, [0.0, 0.5, 1.0]).all()
    ns, L, H = features.shape
    avg = np.zeros(H)
    for j in range(0, ns, 96):
        avg += features[j : j + 96].sum((0, 1), dtype=float)
    avg = th.as_tensor(avg / (L * ns), dtype=th.float32, device=device)
    data = th.cat([stand(features, rows[j : j + 80], avg) for j in range(0, len(rows), 80)])
    layers = [
        (0.35, 0.03, 0),
        (0.85, 0.05, 0),
        (1.4, 0.025, 0),
        (3.0, 0.03, 0),
        (1.0, 0.06, 8),
        (1.0, 0.06, 3),
        (1.0, 0.025, 2),
        (1.0, 0.03, 15),
    ]
    M = len(layers)
    Y = th.as_tensor(labels, dtype=th.float32, device=device)
    R = Y.size(1)
    repeat = lambda v: th.as_tensor(v, device=device, dtype=th.float32).repeat_interleave(R)
    power = repeat([i[0] for i in layers])
    pen = repeat([i[1] for i in layers])
    measured = Y != 0.5
    bias = th.logit(((Y * measured).sum(0) + 0.6) / (measured.sum(0) + 1.2))
    bias = bias.repeat(M).requires_grad_(True)
    weight = th.zeros((H, R * M), device=device, requires_grad=True)
    opt = th.optim.Adam([weight, bias], lr=0.22)

    def run(X, heat=1.0):
        grid = (X.flatten(0, 1) @ weight.half()).float().view(len(X), L, -1)
        sm = (th.logsumexp(grid * (power * heat), 1) - math.log(L)) / (power * heat)
        if heat <= 0.16:
            return sm + bias
        upper = grid[:, :, 4 * R :].topk(15, dim=1).values.view(len(X), 15, M - 4, R)
        vals = th.stack(
            [upper[:, :k, i].mean(1) for i, (_, _, k) in enumerate(layers[4:])], 1
        ).reshape(len(X), -1)
        t = 1.0 - max(0.0, 1.0 - (heat - 0.16) * 1.5)
        return bias + th.cat([sm[:, : 4 * R], sm[:, 4 * R :] * (1.0 - t) + t * vals], -1)

    for i in range(passes):
        opt.zero_grad(set_to_none=True)
        q = run(data, min(1.0, (i + 1) / 52.0))
        loss = th.nn.functional.binary_cross_entropy_with_logits(
            q, Y.repeat(1, M), weight=measured.repeat(1, M).float(), reduction="sum"
        )
        loss = loss + 0.5 * (weight.square().sum(0) * pen).sum()
        loss.backward()
        opt.step()
    del data
    with th.no_grad():
        Z = []
        for j in range(0, ns, 80):
            z = stand(features, slice(j, j + 80), avg)
            Z.append(run(z).cpu().numpy().astype(float))
        Z = np.vstack(Z).reshape(ns, M, R)
        assert np.isfinite(Z).all()
    return Z.swapaxes(0, 1).reshape(M, -1)


def start_image(d, a, rows, spatial, patches, device):
    import torch as th

    X = th.as_tensor(spatial.astype(np.float32), device=device)
    X -= X.mean((0, 1), keepdim=True)
    X = th.nn.functional.normalize(X, dim=-1)
    r0 = make_multi(d, a, rows, X, mode=0.45, pen=0.03).center
    r1 = make_multi(d, a, rows, X, mode=1.0, pen=0.06).center
    r2 = make_multi(d, a, rows, X, mode=2.0, pen=0.025).center
    pp = logit(location(d, 2, a, rows).clip(1.0e-6, 1.0 - 1.0e-6))
    center = 0.45 * r1 + 0.2 * r2 + 0.2 * r0 + 0.15 * pp
    paid = np.flatnonzero((a.s.reshape(-1, d.r) != 0).all(1))
    areas = patch_scores(NS(a=a, d=d), patches, paid, device)
    return 0.5 * areas.mean(0) + 0.5 * center.ravel()


def opening_forecasts(
    data,
    domain,
    panels,
    buy,
    *,
    language=None,
    spatial=None,
    patches=None,
    device="cuda",
    pass_hook=None,
):
    """Prepare one population cache. The caller supplies a signed answer once per index.

    The first 2,048 objects are the training pool. The last 512 are the test panel.
    Each of the two panel records contains 'ids2', 'ids3' and 'final' object indices.
    The procedure uses the same initial information for both grid sizes. pass_hook
    can log the paid mask and the auxiliary logits before either uncertainty pass.
    """
    d = design(data, domain, 2)
    if d.N != 2560 or len(panels) != 2:
        raise ValueError("Use a pair of pilot records on the study pool")
    d.P = 2048
    rows = np.arange(d.P, d.N)
    a = NS(s=np.zeros(d.N * d.r, dtype=np.int8))

    def pay(index):
        for i in index:
            i = int(i)
            if a.s[i] == 0:
                value = buy(i)
                if value not in (-1, 1):
                    raise ValueError("The source must return a sign")
                a.s[i] = value

    for panel in panels:
        for field in ("ids2", "ids3", "final"):
            objects = np.asarray(panel[field])
            if (
                objects.ndim != 1
                or objects.dtype.kind not in "iu"
                or not np.all((0 <= objects) & (objects < d.P))
            ):
                raise ValueError("Pilot and final samples require training object indices")
            pay(ids(objects, d.r))
    if domain == "image":
        extra = np.random.default_rng([42, 78]).permutation(d.P)[:180]
        rows = np.r_[rows, extra]
        if spatial.shape != (2560, 49, 768) or patches.shape != (2560, 256, 768):
            raise ValueError("Check the pooled patch shapes")
        rate = 0.21
    else:
        rate = 0.27
    pay(ids(rows, d.r))
    initial_count = int(np.count_nonzero(a.s))
    if domain == "image":
        initial = start_image(d, a, rows, spatial, patches, device)
    else:
        initial, stored = start_text(d, a, rows, data, language)
    if not np.isfinite(initial).all():
        raise ArithmeticError("Nonfinite first prediction")
    if pass_hook is not None:
        pass_hook(1, a.s.copy(), initial.copy())
    remaining = np.flatnonzero(a.s == 0)
    score = abs(initial[remaining])
    order = remaining[np.argsort(score, kind="stable")]
    pay(order[: int(rate * len(order))])
    first_count = int(np.count_nonzero(a.s))
    if domain == "image":
        ref = np.flatnonzero((a.s.reshape(-1, d.r) != 0).any(1))
        second = patch_scores(NS(a=a, d=d), patches, ref, device)
        updated = 0.7 * initial + 0.3 * second[4:].mean(0)
    else:
        updated = update_text(d, a, initial, stored)
    if not np.isfinite(updated).all():
        raise ArithmeticError("Nonfinite second prediction")
    if pass_hook is not None:
        pass_hook(2, a.s.copy(), updated.copy())
    prob = expit(updated)
    uncertainty = np.minimum(prob, 1.0 - prob)
    remaining = np.flatnonzero(a.s == 0)
    keep = round(0.46 * a.s.size)
    if len(remaining) < keep:
        raise ValueError("Initial purchases exceed the study allocation")
    order = remaining[np.argsort(uncertainty[remaining], kind="stable")]
    pay(order[keep:])
    unpaid = np.flatnonzero(a.s == 0)
    if len(unpaid) != keep or np.any(unpaid >= d.P * d.r):
        raise ArithmeticError("Unexpected unpaid positions")
    return dict(
        paid=a.s,
        unpaid=unpaid,
        pred=np.where(updated[unpaid] > 0, 1, -1),
        err=uncertainty[unpaid],
        counts=np.array([initial_count, first_count, int(np.count_nonzero(a.s))]),
    )
