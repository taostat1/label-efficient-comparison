"""Check the long-plan draw generator and transitive interval bounds independently."""
from compare import implied_upper
from streams import GRID, mixture_queries, np


def check_coupling():
    counts = np.array([[8,4,4,0,0],[8,4,4,0,0],[0,0,0,8,8],
                       [2,2,4,8,0],[0,4,0,4,8],[1,2,4,8,1]])
    probabilities = counts/16
    support = np.arange(5,dtype="u4")+10
    arrays = []
    for p in probabilities:
        live = p>0
        arrays.append((support[live],np.rint(GRID*np.cumsum(p[live])).astype("i8"),
                       np.ones(live.sum(),dtype="i1")))
    size = 60000
    draws = mixture_queries(arrays,32671,8,size)
    marks = np.column_stack([t[:,0]*8+t[:,1]-10 for t in draws])
    direct = np.random.default_rng(61472).standard_exponential((size,5))
    exact = np.column_stack([np.argmin(np.divide(direct,p,out=np.full_like(direct,np.inf),where=p>0),axis=1)
                             for p in probabilities])
    for i,p in enumerate(probabilities):
        marginal = np.bincount(marks[:,i],minlength=5)/size
        assert np.all(np.abs(marginal-p)<=6*np.sqrt(p*(1-p)/size)+1/size)
        for j in range(i):
            a = np.mean(marks[:,i]==marks[:,j])
            b = np.mean(exact[:,i]==exact[:,j])
            assert abs(a-b)<=6*np.sqrt(2*((a+b)/2)*(1-(a+b)/2)/size)+1/size
    assert np.array_equal(marks[:,0],marks[:,1])
    assert not np.any(marks[:,0]==marks[:,2])


def check_bounds():
    rng = np.random.default_rng(8367)
    for _ in range(100):
        losses = rng.uniform(-1,1,4)
        gaps = losses[:,None]-losses[None,:]
        direct = gaps+rng.uniform(.001,.8,gaps.shape)
        np.fill_diagonal(direct,0)
        closed = implied_upper(direct)
        assert closed is not None and np.all(closed>=gaps) and np.all(closed<=direct)
    assert implied_upper(np.array([[0.,-1.],[-1.,0.]])) is None


if __name__ == "__main__":
    check_coupling()
    check_bounds()
    print("Marginals, joint agreement, identical/disjoint supports and interval containment passed.")
