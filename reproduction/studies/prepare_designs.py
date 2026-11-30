"""Rebuild the feature projections, real-data pools, split plans and final subsets."""
import argparse
from pathlib import Path

import numpy as np
from whichlabels._study_seed import study_seed


EMOTIONS = ("admiration", "amusement", "anger", "approval", "curiosity", "gratitude", "joy", "sadness")


def rng(name, *indices):
    return np.random.default_rng(study_seed(name, *indices))


def save_design(folder, ids, roles, a, b, labels):
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(folder/"features_public.npz", ids=ids, roles=roles, a=a, other=b)
    np.savez_compressed(folder/"labels_oracle.npz", ids=ids, y=labels)


def prepare_image(source, root):
    backbone = source/"cross_backbone_20261028"/"prepared"
    with np.load(backbone/"features_public.npz") as f, np.load(backbone/"labels_oracle.npz") as oracle:
        ids, labels = f["ids"], oracle["y"]
        np.testing.assert_array_equal(ids, oracle["ids"])
    roles = np.full(len(ids), "training", dtype="U10")
    train = np.flatnonzero(np.char.startswith(ids, "ADE_train"))
    valid = np.flatnonzero(np.char.startswith(ids, "ADE_val"))
    # Start with eligible IDs in lexical order so file ordering does not define a split.
    def random_ids(ix, stream):
        return rng(stream).permutation(ix[np.argsort(ids[ix])])
    roles[random_ids(train, "ADE20K.pilot")[:1024]] = "pilot"
    valid = random_ids(valid, "ADE20K.validation")
    roles[valid[:1000]], roles[valid[1000:]] = "comparison", "audit"
    assert len(train)+len(valid)==len(ids) and len(valid)==2000

    signs = rng("ADE20K.attribute-signs")
    codes = signs.choice([-1.,1.], size=(6,16))
    extended = np.column_stack((codes,signs.choice([-1.,1.],size=(6,752))))
    projected = []
    native = root/"lec_1127_native_image"/"prepared"
    native.mkdir(exist_ok=True, parents=True)
    for i,name in enumerate(("small","base")):
        h = np.load(backbone/f"dinov2-{name}_pooled.npy", mmap_mode="r")
        n, width = h.shape
        projection = rng("ADE20K.backbone-projection", i).normal(size=(width,16))/4
        v = np.asarray(h,dtype=float)@projection
        v /= np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
        projected.append(np.concatenate((v[:,None,:]*codes, np.broadcast_to(.25*np.eye(6),(n,6,6))),axis=2)/np.sqrt(1.0625))
        full = np.lib.format.open_memmap(native/f"{name}.npy", mode="w+", dtype=float, shape=(n,6,width+6))
        for start in range(0,n,256):
            stop = min(start+256,n)
            content = np.array(h[start:stop],dtype=float)
            content /= np.linalg.norm(content,axis=1,keepdims=True)
            full[start:stop,:,:width] = content[:,None,:]*extended[:,:width]/np.sqrt(1.0625)
            full[start:stop,:,width:] = .25*np.eye(6)/np.sqrt(1.0625)
        del full
    save_design(root/"cross_backbone_20261028"/"prepared", ids, roles, *projected, labels)

    with np.load(source/"ade20k_decision_20261026"/"prepared"/"features_public.npz") as f:
        np.testing.assert_array_equal(f["ids"],ids)
        heads = f["global_heads"]
    projection = rng("ADE20K.head-projection").normal(size=(64,8))/8
    codes = rng("ADE20K.head-signs").choice([-1.,1.],size=(6,16))
    heads_ = []
    for pair in ((0,1),(2,3)):
        h = np.concatenate([heads[:,j]@projection for j in pair],axis=1)
        z = np.concatenate((h[:,None,:]*codes,np.broadcast_to(.25*np.eye(6),(len(h),6,6))),axis=2)
        z /= np.maximum(1,np.linalg.norm(z,axis=-1,keepdims=True))
        heads_.append(z)
    save_design(root/"attention_heads"/"prepared", ids, roles, *heads_, labels)
    return roles


def prepare_text(source, root):
    import torch
    from transformers import AutoModel, AutoTokenizer
    text = source/"goemotions_comparison_20261028"
    tokenizer = AutoTokenizer.from_pretrained(text/"model", local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(text/"model",local_files_only=True).eval().to(device)
    tokens = tokenizer([f"This text expresses {e}." for e in EMOTIONS],padding=True,
                       truncation=True,max_length=128,return_tensors="pt").to(device)
    with torch.inference_mode():
        states = model(**tokens).last_hidden_state
        mask = tokens["attention_mask"][...,None].to(states.dtype)
        means = (states*mask).sum(1)/mask.sum(1)
        descriptions = torch.nn.functional.normalize(means.float(),dim=-1).cpu().numpy()
    pooled = np.load(text/"prepared"/"pooled_features.npy",mmap_mode="r")
    with np.load(text/"prepared"/"features_public.npz") as f, np.load(text/"prepared"/"labels_oracle.npz") as oracle:
        ids,roles,y = f["ids"],f["roles"],oracle["y"]
        np.testing.assert_array_equal(ids,oracle["ids"])
    projection = rng("GoEmotions.projection").normal(size=(384,12))/np.sqrt(12)
    both = []
    for j in (0,1):
        design = np.empty((len(pooled),8,20))
        for start in range(0,len(pooled),512):
            sl = slice(start,start+512)
            design[sl,:,:12] = ((pooled[sl,j,None,:]*descriptions)@projection)*np.sqrt(384)
            design[sl,:,12:] = .5*np.eye(8)
            design[sl] /= np.maximum(1.,np.linalg.norm(design[sl],axis=-1,keepdims=True))
        both.append(design)
    save_design(root/"goemotions_comparison_20261028"/"prepared",ids,roles,*both,y)
    return roles


def plans(root, domain, roles, n):
    for pool in range(20):
        ids = rng(domain+".cv-pool",pool).choice(np.flatnonzero(roles=="training"),4096,replace=False)
        final = np.array([rng(domain+".cv-final",pool,j).choice(4096,n,replace=False) for j in range(3)])
        for family in ("attribution","coverage"):
            r = rng(domain+"."+family+".splits",pool)
            if family=="attribution":
                orders = [r.permutation(4096) for _ in range(32)]
                train, test = [o[:n] for o in orders],[o[n:n+128] for o in orders]
            else:
                blocks = r.permutation(4096).reshape(32,128)
                train, test = np.roll(blocks,-1,axis=0)[:,:n],blocks
            dest = root/"logistic_cp_revision_20261106"/"real"/family/"results"
            dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/f"schedule_{domain}_{pool:02d}.npz",pool_ids=ids,
                                train=train,test=test,final=final,
                                train_counts=np.bincount(np.ravel(train),minlength=4096),
                                validation_counts=np.bincount(np.ravel(test),minlength=4096))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    plans(args.output,"image",prepare_image(args.source,args.output),128)
    plans(args.output,"text",prepare_text(args.source,args.output),64)
