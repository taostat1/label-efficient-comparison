"""Extract unprojected encoder outputs and binary annotations from the official data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import snapshot_download

from prepare_designs import EMOTIONS

META=Path(__file__).resolve().parent.parent/"records"
DEVICE="cuda" if torch.cuda.is_available() else "cpu"

def model_files(name,revision,dest,items):
    snapshot_download(name,revision=revision,allow_patterns=items,local_dir=str(dest))

def image(directory,output,models):
    ids=np.array((META/"image_ids.txt").read_text(encoding="utf-8").splitlines())
    heads_dir=output/"ade20k_decision_20261026/prepared"
    backbone=output/"cross_backbone_20261028/prepared"
    for d in (heads_dir,backbone): d.mkdir(parents=True,exist_ok=True)
    labels=[]
    def split(i):return "training" if i.startswith("ADE_train") else "validation"
    for i in ids:
        with Image.open(directory/"annotations"/split(i)/(i+".png")) as im:
            mask=np.asarray(im); valid=(mask>=1)&(mask<=150)
            counts=np.bincount(mask[valid],minlength=151)
            labels.append(np.where((counts[[2,3,5,7,13,21]]/valid.sum()).astype("float32")>=.01,1,-1))
    np.savez_compressed(backbone/"labels_oracle.npz",ids=ids,y=np.asarray(labels,dtype=np.int8))
    np.savez_compressed(backbone/"features_public.npz",ids=ids)
    mu=torch.tensor([.485,.456,.406],device=DEVICE)[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device=DEVICE)[None,:,None,None]
    for size,attention,batch in (("small","eager",16),("small","sdpa",32),("base","sdpa",32)):
        spec=models["dinov2-"+size]
        cache=output/"models"/("dinov2-"+size)
        model_files(spec["name"],spec["revision"],cache,["config.json","model.safetensors"])
        model=AutoModel.from_pretrained(cache,local_files_only=True,attn_implementation=attention).eval().to(DEVICE)
        buf={}
        def capture(module,args):buf["head"]=args[0].detach()
        width=model.config.hidden_size;h=model.config.num_attention_heads
        if attention=="eager":
            hook=model.encoder.layer[-1].attention.output.dense.register_forward_pre_hook(capture)
            heads=np.empty((len(ids),h,width//h),dtype="float32")
        else:
            vectors=np.lib.format.open_memmap(backbone/f"dinov2-{size}_pooled.npy",mode="w+",dtype="float32",shape=(len(ids),width))
        for start in range(0,len(ids),batch):
            sl=slice(start,min(start+batch,len(ids)));rgb=[]
            for i in ids[sl]:
                with Image.open(directory/"images"/split(i)/(i+".jpg")) as im:
                    rgb.append(np.asarray(im.convert("RGB").resize((224,224),Image.Resampling.BILINEAR)))
            pixels=torch.from_numpy(np.stack(rgb)).permute(0,3,1,2).to(DEVICE,dtype=torch.float32)/255.
            with torch.inference_mode():
                hidden=model(pixel_values=(pixels-mu)/sd).last_hidden_state
                if attention=="eager":
                    heads[sl]=buf["head"][:,1:].reshape(len(rgb),16,16,h,width//h).mean((1,2)).cpu().numpy()
                else:vectors[sl]=torch.nn.functional.normalize(hidden[:,1:].mean(1),dim=1).cpu().numpy()
        if attention=="eager":
            hook.remove()
            np.savez_compressed(heads_dir/"features_public.npz",ids=ids,global_heads=heads)
        else:vectors.flush()
        del model

def text(directory,output,spec):
    root=output/"goemotions_comparison_20261028"
    dest=root/"prepared";dest.mkdir(parents=True,exist_ok=True)
    model_files(spec["name"],spec["revision"],root/"model",["config.json","model.safetensors","tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.txt"])
    tokenizer=AutoTokenizer.from_pretrained(root/"model",local_files_only=True)
    model=AutoModel.from_pretrained(root/"model",local_files_only=True).eval().to(DEVICE)
    names=(directory/"emotions.txt").read_text(encoding="utf-8").splitlines()
    selected=[names.index(e) for e in EMOTIONS]
    ids=[];roles=[];contents=[];labels=[]
    for filename,role in (("train","training"),("dev","comparison"),("test","audit")):
        with (directory/(filename+".tsv")).open(encoding="utf-8",newline="") as f:
            for message,indices,oid in csv.reader(f,delimiter="\t"):
                positives=set(map(int,indices.split(",")))
                ids.append(oid);roles.append(role);contents.append(message)
                labels.append([1 if k in positives else -1 for k in selected])
    assert len(set(ids))==len(ids)==54263
    np.savez_compressed(dest/"features_public.npz",ids=ids,roles=roles)
    np.savez_compressed(dest/"labels_oracle.npz",ids=ids,y=np.asarray(labels,dtype=np.int8))
    vectors=np.lib.format.open_memmap(dest/"pooled_features.npy",mode="w+",dtype="float32",shape=(len(ids),2,model.config.hidden_size))
    for start in range(0,len(ids),128):
        sl=slice(start,min(start+128,len(ids)))
        tokens=tokenizer(contents[sl],padding=True,truncation=True,max_length=128,return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            hidden=model(**tokens).last_hidden_state; mask=tokens["attention_mask"][...,None].to(hidden.dtype)
            pair=torch.stack([(hidden*mask).sum(1)/mask.sum(1),hidden[:,0]],dim=1)
            vectors[sl]=torch.nn.functional.normalize(pair.float(),dim=-1).cpu().numpy()
    vectors.flush()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ade20k",type=Path,help="extracted ADEChallengeData2016 directory")
    p.add_argument("--goemotions",type=Path,help="official GoEmotions data directory with the three TSV files")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.ade20k is None and args.goemotions is None:p.error("provide at least one input dataset")
    models=json.loads((META/"encoder_revisions.json").read_text(encoding="utf-8"))
    if args.ade20k is not None:image(args.ade20k,args.output,models)
    if args.goemotions is not None:text(args.goemotions,args.output,models["minilm"])
