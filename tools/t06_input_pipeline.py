from __future__ import annotations
import argparse, itertools, json, os, tempfile, time
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from rfexp.data import BalancedPairBatchSampler, H5Metadata, PositivePairDataset

def _signature(meta):
    p=meta.path.resolve()
    st=p.stat()
    return {"path":str(p),"size":st.st_size,"mtime_ns":st.st_mtime_ns,
            "device":st.st_dev,"inode":st.st_ino,"samples":meta.sample_count}

def prepare(meta, root):
    root.mkdir(parents=True, exist_ok=True)
    target=root/meta.dataset
    sig=_signature(meta)
    if not target.exists():
        tmp=Path(tempfile.mkdtemp(prefix=meta.dataset+".",dir=root))
        train=meta.indices(partitions="train")
        with h5py.File(meta.path,"r") as f:
            x=f["X"]
            out=np.lib.format.open_memmap(tmp/"train.npy",mode="w+",dtype=np.float32,shape=(len(train),*x.shape[1:]))
            # Read contiguous ranges once instead of inflating the same random chunks every epoch.
            for lo in range(0,meta.sample_count,256):
                hi=min(lo+256,meta.sample_count)
                a,b=np.searchsorted(train,[lo,hi])
                if b>a:
                    out[a:b]=np.asarray(x[lo:hi],dtype=np.float32)[train[a:b]-lo]
            out.flush()
            del out
        if _signature(meta)!=sig:
            raise RuntimeError("Input file changed during cache construction")
        (tmp/"source.json").write_text(json.dumps(sig))
        os.rename(tmp,target)
    if json.loads((target/"source.json").read_text())!=sig:
        raise RuntimeError("Cache does not match current source file")
    return target/"train.npy"

class CachedTrainPairDataset(PositivePairDataset):
    def __init__(self,meta,cache):
        super().__init__(meta)
        self.cache=Path(cache)
        self.positions=np.full(meta.sample_count,-1,dtype=np.int64)
        self.positions[self.train_indices]=np.arange(len(self.train_indices),dtype=np.int64)
        self._rows=None
    def __getstate__(self):
        state=super().__getstate__()
        state["_rows"]=None
        return state
    def _read_signal_rows(self,indices):
        p=self.positions[np.asarray(indices,dtype=np.int64)]
        if np.any(p<0):
            raise ValueError("Non-training index in training cache")
        if self._rows is None:
            self._rows=np.load(self.cache,mmap_mode="r",allow_pickle=False)
            if self._rows.shape!=(len(self.train_indices),2,self.metadata.signal_length):
                raise ValueError("Bad training cache shape")
        return self._rows[p]
    def __getitem__(self,request):
        return self.__getitems__([request])[0]

def main():
    from tools.run_round3_t06_logitnorm_external import DEFAULT_CONFIG, load_config, resolved_dataset_config
    a=argparse.ArgumentParser()
    a.add_argument("dataset"); a.add_argument("--cache", type=Path, default=Path("artifacts/round3_r2/.t06_train_cache"))
    a.add_argument("--batches",type=int,default=36)
    args=a.parse_args()
    c=load_config(DEFAULT_CONFIG); dc=resolved_dataset_config(c,args.dataset); io=dc["io"]; s=dc["sampler"]
    md=H5Metadata(dc["h5_path"],args.dataset,io["h5_cache_mib"],io["h5_cache_slots"])
    ds=PositivePairDataset(md)
    bs=BalancedPairBatchSampler(ds, classes_per_batch=s["classes_per_microbatch"],anchors_per_class=s["anchors_per_class"],batches_per_epoch=c["training"]["optimizer_updates_per_epoch"]*s["gradient_accumulation"],seed=42,epoch=0)
    template=list(itertools.islice(iter(bs),args.batches+6))
    print("fixed_batches",len(template),"BATCH_PAIRS",len(template[0]),flush=True)
    start=time.perf_counter()
    cache=prepare(md,args.cache)
    print("cache_build_s",round(time.perf_counter()-start,2),"bytes",cache.stat().st_size,flush=True)
    opt=CachedTrainPairDataset(md,cache)
    # Compare same requests, row order, labels, and each signal exactly.
    for reqs in template[::max(1,len(template)//6)]:
        for x,y in zip(ds.__getitems__(reqs),opt.__getitems__(reqs)):
            assert x.keys()==y.keys()
            for k in x:
                assert torch.equal(x[k],y[k]) if torch.is_tensor(x[k]) else x[k]==y[k],k
    ds.close(); opt._rows=None
    print("batch_parity PASS",flush=True)
    default=io["training_workers"]
    for label,data,nw in (("H5_base",ds,default),("H5_more",ds, min(6,default+2)),("mmap_base",opt,default),("H5_base_repeat",ds,default)):
        loader=DataLoader(data,batch_sampler=template,num_workers=nw,persistent_workers=True,pin_memory=True,prefetch_factor=io["prefetch_factor"])
        it=iter(loader)
        for _ in range(6): next(it)
        t=time.perf_counter()
        rows=sum(len(batch["y"]) for batch in it)
        secs=time.perf_counter()-t
        print(label,"workers",nw,"pairs",rows,"sec",round(secs,3),"pairs/s",round(rows/secs,1),flush=True)
        it._shutdown_workers()
        del it,loader

if __name__=="__main__":
    main()
