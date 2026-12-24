#!/usr/bin/env python3
"""Three-layer H100 W8A8 selector; inference requires only NumPy."""
import argparse
import csv
import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np

H100_NUM_SMS, H100_PEAK_INT8_TOPS = 132, 1979.0
H100_HBM3_BW_GBPS, H100_SMEM_OPTIN_BYTES = 3350.0, 227 * 1024
H100_L2_BYTES = 50 * 1024 * 1024
NARROW_TILES128_LIMIT = int(1.5 * H100_NUM_SMS)
MARGIN_GUARD = 0.06
MID_PREFILL_MARGIN_GUARD = 0.12
ENSEMBLE_SEEDS = (42, 137, 2026)
ENSEMBLE_MAX_FEATURES = 0.85
WEIGHT_POWER = 3
RAW_FEATURES = ["family_id", "is_warp_mma", "is_transpose", "is_persistent", "tile_m", "tile_n", "tile_k", "stages", "cluster_m", "is_raster", "full_b_mcast", "tma_store", "m_group", "output_stages", "k_slice", "k_split"]
HW_FEATURES_NO_THERMAL = RAW_FEATURES + ["log_m", "log_n", "log_k", "arith_intensity", "m_div_64", "m_div_128", "m_tiles", "n_tiles", "k_tiles", "total_tiles", "pad_eff_m", "pad_eff_n", "pad_eff", "eff_sms", "cta_waves", "cta_wave_eff", "cta_last_wave_fill", "tiles_per_sm", "m_div_cluster", "cluster_pad_eff", "k_to_n_ratio", "m_to_n_ratio", "epilogue_smem_ratio", "main_smem_ratio", "log_t_comp", "log_t_mem", "log_t_roof", "comp_mem_ratio", "smem_ratio", "pipe_hide", "ws_l2_ratio", "l2_hit", "swizzle_active", "raster_guard_active"]
HW_FEATURES_WITH_THERMAL = HW_FEATURES_NO_THERMAL + ["thermal_proxy"]
MID_OCC_FEATURES = ["smem_ctas_per_sm", "occ_waves"]


def parse_config(row):
    cfg, route, mode = str(row["config"]), row.get("route", ""), int(row.get("mode", 0))
    d = dict(family_id=0, is_warp_mma=0, is_transpose=0, is_persistent=0, is_splitk=0, tile_m=64, tile_n=64, tile_k=128, stages=2, cluster_m=1, is_raster=0, full_b_mcast=0, tma_store=0, m_group=0, output_stages=1, k_slice=1, k_split=1, grid_layout=0, swizzle_mask=0, workspace_bytes=int(row.get("workspace_bytes", 0)))
    if cfg.startswith("warp_mma_"):
        mb, nb, mw, nw, gl, sw, ks, ksp, dyn, ksz = map(int, cfg[len("warp_mma_"):].split()[:10])
        d.update(family_id=0, is_warp_mma=1, tile_m=mb, tile_n=nb, tile_k=ksz, stages=2, k_slice=ks, k_split=ksp, grid_layout=gl, swizzle_mask=sw)
    elif cfg.startswith("wgmma_transpose_"):
        tm, tn, tk, st = map(int, re.search(r"Tile(\d+)x(\d+)x(\d+)_stages(\d+)", cfg).groups())
        d.update(family_id=1, is_transpose=1, tile_m=tn, tile_n=tm, tile_k=tk, stages=st)
    elif "splitk2" in cfg or route == "wgmma_splitk" or mode == 40000000:
        m = re.search(r"(\d+)x(\d+)x(\d+)", cfg)
        tm, tn, tk = map(int, m.groups()) if m else (64, 64, 256)
        d.update(family_id=4, is_splitk=1, tile_m=tm, tile_n=tn, tile_k=tk, stages=4, k_split=2)
    elif "native_sm90_fused_tune_" in cfg:
        tm, tn, tk, st = map(int, re.search(r"(\d+)x(\d+)x(\d+)_pipeline(\d+)", cfg).groups())
        p = int("pingpong" in cfg); cm = re.search(r"cluster(\d+)", cfg); mg = re.search(r"mgroup(\d+)", cfg); out = re.search(r"out(\d+)", cfg)
        d.update(family_id=3 if p else 2, is_persistent=p, tile_m=tm, tile_n=tn, tile_k=tk, stages=st, cluster_m=int(cm.group(1)) if cm else 1, is_raster=int("raster" in cfg), full_b_mcast=int("full_b_multicast" in cfg), tma_store=int("tma_store" in cfg or p), m_group=int(mg.group(1)) if mg else 0, output_stages=int(out.group(1)) if out else 1)
    else:
        d.update(family_id=5, tile_m=128, tile_n=128, tile_k=128, stages=4)
    return d


def _arrays(rows):
    keys = set().union(*(r.keys() for r in rows)) if rows else set()
    return {k: np.asarray([r.get(k, 0) for r in rows]) for k in keys}


def add_hardware_features(rows, thermal_aware=False):
    """Reference selector_experiment_ref Layer 2 features, in NumPy arrays."""
    if not rows: return []
    d = _arrays(rows); g = lambda k: np.asarray(d[k], dtype=np.float64)
    M,N,K,tm,tn,tk,st,cm = (g(k) for k in ("M","N","K","tile_m","tile_n","tile_k","stages","cluster_m"))
    p,tr,wm,rast,outs,ksp = (g(k) for k in ("is_persistent","is_transpose","is_warp_mma","is_raster","output_stages","k_split"))
    mt,nt,kt=np.ceil(M/tm),np.ceil(N/tn),np.ceil(K/(tk*ksp)); total=mt*nt*ksp
    pem,pen=M/(mt*tm),N/(nt*tn); pe=pem*pen
    sms=np.floor(H100_NUM_SMS/cm)*cm; cta_waves=np.ceil(total/sms)
    cta_we=total/(cta_waves*sms); flops=2*M*N*K
    scale=np.where(wm>.5,.35,np.where(tr>.5,.55,np.where(p>.5,.85,.72)))
    tc=flops/(np.maximum(pe,1e-3)*np.maximum(cta_we,1e-3)*H100_PEAK_INT8_TOPS*scale*1e6)
    ba,bb,bc=M*K,N*K,2*M*N; ta=total*tm*(K/ksp); tb=total*tn*(K/ksp)/cm
    wr=(ba+bb)/H100_L2_BYTES; hit=np.clip(1/(1+.5*wr),.15,.92)
    sw=((p>.5)&(rast>.5)&(mt>=64)&(nt>=100)).astype(float); hit=np.clip(hit+.06*sw,.15,.95)
    mem=((ba+bb+bc)+(1-hit)*(ta+tb)*.15)/(H100_HBM3_BW_GBPS*1e3)
    roof=np.maximum(tc,mem); cmr=np.log1p(tc/np.maximum(mem,1e-6)); effst=np.minimum(st,kt)
    smem=((tm+tn)*tk*st+np.where(p>.5,64*32*2*outs*2,0))/H100_SMEM_OPTIN_BYTES
    smem_ctas=np.clip(np.floor(1.0/np.maximum(smem,1e-6)),1.0,4.0)
    occ_waves=np.ceil(total/(sms*smem_ctas))
    pipe=effst*np.sqrt(np.maximum(tm*tn*tk/(128**3),.05)); ai=flops/(ba+bb+bc)
    thermal=np.log1p(ai/256)*(sms/H100_NUM_SMS)*np.log2(np.maximum(K/1024,1))*np.log2(np.maximum(M/512,1))*np.where(cm>=4,1+.35*np.log2(cm),.3)
    f={"log_m":np.log2(M),"log_n":np.log2(N),"log_k":np.log2(K),"log_mnk":np.log2(M)+np.log2(N)+np.log2(K),"arith_intensity":ai,"m_div_64":(M%64==0).astype(float),"m_div_128":(M%128==0).astype(float),"m_tiles":mt,"n_tiles":nt,"k_tiles":kt,"total_tiles":total,"pad_eff_m":pem,"pad_eff_n":pen,"pad_eff":pe,"eff_sms":sms,"cta_waves":cta_waves,"cta_wave_eff":cta_we,"cta_last_wave_fill":((total-1)%sms+1)/sms,"tiles_per_sm":total/sms,"m_div_cluster":(mt%cm==0).astype(float),"cluster_pad_eff":mt/(np.ceil(mt/cm)*cm),"k_to_n_ratio":np.log2(K/N),"m_to_n_ratio":np.log2(M/N),"epilogue_smem_ratio":np.where(p>.5,(64*32*2*outs*2)/H100_SMEM_OPTIN_BYTES,0.0),"main_smem_ratio":((tm+tn)*tk*st)/H100_SMEM_OPTIN_BYTES,"t_comp_us":tc,"t_mem_us":mem,"t_roof_us":roof,"log_t_comp":np.log(np.maximum(tc,1e-3)),"log_t_mem":np.log(np.maximum(mem,1e-3)),"log_t_roof":np.log(np.maximum(roof,1e-3)),"comp_mem_ratio":cmr,"smem_ratio":smem,"smem_ctas_per_sm":smem_ctas,"occ_waves":occ_waves,"pipe_hide":pipe,"ws_l2_ratio":wr,"l2_hit":hit,"swizzle_active":sw,"raster_guard_active":((p>.5)&(rast>.5)&((mt<32)|(nt>=64))).astype(float),"thermal_proxy":thermal}
    if not thermal_aware: f.pop("thermal_proxy")
    return [{**r,**{k:v[i].item() for k,v in f.items()}} for i,r in enumerate(rows)]


def layer1_mask(rows):
    out=[]
    for r in rows:
        m,f,tm,tn,st=r["M"],r["family_id"],r["tile_m"],r["tile_n"],r["stages"]
        tiles128=math.ceil(m/128)*math.ceil(r.get("N",4096)/128)
        keep=(m<=8 and ((f==1 and tm<=16) or (f==0 and tm<=16))) or (9<=m<=16 and ((f==1 and tm==16) or (f==0 and tm<=24)))
        keep |= 17<=m<=32 and ((f==2 and tm==64 and tn<=128) or (f==1 and (m<=20 or m%16==0)))
        keep |= 33<=m<=64 and ((f==2 and tm==64) or f==4)
        keep |= 65<=m<=511 and ((f==3 and tm==64 and st>=6) or f==2 or f==4)
        keep |= 256<=m<512 and (
            (f==3 and r["cluster_m"]<=8 and (
                (tm==64 and tn==128 and r["tile_k"]==128 and st>=6) or
                (tm==128 and tn==128 and r["tile_k"]==128 and st>=4))) or
            (f==2 and tm==128 and tn==128))
        keep |= 512<=m<1024 and ((f==3 and r["cluster_m"]<=8 and (
            (tm==128 and tn==128 and r["tile_k"]==128 and st>=4) or
            (tm==64 and tn==128 and r["tile_k"]==128 and st>=6 and tiles128<NARROW_TILES128_LIMIT))) or
            (f==2 and tm==128 and tn==128))
        keep |= m>=1024 and ((f==3 and r["cluster_m"]<=8 and (
            (tm==128 and tn==128 and st>=4) or
            (tm==64 and tn==128 and st>=8 and tiles128<NARROW_TILES128_LIMIT))) or
            (f==2 and tm==128 and tn==128))
        out.append(bool(keep))
    return np.asarray(out,dtype=bool)


def _config_row(shape,c):
    # lazy import keeps inference independent from tuner setup and its dependencies
    from experiments.h100_w8a8 import latest_tuning as lt
    m,n,k=shape
    if isinstance(c,lt.WarpConfig):
        return dict(M=m,N=n,K=k,**parse_config(dict(config="warp_mma_"+" ".join(map(str,c)),route="warp_mma",mode=c.mode)))
    if isinstance(c,lt.SmallMTransposeConfig):
        return dict(M=m,N=n,K=k,**parse_config(dict(config=f"wgmma_transpose_Ct_BAt_Tile64x{c.tile_n}x{c.tile_k}_stages{c.stages}_wait_fence",route="smallm_transpose",mode=c.mode)))
    if isinstance(c,lt.SplitK2Config):
        return dict(M=m,N=n,K=k,**parse_config(dict(config="wgmma_splitk2_64x64x256",route="wgmma_splitk",mode=c.mode)))
    if isinstance(c,lt.Config):
        p=c.persistent; cfg=f"native_sm90_fused_tune_{c.tile_m}x{c.tile_n}x{c.tile_k}_pipeline{c.stages}"+ (f"_cluster{c.cluster_m}" if p else "") + ("_pingpong" if p else "") + ("_raster" if p==2 else "") + ("_full_b_multicast" if p and c.cluster_m>=8 else "") + ("_tma_store" if c.tma_store else "") + (f"_mgroup{c.m_group}" if c.m_group else "") + (f"_ascale{c.a_scale_policy}_out{c.output_stages}")
        d=parse_config(dict(config=cfg,route="wgmma",mode=c.mode)); return dict(M=m,N=n,K=k,**d)
    cfg=f"native_sm90_unified_{c.tile_m}x{c.tile_n}x256_pipeline4"
    return dict(M=m,N=n,K=k,**parse_config(dict(config=cfg,route="fixed",mode=c.mode)))


def predict_numpy(model, X):
    X=np.asarray(X,dtype=np.float64)
    if X.ndim != 2: raise ValueError("X must be a 2D feature matrix")
    result=np.full(X.shape[0],model["baseline_prediction"],dtype=np.float64)
    for tree in model["trees"]:
        count=len(tree)
        feature=np.fromiter((n["feature_idx"] for n in tree),np.int32,count=count)
        threshold=np.fromiter((n["num_threshold"] for n in tree),np.float64,count=count)
        left=np.fromiter((n["left"] for n in tree),np.int32,count=count)
        right=np.fromiter((n["right"] for n in tree),np.int32,count=count)
        value=np.fromiter((n["value"] for n in tree),np.float64,count=count)
        leaf=np.fromiter((n["is_leaf"] for n in tree),bool,count=count)
        missing_left=np.fromiter((n["missing_go_to_left"] for n in tree),bool,count=count)
        active=np.arange(len(X)); node=np.zeros(len(X),dtype=np.int32)
        while len(active):
            ids=node[active]; leaves=leaf[ids]
            if np.any(leaves):
                done=active[leaves]
                result[done]+=value[node[done]]
                active=active[~leaves]
            if not len(active): break
            ids=node[active]; vals=X[active,feature[ids]]
            node[active]=np.where(np.where(np.isnan(vals),missing_left[ids],vals<=threshold[ids]),left[ids],right[ids])
    return result


class ModelSelector:
    def __init__(self, model): self.model=model
    @classmethod
    def load(cls,path):
        model=json.loads(Path(path).read_text())
        thermal=model.get("thermal_aware")
        expected=HW_FEATURES_WITH_THERMAL if thermal is True else HW_FEATURES_NO_THERMAL
        if model.get("format_version")!=4 or not isinstance(thermal,bool) or model.get("feature_names")!=expected or set(model.get("regimes",{}))!={"small","mid","prefill"}: raise ValueError("invalid selector model schema")
        for rname,tree_model in model["regimes"].items():
            rcols=tree_model.get("feature_names",model["feature_names"])
            if not math.isfinite(tree_model.get("baseline_prediction",float("nan"))) or not math.isfinite(tree_model.get("learning_rate",float("nan"))): raise ValueError("invalid model baseline")
            for tree in tree_model.get("trees",[]):
                if not tree: raise ValueError("empty tree")
                for i,node in enumerate(tree):
                    if not all(k in node for k in ("feature_idx","num_threshold","left","right","value","is_leaf","missing_go_to_left")) or not math.isfinite(node["value"]): raise ValueError("invalid tree node")
                    if not node["is_leaf"] and (not 0<=node["feature_idx"]<len(rcols) or not i<node["left"]<len(tree) or not i<node["right"]<len(tree)): raise ValueError("invalid tree edge")
        return cls(model)
    def predict(self,rows):
        if not rows: return np.empty(0,dtype=np.float64)
        feats=add_hardware_features(rows,self.model["thermal_aware"])
        if "regimes" not in self.model:
            names=self.model["feature_names"]
            X=np.asarray([[r.get(n,0) for n in names] for r in feats])
            return predict_numpy(self.model,X)
        result=np.empty(len(rows)); ms=np.asarray([r["M"] for r in rows])
        for key,mask in (("small",ms<=16),("mid",(ms>16)&(ms<=128)),("prefill",ms>128)):
            if np.any(mask):
                rm=self.model["regimes"][key]
                rcols=rm.get("feature_names",self.model["feature_names"])
                Xm=np.asarray([[feats[idx].get(n,0) for n in rcols] for idx in np.flatnonzero(mask)])
                result[mask]=predict_numpy(rm,Xm)
        return result
    def select_topk(self,M,N,K,candidates,top_k=4,diversify=True):
        if any(isinstance(x,bool) or not isinstance(x,(int,np.integer)) or x<=0 for x in (M,N,K,top_k)): raise ValueError("M, N, K and top_k must be positive integers")
        rows=[_config_row((M,N,K),c) if not isinstance(c,dict) else {**c,"M":M,"N":N,"K":K} for c in candidates]
        mask=layer1_mask(rows); inds=np.flatnonzero(mask)
        if not len(inds): return []
        scores=self.predict([rows[i] for i in inds]); score_order=np.argsort(scores,kind="stable"); order=inds[score_order]
        best_score=float(scores[score_order[0]])
        chosen=[]; seen=set()
        if M>16 and diversify and top_k>=4:
            margin=MID_PREFILL_MARGIN_GUARD if 512<=M<1024 else MARGIN_GUARD
            def skip_pass1(r):
                if r["family_id"]==2 and r["tile_n"]>=64 and r.get("tma_store",1)==0: return True
                return M>=512 and (r["is_persistent"] and r["output_stages"]==2 or
                    r["is_persistent"] and r["tile_m"]==128 and r["tile_n"]==128 and
                    r["tile_k"]==128 and K>=768 and r["stages"]<6)
            if M>=512:
                cluster_seen=set()
                for oi,i in zip(score_order,order):
                    if float(scores[oi])>best_score+margin: break
                    if skip_pass1(rows[i]): continue
                    cluster=(rows[i]["family_id"],rows[i]["tile_m"],rows[i]["tile_n"],rows[i]["cluster_m"])
                    if cluster not in cluster_seen:
                        chosen.append(i);cluster_seen.add(cluster)
                        seen.add((rows[i]["family_id"],rows[i]["tile_m"],rows[i]["tile_n"],rows[i]["cluster_m"],rows[i]["is_raster"]))
                    if len(chosen)>=top_k:break
            if len(chosen)<top_k:
                for oi,i in zip(score_order,order):
                    if float(scores[oi])>best_score+margin: break
                    if skip_pass1(rows[i]): continue
                    bucket=(rows[i]["family_id"],rows[i]["tile_m"],rows[i]["tile_n"],rows[i]["cluster_m"],rows[i]["is_raster"]) if M>=512 else (rows[i]["family_id"],rows[i]["tile_m"],rows[i]["tile_n"],rows[i]["tile_k"],int(rows[i]["stages"]<=3))
                    if bucket not in seen: chosen.append(i);seen.add(bucket)
                    if len(chosen)>=top_k:break
            clone_keys=set()
            clone_fields=("family_id","tile_m","tile_n","tile_k","stages","cluster_m","is_raster","output_stages","k_slice","k_split")
            for i in chosen: clone_keys.add(tuple(rows[i][k] for k in clone_fields))
            for i in order:
                if len(chosen)>=top_k:break
                key=tuple(rows[i][k] for k in clone_fields)
                if key not in clone_keys: chosen.append(i);clone_keys.add(key)
        for i in order:
            if len(chosen)>=top_k:break
            if i not in chosen:chosen.append(i)
        return [candidates[i] for i in chosen]


def deduplicate_training_rows(rows):
    """Collapse only persistent-WGMMA rows differing solely in a_scale_policy."""
    best={}
    for row in rows:
        cfg=row["config"]
        if "native_sm90_fused_tune_" in cfg and "pingpong" in cfg and re.search(r"_ascale[012](?=_|$)",cfg):
            key=(row["M"],row["N"],row["K"],re.sub(r"_ascale[012](?=_|$)","_ascale*",cfg))
        else:
            # Preserve every non-persistent sample, including warp_mma configs.
            key=(row["M"],row["N"],row["K"],cfg,id(row))
        if key not in best or float(row["median_us"])<float(best[key]["median_us"]): best[key]=row
    return list(best.values())


def _export_model(regs, feature_names):
    trees=[]
    for reg in regs:
        for iteration in reg._predictors:
            for predictor in iteration:
                nodes=predictor.nodes
                trees.append([dict(feature_idx=int(x["feature_idx"]),num_threshold=float(x["num_threshold"]),left=int(x["left"]),right=int(x["right"]),value=float(x["value"])/len(regs),is_leaf=bool(x["is_leaf"]),missing_go_to_left=bool(x["missing_go_to_left"])) for x in nodes])
    return dict(feature_names=feature_names,baseline_prediction=float(np.mean([reg._baseline_prediction[0,0] for reg in regs])),learning_rate=float(regs[0].learning_rate),trees=trees)


def _fit_export(train_rows, feature_names, thermal_aware, max_iter=150):
    # sklearn is deliberately confined to training; model inference stays NumPy-only.
    from sklearn.ensemble import HistGradientBoostingRegressor
    feats=add_hardware_features(train_rows,thermal_aware)
    X=np.asarray([[r.get(n,0) for n in feature_names] for r in feats],dtype=np.float64)
    y=np.asarray([math.log(float(r["median_us"])/float(r["shape_best_us"])) for r in train_rows])
    rel=np.exp(y); weights=1/(rel**WEIGHT_POWER)
    regs=[]
    for seed in ENSEMBLE_SEEDS:
        reg=HistGradientBoostingRegressor(loss="squared_error",learning_rate=.08,max_iter=max_iter,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=1.,max_features=ENSEMBLE_MAX_FEATURES,random_state=seed)
        reg.fit(X,y,sample_weight=weights);regs.append(reg)
    model=_export_model(regs,feature_names)
    mean_sklearn_pred=np.mean([reg.predict(X) for reg in regs],axis=0)
    parity=float(np.max(np.abs(mean_sklearn_pred-predict_numpy(model,X))))
    if parity>=1e-5: raise AssertionError(f"sklearn/NumPy prediction mismatch: {parity}")
    return model,parity


def train_model(data_path, out_path, thermal_aware=False, max_iter=150):
    """Train both M regimes and write one pure-NumPy inference JSON."""
    if isinstance(max_iter,bool) or not isinstance(max_iter,int) or max_iter<1: raise ValueError("max_iter must be a positive integer")
    rows=[]
    with Path(data_path).open(newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r={**r,"M":int(r["M"]),"N":int(r["N"]),"K":int(r["K"]),"mode":int(r["mode"]),"workspace_bytes":int(r["workspace_bytes"]),"median_us":float(r["median_us"])}
            if min(r["M"],r["N"],r["K"])<=0 or not math.isfinite(r["median_us"]) or r["median_us"]<=0: raise ValueError("training shapes and latencies must be finite and positive")
            r.update(parse_config(r)); rows.append(r)
    if not rows: raise ValueError("training dataset is empty")
    rows=deduplicate_training_rows(rows)
    keep=layer1_mask(rows); rows=[r for r,k in zip(rows,keep) if k]
    best={}
    for r in rows: best[(r["M"],r["N"],r["K"])]=min(best.get((r["M"],r["N"],r["K"]),float("inf")),r["median_us"])
    for r in rows:r["shape_best_us"]=best[(r["M"],r["N"],r["K"])]
    cols=HW_FEATURES_WITH_THERMAL if thermal_aware else HW_FEATURES_NO_THERMAL
    mid_cols=cols+MID_OCC_FEATURES
    regimes={}
    for name,subset,rcols in (("small",[r for r in rows if r["M"]<=16],cols),("mid",[r for r in rows if 17<=r["M"]<=128],mid_cols),("prefill",[r for r in rows if r["M"]>=32 and r.get("source_stage")!="train_48_gapfill"],cols)):
        if not subset: raise ValueError(f"no training rows for {name} M regime")
        regimes[name],err=_fit_export(subset,rcols,thermal_aware,max_iter)
        print(f"{name}: {len(subset)} rows, sklearn/NumPy max abs error {err:.3g}")
    payload={"format_version":4,"thermal_aware":bool(thermal_aware),"feature_names":cols,"regimes":regimes}
    target=Path(out_path);target.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=f".{target.name}.",suffix=".tmp",dir=target.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f: json.dump(payload,f,separators=(",",":"));f.write("\n")
        os.replace(tmp,target)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return payload


def train_both(data_path, out_dir):
    out=Path(out_dir); train_model(data_path,out/"v18_selector_general.json",False);train_model(data_path,out/"v18_selector_thermal.json",True)


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True); t=sub.add_parser("train")
    t.add_argument("--data",type=Path,required=True);t.add_argument("--out-dir",type=Path,default=Path("models"));args=p.parse_args()
    train_both(args.data,args.out_dir)


if __name__=="__main__":main()

