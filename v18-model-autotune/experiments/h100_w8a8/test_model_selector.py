"""Contract tests for the NumPy-only selector and model-guided candidate path."""
import builtins
import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments.h100_w8a8 import model_selector as selector
from experiments.h100_w8a8 import model_autotune as autotune
from experiments.h100_w8a8 import latest_tuning as tune


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/v18_dataset_288.csv"
SHAPES = ((8,8192,4096),(16,3072,4096),(48,6144,4096),
          (512,4096,4096),(1536,5120,5120),(6144,8192,4096))


class ModelSelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="model-selector-test-")
        cls.models = Path(cls.temp.name)
        # Train from representative, Layer-1-legal measured rows in each regime.
        small, mid, prefill = [], [], []
        with DATA.open(newline="") as f:
            for r in csv.DictReader(f):
                r.update(M=int(r["M"]),N=int(r["N"]),K=int(r["K"]),mode=int(r["mode"]),
                         workspace_bytes=int(r["workspace_bytes"]),median_us=float(r["median_us"]))
                r.update(selector.parse_config(r))
                if not selector.layer1_mask([r])[0]:
                    continue
                target = small if r["M"] <= 16 else mid if r["M"] <= 128 else prefill
                if len(target) < 80:
                    target.append(r)
                if len(small) >= 80 and len(mid) >= 80 and len(prefill) >= 80:
                    break
        rows = small + mid + prefill
        cls.training_csv = cls.models / "training.csv"
        with cls.training_csv.open("w", newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
        selector.train_model(cls.training_csv,cls.models/"general.json",False,max_iter=3)
        selector.train_model(cls.training_csv,cls.models/"thermal.json",True,max_iter=3)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_training_export_and_numpy_parity(self):
        for path in (self.models/"general.json",self.models/"thermal.json"):
            model=json.loads(path.read_text())
            self.assertEqual(set(model["regimes"]),{"small","mid","prefill"})
            for regime in model["regimes"].values():
                self.assertTrue(regime["trees"])
                for tree in regime["trees"][:1]:
                    self.assertTrue({"feature_idx","num_threshold","left","right","value","is_leaf","missing_go_to_left"} <= tree[0].keys())
        prediction=selector.ModelSelector.load(self.models/"general.json").predict([
            {"M":8,"N":8192,"K":4096,"family_id":0,"is_warp_mma":1,"is_transpose":0,
             "is_persistent":0,"tile_m":16,"tile_n":16,"tile_k":128,"stages":2,"cluster_m":1,
             "is_raster":0,"full_b_mcast":0,"tma_store":0,"m_group":0,"output_stages":1,
             "k_slice":1,"k_split":1}])
        self.assertTrue(np.isfinite(prediction).all())

    def test_thermal_models_have_distinct_feature_schema(self):
        general=json.loads((self.models/"general.json").read_text())
        thermal=json.loads((self.models/"thermal.json").read_text())
        self.assertFalse(general["thermal_aware"]);self.assertTrue(thermal["thermal_aware"])
        self.assertNotIn("thermal_proxy",general["feature_names"])
        self.assertIn("thermal_proxy",thermal["feature_names"])
        self.assertEqual(general["format_version"],4)
        self.assertEqual(len(general["feature_names"]),50)
        self.assertEqual(len(thermal["feature_names"]),51)
        self.assertEqual(len(general["regimes"]["mid"]["feature_names"]),52)
        for feature in ("M","N","K","waves","wave_eff","last_wave_fill"):
            self.assertNotIn(feature,selector.HW_FEATURES_NO_THERMAL)
        for feature in ("cta_waves","cta_wave_eff","cta_last_wave_fill","log_m","log_n","log_k"):
            self.assertIn(feature,selector.HW_FEATURES_NO_THERMAL)
        for mutate in (lambda m: m.update(format_version=3),
                       lambda m: m.update(feature_names=m["feature_names"][:-1]),
                       lambda m: m.update(feature_names=list(reversed(m["feature_names"])))):
            payload=json.loads((self.models/"general.json").read_text())
            mutate(payload)
            with tempfile.NamedTemporaryFile(mode="w",suffix=".json") as f:
                json.dump(payload,f);f.flush()
                with self.assertRaises(ValueError): selector.ModelSelector.load(f.name)

    def test_numpy_tree_equality_and_missing_direction(self):
        model={"baseline_prediction":0.25,"learning_rate":0.5,"trees":[[
            {"feature_idx":0,"num_threshold":1.0,"left":1,"right":2,"value":0.0,
             "is_leaf":False,"missing_go_to_left":True},
            {"feature_idx":-1,"num_threshold":0.0,"left":0,"right":0,"value":2.0,
             "is_leaf":True,"missing_go_to_left":False},
            {"feature_idx":-1,"num_threshold":0.0,"left":0,"right":0,"value":-2.0,
             "is_leaf":True,"missing_go_to_left":False},
        ]]}
        got=selector.predict_numpy(model,np.asarray([[1.0],[1.01],[np.nan]]))
        np.testing.assert_allclose(got,[2.25,-1.75,2.25],rtol=0,atol=0)

    def test_reference_hardware_features_match(self):
        def scalar_expected(r):
            M,N,K,tm,tn,tk,st,cm=(r[k] for k in ("M","N","K","tile_m","tile_n","tile_k","stages","cluster_m"))
            p,tr,wm,rast,outs,ksp=(r[k] for k in ("is_persistent","is_transpose","is_warp_mma","is_raster","output_stages","k_split"))
            mt,nt,kt=math.ceil(M/tm),math.ceil(N/tn),math.ceil(K/(tk*ksp));total=mt*nt*ksp
            pem,pen=M/(mt*tm),N/(nt*tn);pe=pem*pen
            sms=math.floor(selector.H100_NUM_SMS/cm)*cm;cta_waves=math.ceil(total/sms)
            cta_we=total/(cta_waves*sms);flops=2*M*N*K
            scale=.35 if wm>.5 else .55 if tr>.5 else .85 if p>.5 else .72
            tc=flops/(max(pe,1e-3)*max(cta_we,1e-3)*selector.H100_PEAK_INT8_TOPS*scale*1e6)
            ba,bb,bc=M*K,N*K,2*M*N;ta=total*tm*(K/ksp);tb=total*tn*(K/ksp)/cm
            wr=(ba+bb)/(50*1024*1024);hit=min(max(1/(1+.5*wr),.15),.92)
            sw=float(p>.5 and rast>.5 and mt>=64 and nt>=100);hit=min(max(hit+.06*sw,.15),.95)
            mem=((ba+bb+bc)+(1-hit)*(ta+tb)*.15)/(3350*1e3);roof=max(tc,mem)
            cmr=math.log1p(tc/max(mem,1e-6));effst=min(st,kt)
            smem=((tm+tn)*tk*st+(64*32*2*outs*2 if p>.5 else 0))/selector.H100_SMEM_OPTIN_BYTES
            smem_ctas=float(min(4,max(1,math.floor(1.0/max(smem,1e-6)))))
            occ_waves=float(math.ceil(total/(sms*smem_ctas)))
            pipe=effst*math.sqrt(max(tm*tn*tk/(128**3),.05));ai=flops/(ba+bb+bc)
            thermal=math.log1p(ai/256)*(sms/selector.H100_NUM_SMS)*math.log2(max(K/1024,1))*math.log2(max(M/512,1))*(1+.35*math.log2(cm) if cm>=4 else .3)
            names=("log_m","log_n","log_k","arith_intensity","m_div_64","m_div_128","m_tiles","n_tiles","k_tiles","total_tiles","pad_eff_m","pad_eff_n","pad_eff","eff_sms","cta_waves","cta_wave_eff","cta_last_wave_fill","tiles_per_sm","m_div_cluster","cluster_pad_eff","k_to_n_ratio","m_to_n_ratio","epilogue_smem_ratio","main_smem_ratio","log_t_comp","log_t_mem","log_t_roof","comp_mem_ratio","smem_ratio","smem_ctas_per_sm","occ_waves","pipe_hide","ws_l2_ratio","l2_hit","swizzle_active","raster_guard_active","thermal_proxy")
            vals=(math.log2(M),math.log2(N),math.log2(K),ai,float(M%64==0),float(M%128==0),mt,nt,kt,total,pem,pen,pe,sms,cta_waves,cta_we,((total-1)%sms+1)/sms,total/sms,float(mt%cm==0),mt/(math.ceil(mt/cm)*cm),math.log2(K/N),math.log2(M/N),
                  (64*32*2*outs*2 if p>.5 else 0)/selector.H100_SMEM_OPTIN_BYTES,((tm+tn)*tk*st)/selector.H100_SMEM_OPTIN_BYTES,
                  math.log(max(tc,1e-3)),math.log(max(mem,1e-3)),math.log(max(roof,1e-3)),cmr,smem,smem_ctas,occ_waves,pipe,wr,hit,sw,float(p>.5 and rast>.5 and (mt<32 or nt>=64)),thermal)
            return dict(zip(names,vals))
        raw_rows=[]
        for shape,features in (((512,3200,5120),(128,128,128,5,4,1,0,0,1,2,1)),
                               ((31,1024,1536),(64,128,64,3,2,0,0,0,0,1,1))):
            M,N,K=shape;tm,tn,tk,st,cm,p,tr,wm,rast,outs,ksp=features
            raw_rows.append(dict(M=M,N=N,K=K,family_id=3 if p else 2,is_warp_mma=wm,is_transpose=tr,is_persistent=p,
                tile_m=tm,tile_n=tn,tile_k=tk,stages=st,cluster_m=cm,is_raster=rast,full_b_mcast=0,tma_store=p,
                m_group=0,output_stages=outs,k_slice=1,k_split=ksp))
        ours=selector.add_hardware_features(raw_rows,thermal_aware=True)
        for row,got in zip(raw_rows,ours):
            expected={**row,**scalar_expected(row)}
            for key in selector.HW_FEATURES_WITH_THERMAL:
                self.assertAlmostEqual(float(got[key]),float(expected[key]),delta=1e-10,msg=key)

    def test_layer1_allows_wgmma_64x128_for_mid_m(self):
        for m in range(17, 33):
            row={"M":m,"family_id":2,"tile_m":64,"tile_n":128,"stages":4}
            self.assertTrue(selector.layer1_mask([row])[0],m)

    def test_layer1_smallm_transpose_padding_gate(self):
        rows=[{"M":m,"family_id":1,"tile_m":128,"tile_n":64,"stages":4} for m in (20,24,32)]
        self.assertEqual(selector.layer1_mask(rows).tolist(),[True,False,True])

    def test_layer1_large_persistent_tiles128_gate_and_no_64x256(self):
        self.assertEqual(selector.NARROW_TILES128_LIMIT,int(1.5*selector.H100_NUM_SMS))
        self.assertEqual(selector.MARGIN_GUARD,0.06)
        def row(m,n,tm,tn):
            return dict(M=m,N=n,family_id=3,is_persistent=1,tile_m=tm,tile_n=tn,tile_k=128,
                        stages=8,cluster_m=4,is_raster=0)
        rows=[row(1024,2560,64,128),row(512,6400,64,128),row(512,7168,64,128),row(1024,4096,64,256),
              row(768,4096,64,128),row(768,4224,64,128)]
        self.assertEqual(selector.layer1_mask(rows).tolist(),[True,False,False,False,True,False])

    def test_margin_guard_and_mid_prefill_cluster_coverage(self):
        rows=[]
        for family,tm,tn,cm,raster,outs,st in ((3,128,128,1,0,1,4),(3,128,128,1,0,2,4),
                    (3,128,128,2,0,1,4),(3,128,128,1,1,1,4),(2,128,128,1,0,1,4)):
            rows.append(dict(M=512,family_id=family,is_persistent=int(family==3),tile_m=tm,tile_n=tn,
                tile_k=128,stages=st,cluster_m=cm,is_raster=raster,output_stages=outs,
                is_warp_mma=0,is_transpose=0,full_b_mcast=0,tma_store=1,m_group=0,k_slice=1,k_split=1))
        model=selector.ModelSelector.load(self.models/"general.json")
        candidates=[{**r,"family_id":3,"is_persistent":1,"output_stages":1,"stages":6,
                     "tile_m":128,"tile_n":128,"cluster_m":cm,"is_raster":raster}
                    for r,cm,raster in zip(rows,(1,1,2,3,4),(0,1,0,0,0))]
        self.assertEqual(selector.MID_PREFILL_MARGIN_GUARD,.12)
        for m,uses_mid_margin in ((128,False),(512,True),(1024,False)):
            if m==128:
                cands=[{**c,"family_id":2,"is_persistent":0,"tile_m":64,"tile_n":tn,"tile_k":tk,"stages":st,"cluster_m":1}
                       for c,(tn,tk,st) in zip(candidates,((128,128,3),(128,128,4),(128,256,4),(64,256,6),(64,128,4)))]
            else:
                cands=candidates
            with self.subTest(M=m),mock.patch.object(model,"predict",return_value=np.asarray([0,.01,.02,.03,.1])):
                selected=model.select_topk(m,4096,4096,cands,top_k=4)
                self.assertEqual(selected[0],cands[0])
                self.assertEqual(cands[4] in selected,uses_mid_margin)
                if m==512:self.assertEqual([r["cluster_m"] for r in selected[:4]],[1,2,3,4])

    def test_very_large_m_pass1_covers_clusters_before_raster_slots(self):
        rows=[]
        for cm,raster,outs in ((8,1,2),(8,1,1),(4,1,1),(4,0,1),(8,0,1),(2,0,1),(2,1,1)):
            rows.append(dict(family_id=3,is_persistent=1,tile_m=128,tile_n=128,tile_k=128,stages=6,
                cluster_m=cm,is_raster=raster,output_stages=outs,is_warp_mma=0,is_transpose=0,
                full_b_mcast=0,tma_store=1,m_group=0,k_slice=1,k_split=1))
        model=selector.ModelSelector.load(self.models/"general.json")
        scores=np.asarray([0,.01,.02,.03,.04,.05,.06])
        with mock.patch.object(model,"predict",side_effect=lambda rs:scores[:len(rs)]):
            for m in (1024,6144):
                with self.subTest(M=m):
                    selected=model.select_topk(m,7168,7168,rows,top_k=4)
                    clusters=[r["cluster_m"] for r in selected[:3]]
                    self.assertEqual(clusters,[8,4,2])
                    self.assertEqual([(r["cluster_m"],r["is_raster"]) for r in selected],
                                     [(8,1),(4,1),(2,0),(4,0)])

    def test_mid_prefill_pass1_prefers_six_stages_with_fallbacks(self):
        model=selector.ModelSelector.load(self.models/"general.json")
        def row(st,cm):
            return dict(family_id=3,is_persistent=1,tile_m=128,tile_n=128,tile_k=128,
                stages=st,cluster_m=cm,is_raster=0,output_stages=1,is_warp_mma=0,
                is_transpose=0,full_b_mcast=0,tma_store=1,m_group=0,k_slice=1,k_split=1)
        rows=[row(4,1),row(6,1),row(6,2),row(6,3),row(6,4)]
        scores=np.asarray([0,.01,.02,.03,.04])
        with mock.patch.object(model,"predict",side_effect=lambda rs:scores[:len(rs)]):
            selected=model.select_topk(512,4096,1024,rows,top_k=4)
            self.assertNotIn(rows[0],selected)
            self.assertIn(rows[1],selected)
            # If Pass 1 cannot fill, the lower-stage candidate remains a Pass 2 option.
            fallback=model.select_topk(512,4096,1024,rows[:2],top_k=4)
            self.assertEqual(set(map(id,fallback)),set(map(id,rows[:2])))
            # K below the threshold disables the low-stage skip.
            self.assertEqual(model.select_topk(512,4096,512,rows[:2],top_k=4)[0],rows[0])

    def test_fit_export_folds_three_seed_ensemble_with_exact_parity(self):
        from sklearn.ensemble import HistGradientBoostingRegressor
        rows=[]
        for i in range(80):
            rows.append(dict(M=32+i%5,N=256,K=128,median_us=1.+i/100,
                shape_best_us=1.,family_id=i%3,is_warp_mma=0,is_transpose=0,is_persistent=0,
                tile_m=64,tile_n=64,tile_k=128,stages=2,cluster_m=1,is_raster=0,
                full_b_mcast=0,tma_store=0,m_group=0,output_stages=1,k_slice=1,k_split=1))
        feature_names=selector.RAW_FEATURES
        weights=np.asarray([1/(r["median_us"]**selector.WEIGHT_POWER) for r in rows])
        fitted=[]
        def make_regressor(*args,**kwargs):
            reg=HistGradientBoostingRegressor(*args,**kwargs);fitted.append(reg);return reg
        with mock.patch("sklearn.ensemble.HistGradientBoostingRegressor",side_effect=make_regressor):
            model,parity=selector._fit_export(rows,feature_names,False,max_iter=3)
        X=np.asarray([[r[n] for n in feature_names] for r in rows],dtype=np.float64)
        mean_prediction=np.mean([r.predict(X) for r in fitted],axis=0)
        np.testing.assert_allclose(selector.predict_numpy(model,X),mean_prediction,rtol=0,atol=1e-5)
        self.assertEqual(selector.ENSEMBLE_SEEDS,(42,137,2026))
        self.assertEqual(selector.ENSEMBLE_MAX_FEATURES,.85)
        self.assertEqual(selector.WEIGHT_POWER,3)
        self.assertAlmostEqual(model["baseline_prediction"],np.average(np.log([r["median_us"] for r in rows]),weights=weights))
        offset=0
        for reg in fitted:
            for iteration in reg._predictors:
                for predictor in iteration:
                    np.testing.assert_array_equal([node["value"] for node in model["trees"][offset]],predictor.nodes["value"]/3)
                    offset+=1
        self.assertLess(parity,1e-5)
        self.assertEqual(model["baseline_prediction"],float(np.mean([r._baseline_prediction[0,0] for r in fitted])))
        self.assertEqual(len(model["trees"]),sum(len(r._predictors) for r in fitted))
        self.assertEqual(len(selector.HW_FEATURES_NO_THERMAL),50)
        self.assertTrue(all(r.max_features==selector.ENSEMBLE_MAX_FEATURES for r in fitted))
        self.assertEqual([r.random_state for r in fitted],list(selector.ENSEMBLE_SEEDS))

    def test_clone_suppression_fills_distinct_tiles_and_stages(self):
        rows=[]
        for tm,tn,st,mg,tstore in ((128,128,4,0,0),(128,128,4,1,0),(128,128,4,0,1),
                                   (64,128,4,0,0),(128,64,5,0,0),(128,128,6,0,0)):
            rows.append(dict(M=256,family_id=2,is_persistent=0,tile_m=tm,tile_n=tn,tile_k=128,
                stages=st,cluster_m=1,is_raster=0,output_stages=1,is_warp_mma=0,is_transpose=0,
                full_b_mcast=0,tma_store=tstore,m_group=mg,k_slice=1,k_split=1))
        model=selector.ModelSelector.load(self.models/"general.json")
        with mock.patch.object(model,"predict",return_value=np.asarray([0,.01,.02,.2,.3,.4])):
            selected=model.select_topk(256,4096,4096,rows,top_k=4)
        self.assertEqual([(r["tile_m"],r["tile_n"],r["stages"]) for r in selected],
                         [(128,128,4),(64,128,4),(128,64,5),(128,128,6)])

    def test_small_m_keeps_pure_score_order(self):
        rows=[dict(candidate_id=i,M=16,family_id=f,is_warp_mma=int(f==0),is_transpose=int(f==1),is_persistent=0,
            tile_m=16,tile_n=64,tile_k=128,stages=2,cluster_m=1,is_raster=0,full_b_mcast=0,
            tma_store=0,m_group=0,output_stages=1,k_slice=1,k_split=1) for i,f in enumerate((0,1,0,1))]
        model=selector.ModelSelector.load(self.models/"general.json")
        with mock.patch.object(model,"predict",return_value=np.asarray([.3,.1,.2,.0])):
            selected=model.select_topk(16,4096,4096,rows,top_k=4,diversify=True)
        self.assertEqual([r["candidate_id"] for r in selected],[3,1,2,0])

    def test_dedup_only_collapses_persistent_scale_policy(self):
        rows=[]
        for scale,us in ((0,2.0),(1,1.0),(2,3.0)):
            rows.append({"M":128,"N":5120,"K":4096,"median_us":us,
                         "config":f"native_sm90_fused_tune_128x128x128_pipeline5_cluster4_pingpong_raster_ascale{scale}_out2"})
        for mb,mw,us in ((16,8,4.0),(16,16,5.0),(24,8,6.0)):
            rows.append({"M":8,"N":5120,"K":4096,"median_us":us,
                         "config":f"warp_mma_{mb} 16 {mw} 8 0 0 1 1 1 128"})
        result=selector.deduplicate_training_rows(rows)
        self.assertEqual(len(result),4)
        p=[r for r in result if "pingpong" in r["config"]]
        w=[r for r in result if r["config"].startswith("warp_mma_")]
        self.assertEqual(len(p),1);self.assertEqual(p[0]["median_us"],1.0)
        self.assertEqual(len(w),3)

    def test_unseen_shapes_generation_layer1_and_layer3(self):
        model=selector.ModelSelector.load(self.models/"general.json")
        for shape in SHAPES:
            m,n,k=shape; candidates=autotune.generate_candidates(m,n,k)
            self.assertTrue(candidates,shape)
            for c in candidates:
                self.assertLessEqual(getattr(c,"stages",1),k//getattr(c,"tile_k",128),repr(c))
            rows=[selector._config_row(shape,c) for c in candidates]
            mask=selector.layer1_mask(rows)
            self.assertTrue(mask.any(),shape)
            selected=model.select_topk(m,n,k,candidates,top_k=4)
            self.assertGreaterEqual(len(selected),1,shape)
            self.assertLessEqual(len(selected),4,shape)
            if m>=1024 and len(selected)>=4:
                buckets=[tuple(selector._config_row(shape,c)[key] for key in ("family_id","tile_m","tile_n","cluster_m","is_raster","output_stages")) for c in selected]
                self.assertEqual(len(buckets),len(set(buckets)),shape)

    def test_persistent_space_mapping_and_midrange_router(self):
        for shape in SHAPES:
            for c in autotune.generate_candidates(*shape):
                if tune.family(c)=="persistent_wgmma":
                    self.assertIn(c.persistent,(1,2))
                    self.assertEqual(c.a_scale_policy,0)

        p2=selector._config_row((512,4096,4096),tune.Config(128,128,128,4,1,0,2,0,2,8))
        self.assertEqual((p2["is_raster"],p2["full_b_mcast"]),(1,1))
        p1=selector._config_row((512,4096,4096),tune.Config(128,128,128,4,1,0,1,0,2,4))
        self.assertEqual((p1["is_raster"],p1["full_b_mcast"]),(0,0))
        p3=selector._config_row((512,4096,4096),tune.Config(128,128,128,4,1,0,3,0,2,8))
        p4=selector._config_row((512,4096,4096),tune.Config(128,128,128,4,1,0,4,0,2,4))
        self.assertEqual((p3["is_raster"],p3["full_b_mcast"]),(0,1))
        self.assertEqual((p4["is_raster"],p4["full_b_mcast"]),(0,0))

        rows=[]
        for tm,tn,st,cm in ((64,128,6,4),(128,128,4,4),(128,128,3,4),(128,128,4,16)):
            rows.append(dict(M=512,family_id=3,is_persistent=1,tile_m=tm,tile_n=tn,tile_k=128,
                             stages=st,cluster_m=cm,is_raster=0,is_warp_mma=0,is_transpose=0,
                             full_b_mcast=0,tma_store=1,m_group=0,output_stages=2,k_slice=1,k_split=1))
        rows.append(dict(M=512,family_id=2,is_persistent=0,tile_m=128,tile_n=128,tile_k=128,
                         stages=4,cluster_m=1,is_raster=0,is_warp_mma=0,is_transpose=0,
                         full_b_mcast=0,tma_store=1,m_group=0,output_stages=2,k_slice=1,k_split=1))
        keep=selector.layer1_mask(rows)
        self.assertEqual(keep.tolist(),[True,True,False,False,True])

        candidates=autotune.generate_candidates(512,4096,4096)
        model=selector.ModelSelector.load(self.models/"general.json")
        with mock.patch.object(model,"predict",side_effect=lambda rows: np.zeros(len(rows))):
            selected=model.select_topk(512,4096,4096,candidates,top_k=4)
        buckets=[tuple(selector._config_row((512,4096,4096),c)[key] for key in
                       ("family_id","tile_m","tile_n","cluster_m","is_raster","output_stages")) for c in selected]
        self.assertEqual(len(buckets),4)
        self.assertEqual(len(buckets),len(set(buckets)))

    def test_dry_run_zero_shot_topk_and_thermal(self):
        script=Path(autotune.__file__)
        for args in (("--zero-shot",), ("--top-k","4"), ("--top-k","4","--thermal-aware")):
            model=self.models/("thermal.json" if "--thermal-aware" in args else "general.json")
            p=subprocess.run([sys.executable,str(script),"--shape","8","8192","4096","--model",str(model),"--dry-run",*args],
                             text=True,capture_output=True,check=False)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertIn("selected=",p.stdout)

        with tempfile.TemporaryDirectory() as td:
            shapes=Path(td)/"shapes.txt"
            shapes.write_text("# comment\n8, 8192,4096 # inline\n16 3072 4096\n")
            p=subprocess.run([sys.executable,str(script),"--shapes-file",str(shapes),"--model",str(self.models/"general.json"),"--dry-run"],
                text=True,capture_output=True,check=False)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertIn("M=8 N=8192 K=4096",p.stdout)
            self.assertIn("M=16 N=3072 K=4096",p.stdout)

    def test_numpy_inference_with_sklearn_import_blocked(self):
        model=self.models/"general.json"
        code="""import builtins,sys\nreal=builtins.__import__\ndef blocked(name,*a,**k):\n if name=='sklearn' or name.startswith('sklearn.'): raise AssertionError('sklearn imported')\n return real(name,*a,**k)\nbuiltins.__import__=blocked\nfrom experiments.h100_w8a8.model_selector import ModelSelector\ns=ModelSelector.load(sys.argv[1])\nassert len(s.predict([{'M':8,'N':8192,'K':4096,'family_id':0,'is_warp_mma':1,'is_transpose':0,'is_persistent':0,'tile_m':16,'tile_n':16,'tile_k':128,'stages':2,'cluster_m':1,'is_raster':0,'full_b_mcast':0,'tma_store':0,'m_group':0,'output_stages':1,'k_slice':1,'k_split':1}]))==1\n"""
        p=subprocess.run([sys.executable,"-c",code,str(model)],cwd=ROOT,text=True,capture_output=True)
        self.assertEqual(p.returncode,0,p.stderr)

    def test_live_mode_builds_only_selected_candidates_and_pairs_stable_winner(self):
        shape=(8,8192,4096)
        selected=[tune.Config(64,64),tune.Config(64,128)]
        events=[]; build_plans=[]; run_commands=[]
        with tempfile.TemporaryDirectory(prefix="model-autotune-live-") as td:
            tmp=Path(td); source=tmp/"source";source.mkdir();(source/"CMakeLists.txt").touch()
            out=tmp/"results"; vllm=tmp/"cutlass.so";vllm.touch()
            def build_stage(plan,phase,library,work,consumer_groups):
                events.append("build_stage");build_plans.append(plan)
                modes={s:[c.mode for c in configs] for s,configs in plan.items()}
                plan_path=work/f"{phase}.json"
                plan_path.write_text(json.dumps({",".join(map(str,s)):values for s,values in modes.items()}))
                return ({c.mode:c for cs in plan.values() for c in cs},modes,plan_path,None)
            def run(cmd,check=False):
                run_commands.append(cmd)
                if "cmake" in cmd[0]:
                    events.append("cmake")
                if "bench_full_ab.py" in str(cmd):
                    raw=Path(cmd[cmd.index("--output")+1])
                    modes=json.loads(Path(cmd[cmd.index("--candidate-plan")+1]).read_text())["8,8192,4096"]
                    with raw.open("w",newline="") as f:
                        w=csv.writer(f);w.writerow(("M","N","K","round","backend","route","config","workspace_bytes","us","tflops"))
                        times={m:(1.0,9.0,1.0) if i==0 else (2.0,2.0,2.0) for i,m in enumerate(modes)}
                        for rnd in range(1,4):
                            for m in modes:w.writerow((*shape,rnd,f"candidate_{m}","test","cfg",0,times[m][rnd-1],1))
                            w.writerow((*shape,rnd,"vllm","vllm","cutlass",0,10+rnd,1))
                return mock.Mock(returncode=0)
            fake_selector=mock.Mock()
            fake_selector.select_topk.return_value=selected
            err=io.StringIO()
            with mock.patch.object(autotune,"HERE",source), \
                 mock.patch.object(autotune,"ModelSelector") as selector_cls, \
                 mock.patch.object(autotune,"generate_candidates",return_value=selected), \
                 mock.patch.object(autotune.tune,"build_stage",side_effect=build_stage), \
                 mock.patch.object(autotune.tune.warp_toolkit,"gen_reduce_func"), \
                 mock.patch.object(autotune.subprocess,"run",side_effect=run), \
                 mock.patch.object(autotune.shutil,"which",return_value="/fake/nvcc"), \
                 mock.patch.dict(os.environ,{"MYGEMM_CUTLASS_ROOT":str(tmp)}), \
                 contextlib.redirect_stderr(err):
                selector_cls.load.return_value=fake_selector
                status=autotune.main(["--shape",*map(str,shape),"--model",str(tmp/"model.json"),
                    "--top-k","2","--rounds","3","--iterations","1","--vllm-op",str(vllm),
                    "--output-dir",str(out)])
            self.assertEqual(status,0,err.getvalue())
            self.assertEqual(len(build_plans),1)
            self.assertEqual(build_plans[0],{shape:selected})
            self.assertEqual(events,["cmake","build_stage"])
            self.assertEqual(sum("bench_full_ab.py" in str(c) for c in run_commands),1)
            with (out/"best_config.csv").open(newline="") as f: winner=next(csv.DictReader(f))
            self.assertEqual(int(winner["mode"]),selected[0].mode)
            with (out/"paired_vs_cutlass.csv").open(newline="") as f: pairs=list(csv.DictReader(f))
            self.assertEqual([int(r["candidate_mode"]) for r in pairs],[selected[0].mode]*3)
            self.assertEqual([float(r["candidate_us"]) for r in pairs],[1.0,9.0,1.0])
            self.assertEqual([float(r["cutlass_us"]) for r in pairs],[11.0,12.0,13.0])

    def test_cli_rejects_invalid_shape_topk_and_empty_candidates(self):
        cases=(("--shape","0","8192","4096","--dry-run"),
               ("--shape","8","8192","4096","--top-k","0","--dry-run"))
        for args in cases:
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                autotune.main([*args,"--model",str(self.models/"general.json")])
        with mock.patch.object(autotune,"ModelSelector") as selector_cls, \
             mock.patch.object(autotune,"generate_candidates",return_value=[tune.Config(64,64)]), \
             contextlib.redirect_stderr(io.StringIO()):
            selector_cls.load.return_value.select_topk.return_value=[]
            with self.assertRaises(SystemExit):
                autotune.main(["--shape","8","8192","4096","--model",str(self.models/"general.json"),"--dry-run"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
