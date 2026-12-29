"""Reproducible, local-only public4 evaluation of the six completed 80-epoch runs.

Run from repository root:
    py -3.10 -B -S tools/venv_py_boot.py -m src.eval_all --device 0

One common square letterbox, decoded-prediction NMS, IoU matching, AP and
fixed operating confidence are used for native YOLOv8 and legacy YOLOv5 v7.
The validation decision is written and frozen before any test inference.
No training, weights rewriting, data cache writing or external download.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("recyclable", "hazardous", "kitchen", "other")
GROUPS = {
    "E0": ("YOLOv8n baseline", "runs/detect/runs/train/E0_yolov8n", "v8"),
    "C1": ("YOLOv5s v7.0", "runs/train/C1_yolov5s", "v5"),
    "E1": ("YOLOv8n + Ghost", "runs/train/E1_ghost", "v8"),
    "E2": ("YOLOv8n + CBAM", "runs/train/E2_cbam", "v8"),
    "E3": ("YOLOv8n + WIoU", "runs/train/E3_wiou", "v8"),
    "E4": ("YOLOv8n + Ghost + CBAM", "runs/train/E4_ghost_cbam", "v8"),
}
EXPECTED = {"train": (2233, [1069,545,569,468]), "val": (369,[352,167,175,142]),
            "test": (137,[184,85,90,73])}
MANIFEST_SHA = "41b2f50eeeeb325021a6931018c85b1d493f5de811cd8f56255ce7d2c26e2c85"
DATA_YAML_SHA = "e84e9618bb6f5cbf1ed87b53bd7f42d8910e4937ad8fc965185261659fc3cae1"
SIZE, AP_CONF, OP_CONF, NMS_IOU, MAX_DET = 640, .001, .25, .70, 300
WARMUP, SPEED_FRAMES = 50, 300
# Engineering trade-off specified before evaluation; this is NOT a
# statistically established equivalence margin. C1 is an external comparator.
SELECTION_RULE = {
    "candidate_ids": ["E0","E1","E2","E3","E4"],
    "primary_gate": "within 0.005 absolute (0.5 percentage points) of maximum validation mAP50-95",
    "ranking_within_gate": "higher validation mAP50; then higher mAP50-95; then fewer parameters; then lower median latency",
    "justification": "retain near-best localisation while prioritising reliable detection in the campus application",
    "test_policy": "all models reported on held-out test only after candidate and all checkpoint digests are frozen; never re-rank from test",
}

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(1024*1024):
            h.update(b)
    return h.hexdigest()

def dump(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)

def table_csv(path, rows):
    if not rows:
        raise ValueError("empty result table")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def get_inputs(root):
    manifest = root/"datasets/manifests/public4_split_manifest.csv"
    data_yaml = root/"configs/data.yaml"
    assert sha(manifest) == MANIFEST_SHA, "frozen public4 manifest changed"
    assert sha(data_yaml) == DATA_YAML_SHA, "frozen data.yaml changed"
    with manifest.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2739
    splits = defaultdict(list)
    ids, hashes, groups = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in rows:
        split = row["split"]
        assert split in EXPECTED and row["source"] == "public4"
        assert row["source_label_origin"] == "public_gt" and row["review_status"] == "confirmed"
        name = Path(row["image_path"]).name
        assert name.startswith("public4_")
        r = dict(row, file_name=name)
        splits[split].append(r)
        ids[split].add(row["image_id"])
        hashes[split].add(row["sha256"])
        groups[split].add(row["group_id"])
    for split, (count, box_counts) in EXPECTED.items():
        assert len(splits[split]) == len(ids[split]) == len(hashes[split]) == count
        assert sum(int(r["n_boxes"]) for r in splits[split]) == sum(box_counts)
        splits[split].sort(key=lambda r:r["file_name"])
        actual_imgs = {x.name for x in (root/"datasets/yolo/images"/split).iterdir() if x.is_file()}
        actual_labs = {x.name for x in (root/"datasets/yolo/labels"/split).iterdir() if x.is_file() and x.suffix.lower()==".txt"}
        assert actual_imgs == {r["file_name"] for r in splits[split]}, f"image list mismatch: {split}"
        assert actual_labs == {Path(r["file_name"]).with_suffix(".txt").name for r in splits[split]}, f"label list mismatch: {split}"
    for a,b in (("train","val"),("train","test"),("val","test")):
        assert not (ids[a]&ids[b] or hashes[a]&hashes[b] or groups[a]&groups[b]), "split leakage by exact ID/hash/group"
    # Do not eval/read test labels during model selection. Counts above are
    # pre-existing manifest metadata, not held-out performance.
    return splits, {"manifest_sha256":sha(manifest),"data_yaml_sha256":sha(data_yaml),
                    "source":"public4, public ground truth only",
                    "manifest_images":{k:len(v) for k,v in splits.items()},
                    "exact_id_hash_group_sets_disjoint":True}

def data_for_split(root, split, rows, np):
    data, counts = [], Counter()
    digest = hashlib.sha256()
    for row in rows:
        image = root/"datasets/yolo/images"/split/row["file_name"]
        label = root/"datasets/yolo/labels"/split/Path(row["file_name"]).with_suffix(".txt").name
        ih, lh = sha(image), sha(label)
        assert ih == row["sha256"], f"export image hash mismatch {split}/{image.name}"
        labels=[]
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip(): continue
            c,x,y,w,h = map(float,line.split())
            assert c == int(c) and 0 <= c < 4 and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
            assert x-w/2>=-1e-4 and y-h/2>=-1e-4 and x+w/2<=1.0001 and y+h/2<=1.0001
            labels.append([c,x,y,w,h])
            counts[int(c)]+=1
        assert len(labels)==int(row["n_boxes"]), f"label count mismatch {image.name}"
        digest.update((image.name+"|"+ih+"|"+lh+"\n").encode("utf-8"))
        data.append((image,np.asarray(labels,dtype=np.float32).reshape(-1,5)))
    want_count,want_boxes=EXPECTED[split]
    assert len(data)==want_count and [counts[i] for i in range(4)]==want_boxes
    return data,{"images":len(data),"boxes":sum(counts.values()),"per_class_boxes":[counts[i] for i in range(4)],
                 "image_label_content_sha256":digest.hexdigest()}

def legacy_import_shims():
    """Headless compatibility for the same v5 v7 code used during training.

    Only optional notebook/progress display imports are shimmed if absent.
    They do not implement any inference, decoding, NMS or metrics.
    """
    import importlib.util
    import importlib.machinery
    import types
    import numpy as np
    for name,kind in (("int",int),("float",float),("bool",bool)):
        if name not in np.__dict__:
            setattr(np,name,kind)
    if "IPython" not in sys.modules and importlib.util.find_spec("IPython") is None:
        ip=types.ModuleType("IPython")
        display=types.ModuleType("IPython.display")
        ip.__spec__=importlib.machinery.ModuleSpec("IPython",loader=None)
        display.__spec__=importlib.machinery.ModuleSpec("IPython.display",loader=None)
        def notebook_only(*args,**kwargs):
            raise RuntimeError("Notebook display not supported in headless evaluation")
        display.display=display.clear_output=notebook_only
        ip.display=display; ip.version_info=(8,25,0); ip.get_ipython=lambda:None
        sys.modules["IPython"]=ip; sys.modules["IPython.display"]=display
    if "tqdm" not in sys.modules and importlib.util.find_spec("tqdm") is None:
        tm=types.ModuleType("tqdm")
        tm.__spec__=importlib.machinery.ModuleSpec("tqdm",loader=None)
        def unused_progress(*args,**kwargs):
            raise RuntimeError("Legacy progress helper is not part of the evaluator")
        tm.tqdm=unused_progress
        sys.modules["tqdm"]=tm


def load_checkpoint(root, id, torch):
    name,folder,family=GROUPS[id]
    run=root/folder
    path=run/"weights/best.pt"
    assert path.is_file() and path.stat().st_size>0
    with (run/"results.csv").open(encoding="utf-8-sig",newline="") as f:
        assert len(list(csv.DictReader(f)))==80, f"{id} not exactly 80 saved epochs"
    if family=="v8":
        import src.modules  # local CBAM registered for genuine checkpoint reload
        from ultralytics import YOLO
        model=YOLO(str(path),task="detect").model
    else:
        # Authored training checkpoint: legacy native v7.0 code, not a
        # converted YOLOv5u model. Existing path only; no third-party fetch.
        repo=root/".cache/yolov5"
        assert (repo/"models/experimental.py").is_file()
        if str(repo) not in sys.path: sys.path.insert(0,str(repo))
        legacy_import_shims()
        from models.experimental import attempt_load
        model=attempt_load(str(path),device=torch.device("cpu"),fuse=False)
    model=model.cpu().float().eval()
    names=model.names
    actual=tuple(names[i] for i in range(len(names))) if isinstance(names,dict) else tuple(names)
    assert actual==NAMES, f"{id} class mapping mismatch: {actual}"
    return model,family,path

def read_image(path,cv2,np):
    image=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None or not image.size:
        raise ValueError(f"unreadable frozen image: {path.name}")
    return image

def preprocess(image,device,cv2,np,torch):
    h,w=image.shape[:2]
    r=min(SIZE/h,SIZE/w)
    nw,nh=round(w*r),round(h*r)
    padded=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR) if (nw,nh)!=(w,h) else image
    px,py=(SIZE-nw)//2,(SIZE-nh)//2
    padded=cv2.copyMakeBorder(padded,py,SIZE-nh-py,px,SIZE-nw-px,cv2.BORDER_CONSTANT,value=(114,114,114))
    inp=np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1))
    x=torch.from_numpy(inp).unsqueeze(0).to(device).float().div_(255)
    return x,(w,h,nw/w,nh/h,px,py)

def inference(model,family,image,device,torch,cv2,np,nms):
    x,meta=preprocess(image,device,cv2,np,torch)
    with torch.inference_mode():
        raw=model(x)
        raw=raw[0] if isinstance(raw,(tuple,list)) else raw
        if family=="v5":
            # Native YOLOv5 decoded XYWH + objectness + 4 class probabilities.
            assert raw.ndim==3 and raw.shape[0]==1 and raw.shape[2]==9, tuple(raw.shape)
            raw=torch.cat((raw[:,:,:4],raw[:,:,4:5]*raw[:,:,5:]),dim=2).transpose(1,2).contiguous()
        else:
            # Native YOLOv8 decoded XYWH + 4 class scores.
            assert raw.ndim==3 and raw.shape[0]==1 and raw.shape[1]==8, tuple(raw.shape)
        pred=nms(raw,conf_thres=AP_CONF,iou_thres=NMS_IOU,agnostic=False,multi_label=True,
                 max_det=MAX_DET,nc=4,max_time_img=2.0,max_nms=30000)[0]
        w,h,sx,sy,px,py=meta
        # Evaluate all models in original image coordinates and clip padding.
        if len(pred):
            pred[:,[0,2]]=(pred[:,[0,2]]-px)/sx
            pred[:,[1,3]]=(pred[:,[1,3]]-py)/sy
            pred[:,[0,2]]=pred[:,[0,2]].clamp(0,w)
            pred[:,[1,3]]=pred[:,[1,3]].clamp(0,h)
        return pred.detach().cpu(),(w,h)

def matching(det,gt,gt_cls,torch,matcher,box_iou):
    if not len(det) or not len(gt):
        return torch.zeros((len(det),10),dtype=torch.bool)
    return matcher(det[:,5],gt_cls,box_iou(gt,det[:,:4]))

def evaluate(model,family,data,device,torch,cv2,np,nms,ap_per_class,matcher,box_iou,id,split):
    corrects,confs,pred_classes,gt_classes=[],[],[],[]
    op_tp=np.zeros(4,dtype=np.int64); op_fp=op_tp.copy(); support=op_tp.copy()
    for j,(path,labels) in enumerate(data,1):
        image=read_image(path,cv2,np)
        det,(w,h)=inference(model,family,image,device,torch,cv2,np,nms)
        t=torch.from_numpy(labels)
        cls=t[:,0]
        coords=t[:,1:]
        # labels are YOLO normalised XYWH in the unpadded image
        gt=torch.stack(((coords[:,0]-coords[:,2]/2)*w,(coords[:,1]-coords[:,3]/2)*h,
                        (coords[:,0]+coords[:,2]/2)*w,(coords[:,1]+coords[:,3]/2)*h),dim=1)
        gt[:,[0,2]]=gt[:,[0,2]].clamp(0,w)
        gt[:,[1,3]]=gt[:,[1,3]].clamp(0,h)
        good=matching(det,gt,cls,torch,matcher,box_iou)
        corrects.append(good.numpy())
        confs.append(det[:,4].numpy())
        pred_classes.append(det[:,5].numpy())
        gt_classes.append(cls.numpy())
        # Fixed deployment point: recompute matching after thresholding, so
        # an excluded low-score box cannot claim a ground-truth object.
        op=det[det[:,4]>=OP_CONF]
        is_tp=matching(op,gt,cls,torch,matcher,box_iou)[:,0].numpy()
        pc=op[:,5].numpy()
        for c in range(4):
            support[c]+=int((cls.numpy()==c).sum())
            op_tp[c]+=int(((pc==c)&is_tp).sum())
            op_fp[c]+=int(((pc==c)&~is_tp).sum())
        if j%75==0 or j==len(data):
            print(f"{now()} {split} {id}: {j}/{len(data)}",flush=True)
    tp=np.concatenate(corrects); conf=np.concatenate(confs)
    pred_cls=np.concatenate(pred_classes); target_cls=np.concatenate(gt_classes)
    _,_,p_best,r_best,f_best,ap,cls_ids,p_curve,r_curve,f_curve,x,prec_values=ap_per_class(
        tp,conf,pred_cls,target_cls,plot=False,names=dict(enumerate(NAMES)))
    from ultralytics.utils.metrics import smooth
    k=int(smooth(f_curve.mean(0),.1).argmax())
    assert set(cls_ids.tolist())==set(range(4))
    per_class=[]
    for c in range(4):
        i=int(np.where(cls_ids==c)[0][0])
        p=float(op_tp[c]/(op_tp[c]+op_fp[c])) if op_tp[c]+op_fp[c] else 0.
        r=float(op_tp[c]/support[c])
        per_class.append({"class_id":c,"class_name":NAMES[c],"gt":int(support[c]),
                          "tp_conf25":int(op_tp[c]),"fp_conf25":int(op_fp[c]),
                          "precision":p,"recall":r,"f1":2*p*r/(p+r) if p+r else 0.,
                          "map50":float(ap[i,0]),"map50_95":float(ap[i].mean()),
                          "curve_best_precision":float(p_best[i]),"curve_best_recall":float(r_best[i])})
    p=float(np.mean([r["precision"] for r in per_class])); r=float(np.mean([r["recall"] for r in per_class]))
    result={"id":id,"split":split,"images":len(data),"gt_boxes":int(support.sum()),
            "precision":p,"recall":r,"f1":2*p*r/(p+r) if p+r else 0.,
            "map50":float(ap[:,0].mean()),"map50_95":float(ap.mean()),
            "curve_best_precision":float(p_best.mean()),"curve_best_recall":float(r_best.mean()),
            "curve_best_f1":float(f_best.mean()),"curve_best_conf":float(x[k]),
            "per_class":per_class,"pr_recall":x.tolist(),
            "pr_precision":np.asarray(prec_values).mean(axis=0).tolist()}
    return result

def profile_model(model,torch,thop):
    params=sum(p.numel() for p in model.parameters())
    gflops=None; flops_note=""
    try:
        probe=deepcopy(model).cpu().float().eval()
        with torch.inference_mode():
            macs,_=thop.profile(probe,inputs=(torch.zeros(1,3,SIZE,SIZE),),verbose=False,report_missing=True)
        gflops=float(2*macs/1e9)
        del probe
    except Exception as exc:
        flops_note=f"THOP unavailable: {type(exc).__name__}: {exc}"
    return {"params":int(params),"gflops_thop_2xmac":gflops,"gflops_note":flops_note}

def measure_speed(model,family,data,device,torch,cv2,np,nms):
    assert len(data)>=SPEED_FRAMES
    def sync():
        if device.type=="cuda": torch.cuda.synchronize(device)
    for j in range(WARMUP):
        image=read_image(data[j][0],cv2,np)
        inference(model,family,image,device,torch,cv2,np,nms)
    ms=[]
    for path,_ in data[:SPEED_FRAMES]:
        image=read_image(path,cv2,np)  # exclude disk and JPEG decoding
        sync(); started=perf_counter()
        inference(model,family,image,device,torch,cv2,np,nms)
        sync(); ms.append((perf_counter()-started)*1000)
    mean=float(np.mean(ms))
    return {"warmup_frames":WARMUP,"measured_frames":len(ms),"mean_ms":mean,
            "median_ms":float(np.median(ms)),"p95_ms":float(np.quantile(ms,.95)),
            "fps":1000/mean,"latency_ms":ms}



def last_epoch_row(root,id):
    _,folder,family=GROUPS[id]
    with (root/folder/"results.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    last={k.strip():v.strip() for k,v in rows[-1].items()}
    key=lambda b: b if family=="v5" else b+"(B)"
    return {"id":id,"epochs":len(rows),"csv_last_epoch_index":int(float(last["epoch"])),
            "precision":float(last[key("metrics/precision")]),"recall":float(last[key("metrics/recall")]),
            "map50":float(last["metrics/mAP_0.5" if family=="v5" else "metrics/mAP50(B)"]),
            "map50_95":float(last["metrics/mAP_0.5:0.95" if family=="v5" else "metrics/mAP50-95(B)"])}

def protocol_info(root,out,device,torch,cv2,np,ultralytics,thop,audit):
    gpu_name=torch.cuda.get_device_name(device) if device.type=="cuda" else None
    versions={
        "python":platform.python_version(),"system":platform.system(),
        "torch":torch.__version__,"cuda_build":torch.version.cuda,"ultralytics":ultralytics.__version__,
        "opencv":cv2.__version__,"numpy":np.__version__,"thop":thop.__version__,
        "device":str(device),"gpu":gpu_name,
        "gpu_memory_gib":round(torch.cuda.get_device_properties(device).total_memory/2**30,3) if gpu_name else None,
        "legacy_yolov5_commit":subprocess.check_output(["git","-c",f"safe.directory={(root/'.cache/yolov5').as_posix()}",
                    "-C",str(root/".cache/yolov5"),"rev-parse","HEAD"],text=True).strip(),
    }
    weights={}
    for id,(name,folder,family) in GROUPS.items():
        path=root/folder/"weights/best.pt"
        assert path.is_file() and path.stat().st_size>0
        weights[id]={"name":name,"family":family,"repo_relative_path":f"{folder}/weights/best.pt",
                     "sha256":sha(path),"bytes":path.stat().st_size}
    return {"created_at":now(),"dataset":audit,"environment":versions,
        "eval_source_sha256":sha(Path(__file__)),
        "image_size":[SIZE,SIZE],"batch":1,"dtype":"float32, unfused PyTorch native",
        "letterbox":"square; bilinear; pad RGB/BGR 114; no auto-rect; original coordinate evaluation",
        "ap_candidate_conf":AP_CONF,"operating_conf":OP_CONF,"nms_iou":NMS_IOU,
        "nms_max_det":MAX_DET,"nms_max_candidates":30000,"nms_class_aware":True,"nms_multi_label":True,
        "ap_iou_thresholds":[round(.5+.05*i,2) for i in range(10)],
        "prf1":"macro class precision/recall at fixed confidence 0.25 and IoU=0.50; F1=2*macroP*macroR/(macroP+macroR)",
        "ap_method":"Ultralytics 8.3.253 common greedy IoU matching and ap_per_class (101 point integration)",
        "speed":"batch1, 50 warmup, 300 same val images in sorted order, FP32 unfused, wall latency incl letterbox/host transfer/model/NMS/clip/CPU boxes, excl file decode/disk/GUI",
        "flops":"THOP approximate 2xMACs at 640 square; custom functional operations may be missed",
        "model_selection":SELECTION_RULE,"checkpoints":weights,"train_last_rows":{id:last_epoch_row(root,id) for id in GROUPS},
    }

def flat_metrics(r,complexities):
    id=r["id"]; c=complexities[id]
    return {"model":id,"architecture":GROUPS[id][0],"split":r["split"],"images":r["images"],"gt_boxes":r["gt_boxes"],
            "precision_conf25":r["precision"],"recall_conf25":r["recall"],"f1_conf25":r["f1"],
            "mAP50":r["map50"],"mAP50_95":r["map50_95"],
            "params":c["params"],"GFLOPs_approx":c["gflops_thop_2xmac"],"val_latency_mean_ms":c["speed"]["mean_ms"],
            "val_latency_median_ms":c["speed"]["median_ms"],"val_latency_p95_ms":c["speed"]["p95_ms"],
            "val_FPS":c["speed"]["fps"]}

def figures(out,val,test,complexities,selection,np):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.22,"axes.axisbelow":True})
    ids=list(GROUPS); x=np.arange(len(ids))
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,results,title in ((axs[0,0],val,"Validation: model selection"),
                             (axs[0,1],test,"Held-out public test: report only")):
        w=.36
        a=ax.bar(x-w/2,[results[i]["map50"]*100 for i in ids],w,label="mAP50",color="#5089B7")
        b=ax.bar(x+w/2,[results[i]["map50_95"]*100 for i in ids],w,label="mAP50-95",color="#A4C7E1")
        ax.set_xticks(x,ids); ax.set_ylabel("AP (%)"); ax.set_xlim(-.6,len(ids)-.4); ax.set_ylim(0,100)
        ax.set_title(title); ax.legend(frameon=False)
        for bar in [*a,*b]: ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f"{bar.get_height():.1f}",ha="center",fontsize=8)
        pick=ids.index(selection["selected_id"])
        for rect in (a[pick],b[pick]): rect.set_edgecolor("#1E557B"); rect.set_linewidth(2)
    ax=axs[1,0]; p=[complexities[i]["params"]/1e6 for i in ids]
    ax.bar(x,p,color="#669DAD"); ax.set_xticks(x,ids); ax.set_ylabel("Parameters (M)"); ax.set_title("Exact checkpoint parameter count")
    for j,v in enumerate(p): ax.text(j,v+.08,f"{v:.2f}",ha="center",fontsize=8)
    ax=axs[1,1]; fps=[complexities[i]["speed"]["fps"] for i in ids]
    ax.bar(x,fps,color="#90AFA9"); ax.set_xticks(x,ids); ax.set_ylabel("Frames/s"); ax.set_title("Same-device FP32 pipeline throughput")
    for j,v in enumerate(fps): ax.text(j,v+max(fps)*.012,f"{v:.1f}",ha="center",fontsize=8)
    fig.suptitle(f"Public4 | candidate frozen from validation: {selection['selected_id']}",fontsize=15)
    fig.tight_layout(rect=(0,0,1,.96)); fig.savefig(out/"public4_comparison.png",dpi=180); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    colors=plt.get_cmap("tab10")
    for ax,results,title in ((axs[0],val,"Validation PR (mAP50)"),(axs[1],test,"Held-out test PR (mAP50)")):
        for j,id in enumerate(ids):
            v=results[id]
            ax.plot(v["pr_recall"],v["pr_precision"],color=colors(j),
                    label=f"{id}: {v['map50']:.3f}",lw=2.3 if id==selection["selected_id"] else 1.3)
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel="Recall",ylabel="Precision",title=title)
        ax.legend(frameon=False,fontsize=8,loc="lower left")
    fig.tight_layout(); fig.savefig(out/"public4_pr_curves.png",dpi=180); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.6))
    for ax,results,title in ((axs[0],val,"Validation AP50 by class"),(axs[1],test,"Test AP50 by class")):
        values=np.array([[v["map50"]*100 for v in results[i]["per_class"]] for i in ids])
        im=ax.imshow(values,aspect="auto",vmin=0,vmax=100,cmap="Blues")
        ax.set_xticks(range(4),NAMES,rotation=22,ha="right"); ax.set_yticks(range(6),ids); ax.set_title(title); ax.grid(False)
        for ri in range(6):
            for ci in range(4):
                ax.text(ci,ri,f"{values[ri,ci]:.1f}",ha="center",va="center",color="white" if values[ri,ci]>63 else "#15283e")
    fig.subplots_adjust(right=.88,bottom=.2,wspace=.3)
    cax=fig.add_axes([.90,.19,.016,.66]); fig.colorbar(im,cax=cax,label="AP50 (%)")
    fig.savefig(out/"public4_class_ap50.png",dpi=180,bbox_inches="tight"); plt.close(fig)

def report(out,proto,val,test,complexities,selection,audit):
    lines=[
        "# Public4 统一评估报告（80 epoch，冻结公开数据）","",
        f"完成时间：{now()}","",
        "## 1. 评价协议与数据","",
        "- 真实 best.pt：E0、C1、E1、E2、E3、E4，六组均有完整80轮训练记录；本次只重新推理评价，不训练。",
        "- 数据：公开 ground truth 训练2233张/2651框，验证369张/836框，独立测试137张/432框；所有验证、测试文件哈希及清单匹配；无同ID、SHA256或group_id跨集合重叠。校园待人工确认照片不包含在其中。",
        "- 六组使用相同 640×640 方形 letterbox，batch=1，PyTorch FP32 未融合模型。置信度候选下限 0.001；class-aware NMS IoU=0.70、multi-label、max_det=300。YOLOv5s 原生 v7.0 输出 objectness×类别概率，与 YOLOv8 的已解码类分数统一输入同一个 NMS 和 AP 评价。",
        "- P/R 是固定 conf=0.25、IoU=0.50 的四类宏平均；F1=2PR/(P+R)；mAP50/mAP50-95 是同一 Ultralytics AP 计算，后者平均10个 IoU=.50:.05:.95。最终测试从不重新寻找最佳阈值。",
        "- 参数数为真实未融合 checkpoint 的全部参数；GFLOPs 是 THOP 的 2×MACs 近似值，功能式自定义操作可能未计入。速度是同一设备、batch=1、50帧预热、同一验证集前300张按文件名排序；计时含 letterbox、传输、推理、NMS、坐标还原与CPU结果，不含图片解码/磁盘/GUI。不是部署端实际FPS。",
        f"- 环境：Python {proto['environment']['python']} / PyTorch {proto['environment']['torch']} / CUDA {proto['environment']['cuda_build']} / Ultralytics {proto['environment']['ultralytics']} / {proto['environment']['gpu'] or proto['environment']['device']}。",
        "- 实验限制：各YOLOv8组真实训练 args 为 pretrained=false；C1 采用 YOLOv5s 预训练及 SGD，其模型和训练方法与YOLOv8不同。E2 为断点续训。当前数据未包括独立校园复杂场景，不能将公开集指标声称为校园准确率。以下结果不代表对不同设备或硬件的保证。","",
        "## 2. 验证集与冻结模型选择（仅使用验证结果）","",
        "|模型|P (%)|R (%)|F1 (%)|mAP50 (%)|mAP50-95 (%)|Params (M)|GFLOPs ≈|FPS|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def fmt(r,c):
        gf=c["gflops_thop_2xmac"]
        gf_s=f"{gf:.2f}" if gf is not None else "N/A"
        return f"|{r['id']}|{r['precision']*100:.2f}|{r['recall']*100:.2f}|{r['f1']*100:.2f}|{r['map50']*100:.2f}|{r['map50_95']*100:.2f}|{c['params']/1e6:.3f}|{gf_s}|{c['speed']['fps']:.1f}|"
    for id in GROUPS: lines.append(fmt(val[id],complexities[id]))
    candidate=selection["selected_id"]
    lines += ["",
              "选型规则（评估前已写入 protocol.json）：以 E0–E4 最高验证 mAP50-95 为门槛，差距≤0.5个百分点的组进入候选，再按 mAP50、mAP50-95、参数数与中位延迟排序；C1 仅为对照。0.5个百分点是工程容忍值，并非统计学等效性证明。",
              f"冻结时间：{selection['locked_at']}；候选集合 {', '.join(selection['eligible_ids'])}；选定 **{candidate}（{GROUPS[candidate][0]}）**。选型锁文件记录了全部权重 SHA256 和验证指标。",
              "E5（CBAM+WIoU）按计划视单模块增益决定，此次未训练；最终应用E6别名尚未写入，不得冒称拥有新的E6训练。","",
              "## 3. 独立测试集（冻结后统一报告，不用于选型）","",
              "|模型|P (%)|R (%)|F1 (%)|mAP50 (%)|mAP50-95 (%)|Params (M)|GFLOPs ≈|验证测速FPS|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for id in GROUPS: lines.append(fmt(test[id],complexities[id]))
    lines+=["","## 4. 分类别测试指标（完整两份 split 见 per_class.csv）","",
             "|模型|类别|GT|P (%)|R (%)|mAP50 (%)|mAP50-95 (%)|","|---|---|---:|---:|---:|---:|---:|"]
    for id in GROUPS:
        for r in test[id]["per_class"]:
            lines.append(f"|{id}|{r['class_name']}|{r['gt']}|{r['precision']*100:.2f}|{r['recall']*100:.2f}|{r['map50']*100:.2f}|{r['map50_95']*100:.2f}|")
    lines+=["","## 5. 可复现与局限","",
            "- 执行：在仓库根目录，已安装原 .venv 与 .cache/yolov5 原生 v7.0（见协议提交号），运行 py -3.10 -B -S tools/venv_py_boot.py -m src.eval_all --device 0。需本地冻结数据、原训练目录与 best.pt 权重。",
            "- protocol.json 记录版本、模型权重 SHA256、评价参数和第80轮原始验证CSV指标；selection_lock.json 明确先验证选择再测试；data_audit.json 核验验证/测试内容哈希；summary.csv、per_class.csv、complexity.csv 为可公开汇总。原始逐模型曲线/计时保存在本地评估目录。",
            "- 第80轮训练CSV、最佳权重统一验证与独立测试是不同口径，不应混用。测试集仍未用于任何训练或调参。",
            "- 单次实验种子不能给出统计显著性结论；公开测试137张的结论需后续校园独立场景验证。"]
    (out/"public4_evaluation_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="0",help="CUDA ordinal or cpu; no training")
    parser.add_argument("--output",type=Path,default=None,help="Fresh result folder; defaults to runs/eval/public4_<timestamp>")
    args=parser.parse_args(argv)
    root=ROOT
    out=(args.output or root/"runs/eval"/("public4_"+datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    out.mkdir(parents=True,exist_ok=True)
    status_file=out/"status.json"
    if status_file.exists() or (out/"protocol.json").exists():
        raise SystemExit("Refusing to overwrite previous evaluation evidence; select a fresh --output")
    os.environ["YOLO_CONFIG_DIR"]=str(out/"ultralytics")
    os.environ["YOLOV5_CONFIG_DIR"]=str(out/"yolov5_config")
    os.environ["MPLCONFIGDIR"]=str(out/"mpl")
    os.environ["YOLOv5_AUTOINSTALL"]="false"
    os.environ["YOLO_AUTOINSTALL"]="false"
    os.environ["WANDB_DISABLED"]="true"
    os.environ["YOLO_OFFLINE"]="true"
    os.environ["OMP_NUM_THREADS"]="2"
    status={"pid":os.getpid(),"started_at":now(),"phase":"preflight","validation_completed":[],"test_completed":[]}
    def update(**fields):
        status.update(fields,updated_at=now())
        dump(status_file,status)
    update()
    try:
        import torch, cv2, numpy as np, ultralytics, thop
        from ultralytics.utils.nms import non_max_suppression
        from ultralytics.utils.metrics import ap_per_class,box_iou
        from ultralytics.engine.validator import BaseValidator
        torch.set_num_threads(2); cv2.setNumThreads(1)
        device=torch.device("cpu" if args.device.lower()=="cpu" else f"cuda:{int(args.device)}")
        if device.type=="cuda":
            assert torch.cuda.is_available(), "Requested CUDA is not available"
            torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        matcher_state=SimpleNamespace(iouv=torch.linspace(.50,.95,10))
        matcher=lambda pred,gt,iou: BaseValidator.match_predictions(matcher_state,pred,gt,iou)
        splits,audit=get_inputs(root)
        proto=protocol_info(root,out,device,torch,cv2,np,ultralytics,thop,audit)
        dump(out/"protocol.json",proto)
        valdata,val_audit=data_for_split(root,"val",splits["val"],np)
        audit["val"]=val_audit; dump(out/"data_audit.json",audit)
        val,test,complexities={},{},{}
        for id in GROUPS:
            update(phase="validation",model=id)
            model,family,path=load_checkpoint(root,id,torch)
            assert sha(path)==proto["checkpoints"][id]["sha256"]
            c=profile_model(model,torch,thop)
            c["weight_bytes"]=path.stat().st_size
            model=model.to(device)
            val[id]=evaluate(model,family,valdata,device,torch,cv2,np,non_max_suppression,ap_per_class,matcher,box_iou,id,"val")
            update(phase="validation_speed",model=id)
            c["speed"]=measure_speed(model,family,valdata,device,torch,cv2,np,non_max_suppression)
            complexities[id]=c
            dump(out/f"val_{id}.json",val[id]); dump(out/f"complexity_{id}.json",c)
            status["validation_completed"].append(id)
            update(phase="validation",model=id)
            print(f"{now()} val {id} mAP50={val[id]['map50']:.6f} mAP50-95={val[id]['map50_95']:.6f}, params={c['params']}, FPS={c['speed']['fps']:.2f}",flush=True)
            del model; gc.collect()
            if device.type=="cuda": torch.cuda.empty_cache()
        candidates=SELECTION_RULE["candidate_ids"]
        best=max(val[id]["map50_95"] for id in candidates)
        eligible=[id for id in candidates if best-val[id]["map50_95"]<=.005+1e-12]
        selected=min(eligible,key=lambda id:(-val[id]["map50"],-val[id]["map50_95"],
                         complexities[id]["params"],complexities[id]["speed"]["median_ms"],id))
        selection={"locked_at":now(),"selected_id":selected,"eligible_ids":eligible,
                    "rule":SELECTION_RULE,"max_val_map50_95":best,
                    "weights_sha256":{id:proto["checkpoints"][id]["sha256"] for id in GROUPS},
                    "val_metrics":{id:{k:val[id][k] for k in ("precision","recall","f1","map50","map50_95")} for id in GROUPS},
                    "test_inference_started":False}
        dump(out/"selection_lock.json",selection)
        update(phase="selection_locked",selected_id=selected)
        print(f"{now()} SELECTION LOCKED: {selected}, eligible={eligible}",flush=True)
        assert sha(root/"datasets/manifests/public4_split_manifest.csv")==MANIFEST_SHA
        testdata,test_audit=data_for_split(root,"test",splits["test"],np)
        audit["test"]=test_audit; dump(out/"data_audit.json",audit)
        for id in GROUPS:
            update(phase="test",model=id)
            model,family,path=load_checkpoint(root,id,torch)
            assert sha(path)==selection["weights_sha256"][id]
            model=model.to(device)
            test[id]=evaluate(model,family,testdata,device,torch,cv2,np,non_max_suppression,ap_per_class,matcher,box_iou,id,"test")
            for key in tuple(test[id]):
                if key.startswith("curve_best_"): del test[id][key]
            for c in test[id]["per_class"]:
                for key in tuple(c):
                    if key.startswith("curve_best_"): del c[key]
            dump(out/f"test_{id}.json",test[id])
            status["test_completed"].append(id)
            update(phase="test",model=id)
            print(f"{now()} test {id} mAP50={test[id]['map50']:.6f} mAP50-95={test[id]['map50_95']:.6f}",flush=True)
            del model; gc.collect()
            if device.type=="cuda": torch.cuda.empty_cache()
        update(phase="reporting",model=None)
        rows=[flat_metrics(rs[id],complexities) for rs in (val,test) for id in GROUPS]
        class_rows=[]
        for rs in (val,test):
            for id in GROUPS:
                for c in rs[id]["per_class"]:
                    class_rows.append({"model":id,"split":rs[id]["split"],
                       **{key:value for key,value in c.items() if not key.startswith("curve_best_")}})
        table_csv(out/"summary.csv",rows);table_csv(out/"per_class.csv",class_rows)
        table_csv(out/"complexity.csv",[
            {"model":id,"params":complexities[id]["params"],"GFLOPs_approx":complexities[id]["gflops_thop_2xmac"],
             "weight_bytes":complexities[id]["weight_bytes"],**{k:v for k,v in complexities[id]["speed"].items() if k!="latency_ms"}}
            for id in GROUPS])
        table_csv(out/"training_last_epoch.csv",list(proto["train_last_rows"].values()))
        figures(out,val,test,complexities,selection,np)
        report(out,proto,val,test,complexities,selection,audit)
        for id,weight in proto["checkpoints"].items():
            assert sha(root/weight["repo_relative_path"])==weight["sha256"]
        update(phase="completed",completed_at=now(),model=None,selected_id=selected)
        print("EVALUATION_COMPLETE",str(out),flush=True)
    except BaseException as exc:
        update(phase="failed",error=f"{type(exc).__name__}: {exc}")
        raise

if __name__=="__main__":
    main()

