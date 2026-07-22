"""Paper 2 results figure: SandBoilNet-style qualitative overlay grid.

Rows = held-out real test images; columns = Input | GT | <model overlays>.
Each model cell overlays the prediction as TP (green) / FP (red) / FN (blue)
and titles the cell with that image's IoU.

Reads the stacking outputs in outputs/stack_real (and, once present,
meta.npy) so the columns auto-grow: any architecture with all 5 folds is
fold-averaged; when meta.npy exists, a final STACKED column is added.
Run any time -- it uses whatever folds are complete (labels partial ones).
"""
from __future__ import annotations
import glob, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT/"data/sandboil_data/test"
STACK = ROOT/"outputs/stack_real"
HERE = Path(__file__).parent
SZ = 512
PRETTY = {"Unet_tu-convnext_small_scse":"SandBoilNet","Segformer_mit_b2":"SegFormer",
          "FPN_tu-convnext_small":"FPN","UnetPlusPlus_efficientnet-b4":"U-Net++",
          "DeepLabV3Plus_efficientnet-b4":"DeepLabV3+"}

def load_test():
    imgs=sorted(glob.glob(str(TEST/"images/*")))
    X,G=[],[]
    for ip in imgs:
        stem=os.path.splitext(os.path.basename(ip))[0]
        mp=TEST/"masks"/f"{stem}.png"
        X.append(np.asarray(Image.open(ip).convert("RGB").resize((SZ,SZ)))/255.0)
        G.append((np.asarray(Image.open(mp).convert("L").resize((SZ,SZ)))>127).astype(np.uint8))
    return np.array(X), np.array(G)

def arch_pred():
    """arch -> (fold-avg prob [N,SZ,SZ], n_folds)."""
    out={}
    archs={}
    for p in glob.glob(str(STACK/"*/test_probs.npy")):
        if "_degenerate_bak" in p:          # skip retrain backup dirs
            continue
        name=os.path.basename(os.path.dirname(p))
        arch="_".join(name.split("_")[:-1])
        archs.setdefault(arch,[]).append(p)
    for arch,ps in archs.items():
        probs=np.mean([np.load(p) for p in sorted(ps)],axis=0)
        out[arch]=(probs,len(ps))
    return out

def iou(pred,gt):
    i=(pred&gt).sum(); u=(pred|gt).sum()
    return float(i)/float(u) if u else 1.0

def overlay(img,pred,gt,a=0.45):
    o=img.copy()
    tp=(pred==1)&(gt==1); fp=(pred==1)&(gt==0); fn=(pred==0)&(gt==1)
    for m,col in [(tp,(0.1,0.8,0.2)),(fp,(0.9,0.1,0.1)),(fn,(0.1,0.3,0.95))]:
        for c in range(3): o[...,c]=np.where(m,(1-a)*o[...,c]+a*col[c],o[...,c])
    return o

def main():
    X,G=load_test()
    preds=arch_pred()
    if not preds:
        print("no complete arch folds yet"); return
    # order columns: known arch order, then any extras
    order=[k for k in PRETTY if k in preds]+[k for k in preds if k not in PRETTY]
    # pick representative rows by the first model's IoU spread (best..worst)
    lead=order[0]; lp=preds[lead][0]>0.5
    ious=np.array([iou(lp[i],G[i]) for i in range(len(X))])
    idx=np.argsort(-ious)
    rows=[idx[0],idx[len(idx)//3],idx[2*len(idx)//3],idx[-1]]   # 4 rows: clean..fail
    ncol=2+len(order)
    fig,ax=plt.subplots(len(rows),ncol,figsize=(1.9*ncol,1.9*len(rows)),dpi=170)
    heads=["Input","Ground truth"]+[f"{PRETTY.get(a,a)}"+("" if preds[a][1]==5 else f" ({preds[a][1]}/5)") for a in order]
    ax[0,0].set_title("Input",fontsize=9,weight="bold")
    ax[0,1].set_title("Ground truth",fontsize=9,weight="bold")
    ROWTAGS=["clean","typical","hard","failure"]
    for r,i in enumerate(rows):
        ax[r,0].imshow(X[i]);
        ax[r,0].set_ylabel(ROWTAGS[r] if r<len(ROWTAGS) else "",fontsize=9,
                           weight="bold",color="#475569")
        g3=np.stack([G[i]]*3,-1)*np.array([0.1,0.3,0.95])+ (1-np.stack([G[i]]*3,-1))*X[i]
        ax[r,1].imshow(np.clip(0.55*X[i]+0.45*g3,0,1))
        for c,a in enumerate(order):
            p=(preds[a][0][i]>0.5).astype(np.uint8)
            name=heads[2+c]
            if r==0:
                champ=name.startswith("SandBoilNet")
                ax[r,2+c].set_title(f"{name}\nIoU {iou(p,G[i]):.2f}",fontsize=8,
                                    weight="bold" if champ else "normal")
            else:
                ax[r,2+c].set_title(f"IoU {iou(p,G[i]):.2f}",fontsize=8)
            ax[r,2+c].imshow(overlay(X[i],p,G[i]))
        for c in range(ncol): ax[r,c].set_xticks([]); ax[r,c].set_yticks([])
    # legend
    from matplotlib.patches import Patch
    leg=[Patch(fc=(0.1,0.8,0.2),label="TP"),Patch(fc=(0.9,0.1,0.1),label="FP"),
         Patch(fc=(0.1,0.3,0.95),label="FN")]
    fig.legend(handles=leg,loc="lower center",ncol=3,fontsize=8,frameon=False,bbox_to_anchor=(0.5,-0.01))
    fig.tight_layout(rect=[0,0.02,1,1])
    fig.savefig(HERE/"qualitative_grid.pdf",bbox_inches="tight",pad_inches=0.05)
    fig.savefig(HERE/"qualitative_grid.png",bbox_inches="tight",pad_inches=0.05,dpi=170)
    print(f"wrote qualitative_grid (cols: Input,GT,{','.join(PRETTY.get(a,a) for a in order)})")

if __name__=="__main__":
    main()
