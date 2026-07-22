"""Paper 2 (Dataset subsection): sample sand boils with masks.
Top row = real images; bottom row = the same images with the ground-truth
mask overlaid (blue). Pure data figure.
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
TRAIN = ROOT/"data/sandboil_data/train"
HERE = Path(__file__).parent
SZ = 384

def main():
    imgs=sorted(glob.glob(str(TRAIN/"images/*")))
    pick=[imgs[k] for k in np.linspace(0,len(imgs)-1,6).astype(int)]
    fig,ax=plt.subplots(2,6,figsize=(12.4,4.3),dpi=170)
    for c,ip in enumerate(pick):
        stem=os.path.splitext(os.path.basename(ip))[0]
        im=np.asarray(Image.open(ip).convert("RGB").resize((SZ,SZ)))/255.0
        g=(np.asarray(Image.open(TRAIN/"masks"/f"{stem}.png").convert("L").resize((SZ,SZ)))>127)
        ax[0,c].imshow(im)   # no raw-filename title (internal id, not for readers)
        ov=im.copy()
        for ch,col in enumerate((0.12,0.35,0.95)):
            ov[...,ch]=np.where(g,0.5*ov[...,ch]+0.5*col,ov[...,ch])
        ax[1,c].imshow(np.clip(ov,0,1))
        for r in (0,1): ax[r,c].set_xticks([]); ax[r,c].set_yticks([])
    ax[0,0].set_ylabel("image",fontsize=9,weight="bold")
    ax[1,0].set_ylabel("+ mask",fontsize=9,weight="bold")
    fig.suptitle("Real sand-boil dataset: 204 train / 51 test, masks hand-annotated",
                 fontsize=11,weight="bold",y=0.99)
    fig.tight_layout(rect=[0,0,1,0.97])
    fig.savefig(HERE/"dataset_montage.pdf",bbox_inches="tight",pad_inches=0.05)
    fig.savefig(HERE/"dataset_montage.png",bbox_inches="tight",pad_inches=0.05,dpi=170)
    print("wrote dataset_montage")

if __name__=="__main__":
    main()
