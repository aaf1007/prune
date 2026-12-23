"""Look inside the training pool: how many cells are alive, stray or missing, and a picture.  python poolview.py NAME"""
import sys; sys.path.insert(0,'.')
import numpy as np; from PIL import Image; from preview import render; from nca import *
r=sys.argv[1]; z=np.load(f'runs/{r}/pool.npz'); e=np.cumsum(z['n'])[:-1]; P=np.zeros((128,CELLS,16),np.float32)
for k,(i,x) in enumerate(zip(np.split(z['i'],e),np.split(z['x'],e))): P[k,i]=x
P=P.reshape(4,32,D,H,W,16)
t=np.load('runs/target.npy')
for s in range(4):
    a=P[s,...,3]; on=t[s,...,3]>0; print(s,'alive median',int(np.median((a>.1).sum((1,2,3)))),'outside',int((a[:,~on]>.1).sum(1).mean()),'fog alpha %.2f'%a[:,~on][a[:,~on]>.1].mean(),'missing',int((a[:,on]<=.1).sum(1).mean()),'max %.1f'%np.abs(P[s]).max())
Image.fromarray(np.vstack([np.hstack([render(P[s,k,...,:4],.5,scale=5) for k in (0,7,14,21,28)]) for s in range(4)])).save(f'runs/{r}/pool.png')
