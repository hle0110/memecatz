"""Step 1: cuts the faces out of the photos with the app's own code, dropping training photos that look like test photos."""
import sys, os
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.path.join(HERE,"..",".."),os.path.join(HERE,"..")]
import numpy as np, cv2, pyarrow.parquet as pq, emotion_accuracy as ea
from multiprocessing import Pool
S=os.environ.get("EMOTION_DATA","emotion_data")+"/"
def cut(a):
    data,label=a
    from vision import face_pose,pose_transform
    g=cv2.imdecode(np.frombuffer(data,np.uint8),0); f=ea.frame_of(data,0,1.0); r=ea.analyzer.analyze(f)
    if not r: return None
    gray=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY); p=face_pose(r["landmarks"])
    M=pose_transform(p); M=M.copy(); M[:,2]+=16      # 96 square: the 64 the model sees plus 16 around it
    k=32/p[2]
    if k<.5: gray=cv2.GaussianBlur(gray,(0,0),.5/k-.5)
    return cv2.warpAffine(gray,M,(96,96),flags=cv2.INTER_LINEAR,borderValue=int(gray[-2:].mean())),label
def small(b): return cv2.resize(cv2.imdecode(np.frombuffer(b,np.uint8),0),(12,12),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
if __name__=="__main__":
    rows={n:pq.read_table(S+n+".parquet").to_pylist() for n in("train","public","private")}
    sig={n:np.array([small(r["image"]["bytes"]) for r in v]) for n,v in rows.items()}
    norm=lambda a:(a-a.mean(1,keepdims=True))/(np.linalg.norm(a-a.mean(1,keepdims=True),axis=1,keepdims=True)+1e-6)
    T=norm(sig["train"]); E=norm(np.vstack([sig["public"],sig["private"]])); near=np.concatenate([(T[i:i+2000]@E.T).max(1) for i in range(0,len(T),2000)])
    keep=near<.995; print("train",len(T),"look-alikes of test photos removed",int((~keep).sum()))
    pv,pb=norm(sig["private"]),norm(sig["public"]); dup=(pb@pv.T).max(1)<.995; print("public photos also in private, removed",int((~dup).sum()))
    rows["train"]=[r for r,k in zip(rows["train"],keep) if k]; rows["public"]=[r for r,k in zip(rows["public"],dup) if k]
    with Pool(12,ea.start) as pool:
        for n in rows:
            o=[x for x in pool.map(cut,[(r["image"]["bytes"],r["label"]) for r in rows[n]],chunksize=50) if x]
            np.savez(S+n+"96.npz",x=np.array([a for a,_ in o]),y=np.array([b for _,b in o])); print(n,len(o),"faces",np.bincount([b for _,b in o]))
