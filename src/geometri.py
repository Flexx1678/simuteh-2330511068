"""P10: transformasi, penjajaran ORB + RANSAC, normalisasi untuk CNN."""
import cv2,numpy as np,pandas as pd,matplotlib.pyplot as plt
from pathlib import Path
from segmentasi import analisis,HASIL
from praproses import praproses

def normalisasi(img,ukuran=128):
    im=praproses(img); m,_,_=analisis(im); pts=cv2.findNonZero(m)
    if pts is None: x,y,w,h=0,0,im.shape[1],im.shape[0]
    else: x,y,w,h=cv2.boundingRect(pts)
    roi=im[y:y+h,x:x+w].copy(); roi[m[y:y+h,x:x+w]==0]=0
    s=max(w,h); canvas=np.zeros((s,s,3),np.uint8); canvas[(s-h)//2:(s-h)//2+h,(s-w)//2:(s-w)//2+w]=roi
    return cv2.cvtColor(cv2.resize(canvas,(ukuran,ukuran),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)

def main():
    img=cv2.imread('data/sintetis/citra/teh_041.png'); h,w=img.shape[:2]; sz=(w,h)
    M=cv2.getRotationMatrix2D((w/2,h/2),15,.94); M[:,2]+=[12,-8]
    H=cv2.getPerspectiveTransform(np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),np.float32([[20,14],[w-35,5],[w-10,h-20],[15,h-5]]))
    rot=cv2.warpAffine(img,M,sz); per=cv2.warpPerspective(img,H,sz)
    contoh=[img,cv2.warpAffine(img,np.float32([[1,0,35],[0,1,20]]),sz),rot,cv2.warpAffine(img,cv2.getRotationMatrix2D((w/2,h/2),0,.6),sz),cv2.warpAffine(img,np.float32([[1,.12,-25],[.05,1,-12]]),sz),per]
    fig,axs=plt.subplots(2,3,figsize=(10,6));
    for ax,im,t in zip(axs.ravel(),contoh,['Asli','Translasi','Rotasi + skala','Penskalaan','Affine','Homografi']): ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)); ax.set_title(t); ax.axis('off')
    fig.tight_layout(); fig.savefig(HASIL/'p10_transformasi.png',dpi=140); plt.close(fig)
    orb=cv2.ORB_create(2000); kp,des=orb.detectAndCompute(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),None); rows=[]; matr={}
    fig,axs=plt.subplots(2,3,figsize=(12,7))
    for i,(nama,target) in enumerate([('rotasi',rot),('perspektif',per)]):
        k2,d2=orb.detectAndCompute(cv2.cvtColor(target,cv2.COLOR_BGR2GRAY),None)
        good=[a for pair in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d2,des,k=2) if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
        if len(good)>=4:
            src=np.float32([k2[m.queryIdx].pt for m in good]); dst=np.float32([kp[m.trainIdx].pt for m in good]); est,inl=cv2.findHomography(src,dst,cv2.RANSAC,3.0)
        else: est,inl=None,None
        if est is not None and inl is not None:
            mask=inl.ravel().astype(bool); aligned=cv2.warpPerspective(target,est,sz); err=np.linalg.norm(cv2.perspectiveTransform(src[:,None,:],est)[:,0]-dst,axis=1); valid=cv2.warpPerspective(np.ones((h,w),np.uint8),est,sz)>0; diff=cv2.absdiff(img,aligned); mae=diff[valid].mean(); n=int(mask.sum()); reproj=err[mask].mean() if n else np.nan; matr[nama]=est.tolist()
        else: aligned=np.zeros_like(img); diff=cv2.absdiff(img,aligned); n=0; reproj=mae=np.nan
        rows.append([nama,len(good),n,n/max(len(good),1),reproj,mae]);
        if est is not None: cv2.imwrite(str(HASIL/f"p10_match_{nama}.jpg"),cv2.drawMatches(target,k2,img,kp,good,None,matchesMask=inl.ravel().tolist(),flags=2))
        for ax,im,t in zip(axs[i],[target,aligned,diff],[nama,'Hasil penjajaran','Selisih absolut']): ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)); ax.set_title(t); ax.axis('off')
    fig.tight_layout(); fig.savefig(HASIL/'p10_penjajaran.png',dpi=140); plt.close(fig)
    pd.DataFrame(rows,columns=['transformasi','match','inlier','rasio_inlier','galat_reproyeksi_px','mae_overlap']).to_csv(HASIL/'p10_evaluasi.csv',index=False)
    import json; (HASIL/'p10_matriks.json').write_text(json.dumps({'rasio_Lowe':.75,'ransac_px':3,'matriks':matr},indent=2))
    plt.imsave(HASIL/'p10_crop128.png',normalisasi(img)); print(pd.DataFrame(rows))
if __name__=='__main__': main()
