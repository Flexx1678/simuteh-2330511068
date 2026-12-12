"""P9: 54 fitur global + deskriptor lokal terpisah, tanpa mask acuan sebagai input."""
import cv2, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from segmentasi import analisis, HASIL
from praproses import praproses
FITUR6=['persen_bercak','jumlah_bercak','persen_kuning','rerata_luas_bercak','simpang_H','simpang_R']

def ekstrak(img):
    im=praproses(img); m,b,d=analisis(im); sel=m>0; a=int(sel.sum()); f={}
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    c=max(cs,key=cv2.contourArea) if cs else np.zeros((1,1,2),np.int32); p=cv2.arcLength(c,True); x,y,w,h=cv2.boundingRect(c); hull=cv2.contourArea(cv2.convexHull(c))
    f.update(luas=a,keliling=p,rasio_aspek=w/max(h,1),kebulatan=4*np.pi*a/max(p*p,1),soliditas=cv2.contourArea(c)/max(hull,1))
    hu=cv2.HuMoments(cv2.moments(m,True)).ravel(); f.update({f'hu_{i+1}':float(-np.sign(v)*np.log10(abs(v)+1e-30)) for i,v in enumerate(hu)})
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    for nama,kanal in zip('HSVRGB',[*cv2.split(hsv),im[:,:,2],im[:,:,1],im[:,:,0]]):
        v=kanal[sel]; f['rerata_'+nama]=v.mean() if a else 0; f['simpang_'+nama]=v.std() if a else 0
    hist=np.histogram(hsv[:,:,0][sel],bins=16,range=(0,180))[0]/max(a,1); f.update({f'hue_{i}':v for i,v in enumerate(hist)})
    # 3 GLCM, 5 ringkasan LBP dan 2 HOG; dihitung pada ROI bertopeng
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); roi=gray[y:y+h,x:x+w].copy(); mm=sel[y:y+h,x:x+w]; roi[~mm]=np.median(roi[mm]) if mm.any() else 0
    roi=cv2.resize(roi,(64,128)); gl=graycomatrix((roi//16).astype('uint8'),[1],[0,np.pi/2],levels=16,symmetric=True,normed=True)
    for prop in ['contrast','homogeneity','energy']: f['glcm_'+prop]=graycoprops(gl,prop).mean()
    lb=local_binary_pattern(roi,8,1,'uniform'); hh=np.bincount(lb.ravel().astype(int),minlength=10)/lb.size
    for i,g in enumerate(np.array_split(hh,5)): f[f'lbp_{i}']=g.sum()
    ho=hog(roi,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2)); f.update(hog_rerata=ho.mean(),hog_simpang=ho.std())
    f.update(persen_bercak=100*np.count_nonzero(b)/max(a,1),jumlah_bercak=len(d),persen_kuning=100*np.count_nonzero(sel&(hsv[:,:,0]>=15)&(hsv[:,:,0]<=35)&(hsv[:,:,1]>=40))/max(a,1),rerata_luas_bercak=np.mean([v['luas_px'] for v in d]) if d else 0)
    assert len(f)==54, len(f)
    return f

def tabel(data):
    data=Path(data); df=pd.read_csv(data/'label.csv'); rows=[]
    for r in df.itertuples(index=False): rows.append({**r._asdict(),**{('persen_bercak_pred' if k=='persen_bercak' else k):v for k,v in ekstrak(cv2.imread(str(data/'citra'/r.nama_file))).items()}})
    out=pd.DataFrame(rows).rename(columns={'persen_bercak':'persen_bercak_acuan','persen_bercak_pred':'persen_bercak'}); return out

def fisher(df,kol):
    out={}
    for k in kol:
        mu=df[k].mean(); groups=df.groupby('kelas')[k]; antara=sum(len(g)*(g.mean()-mu)**2 for _,g in groups); dalam=sum(((g-g.mean())**2).sum() for _,g in groups); out[k]=antara/max(dalam,1e-12)
    return pd.Series(out,name='fisher').sort_values(ascending=False)

def main():
    df=tabel('data/sintetis'); df.to_csv(HASIL/'p9_fitur.csv',index=False); kol=list(df.columns[-54:]); rank=fisher(df,kol).to_frame(); rank['dipakai']=rank.index.isin(FITUR6); rank['alasan']=np.where(rank.dipakai,'6 fitur sesuai bahan P11; diuji di P11','kandidat pembanding'); rank.to_csv(HASIL/'p9_fisher.csv')
    rank.head(12).fisher.sort_values().plot.barh(figsize=(8,5),title='P9 — rasio Fisher pada dataset P1–P7'); plt.tight_layout(); plt.savefig(HASIL/'p9_fisher.png',dpi=140); plt.close()
    fig,ax=plt.subplots(figsize=(7,4));
    for k,g in df.groupby('kelas'): ax.scatter(g.persen_bercak,g.simpang_R,label=k); ax.set(xlabel='Persen bercak prediksi',ylabel='Simpangan R'); ax.legend()
    fig.tight_layout(); fig.savefig(HASIL/'p9_sebar.png',dpi=140); plt.close(fig)
    folder=HASIL/'p9_deskriptor'; folder.mkdir(exist_ok=True)
    for nama in ['teh_001.png','teh_021.png','teh_041.png']:
        im=cv2.imread('data/sintetis/citra/'+nama); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); m,_,_=analisis(praproses(im));
        for jenis,det in [('orb',cv2.ORB_create(1500)),('sift',cv2.SIFT_create())]:
            kp,des=det.detectAndCompute(g,m); np.savez(folder/f'{Path(nama).stem}_{jenis}.npz',xy=np.array([k.pt for k in kp]),des=des if des is not None else np.empty((0,32 if jenis=='orb' else 128))); cv2.imwrite(str(folder/f'{Path(nama).stem}_{jenis}.jpg'),cv2.drawKeypoints(im,kp,None))
    print(rank.head(12))
if __name__=='__main__': main()
