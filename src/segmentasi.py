"""P7: evaluasi segmentasi daun; masker bercak meneruskan P6."""
import cv2, numpy as np, pandas as pd, json
from pathlib import Path
from praproses import praproses
from bercak import PARAM_BERCAK, bersihkan, ukur_dan_saring
from utils_tepi import bercak_awal, iou
import matplotlib.pyplot as plt
cv2.setNumThreads(1)
HASIL=Path('hasil'); DATA=Path('data/sintetis')

def rapikan(m):
    se=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,se)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,se)
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=np.zeros_like(m)
    if cs: cv2.drawContours(out,[max(cs,key=cv2.contourArea)],-1,255,-1)
    return out

def metode_daun(img, metode='otsu'):
    s=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)[:,:,1]
    if metode=='global': m=cv2.threshold(s,127,255,cv2.THRESH_BINARY)[1]
    elif metode=='otsu': m=cv2.threshold(s,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    elif metode.startswith('adaptif'):
        blok=int(metode.split('_')[1]); m=cv2.adaptiveThreshold(s,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,blok,-5)
    elif metode.startswith('kmeans'):
        k=int(metode.split('_')[1]); kecil=cv2.resize(img,(160,120),interpolation=cv2.INTER_AREA)
        hsv=cv2.cvtColor(kecil,cv2.COLOR_BGR2HSV); z=hsv[:,:,:2].reshape(-1,2).astype(np.float32)
        cv2.setRNGSeed(1068); _,lab,pusat=cv2.kmeans(z,k,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,20,1.),5,cv2.KMEANS_PP_CENTERS)
        # daun hijau: pusat hue mendekati 60, dengan saturasi cukup
        skor=-np.abs(pusat[:,0]-60)+.1*pusat[:,1]; m=(lab.reshape(120,160)==np.argmax(skor)).astype('uint8')*255
        m=cv2.resize(m,(s.shape[1],s.shape[0]),interpolation=cv2.INTER_NEAREST)
    else: raise ValueError(metode)
    return rapikan(m)

def analisis(img, metode=None):
    if metode is None: metode=json.loads((HASIL/'param_segmentasi.json').read_text())['metode_daun']
    p={**PARAM_BERCAK,**json.loads((HASIL/'param_bercak.json').read_text())}
    m=metode_daun(img,metode)
    if not m.any(): return m,np.zeros_like(m),[]
    b=bercak_awal(img,m,p['kanal'],p['k']); b,daftar=ukur_dan_saring(bersihkan(b,p)&m,p)
    return m,b,daftar

def dice(a,b):
    a,b=a>0,b>0; n=a.sum()+b.sum(); return float(2*(a&b).sum()/n) if n else 1.

def main():
    df=pd.read_csv(DATA/'label.csv'); metode=['global','otsu','adaptif_11','adaptif_31','adaptif_71','kmeans_2','kmeans_3','kmeans_4']; rows=[]
    for r in df.itertuples():
        im=praproses(cv2.imread(str(DATA/'citra'/r.nama_file))); ac=cv2.imread(str(DATA/'mask_daun'/r.nama_file),0)
        for mt in metode:
            m=metode_daun(im,mt); rows.append([r.nama_file,r.kelas,r.kondisi_cahaya,mt,iou(m,ac),dice(m,ac)])
    ev=pd.DataFrame(rows,columns=['nama_file','kelas','kondisi_cahaya','metode','iou','dice']); ev.to_csv(HASIL/'p7_evaluasi_daun.csv',index=False)
    ring=ev.groupby('metode')[['iou','dice']].mean().sort_values('iou',ascending=False); ring.to_csv(HASIL/'p7_ringkasan.csv'); best=ring.index[0]
    (HASIL/'param_segmentasi.json').write_text(json.dumps({'metode_daun':best,'se':7,'acuan':'mask generator P1'},indent=2))
    ax=ring.plot.bar(rot=35,ylim=(0,1),figsize=(9,4)); ax.set_ylabel('Skor rerata'); ax.set_title('P7 — segmentasi daun, 60 citra'); plt.tight_layout(); plt.savefig(HASIL/'p7_perbandingan.png',dpi=140); plt.close()
    ev.groupby(['kondisi_cahaya','metode']).iou.mean().unstack().to_csv(HASIL/'p7_iou_kondisi.csv')
    rows=[]; fig,axs=plt.subplots(3,4,figsize=(11,7))
    for i,r in enumerate(df.itertuples()):
        im=praproses(cv2.imread(str(DATA/'citra'/r.nama_file))); m,b,d=analisis(im,best); ac=cv2.imread(str(DATA/'mask_bercak'/r.nama_file),0); persen=100*np.count_nonzero(b)/max(np.count_nonzero(m),1); pred='sehat' if persen<.1 else 'ringan' if persen<2 else 'berat'
        rows.append([r.nama_file,r.kelas,r.kondisi_cahaya,r.persen_bercak,persen,len(d),iou(b,ac),dice(b,ac),pred])
        if i in [0,20,40]:
            overlay=im.copy(); overlay[b>0]=(0,0,255); j=i//20
            for ax,x,t in zip(axs[j],[cv2.cvtColor(im,cv2.COLOR_BGR2RGB),m,ac,cv2.cvtColor(overlay,cv2.COLOR_BGR2RGB)],[r.nama_file,'Mask daun','Acuan bercak','Overlay prediksi']): ax.imshow(x,cmap='gray'); ax.set_title(t); ax.axis('off')
    pd.DataFrame(rows,columns=['nama_file','kelas','kondisi_cahaya','persen_acuan','persen_prediksi','jumlah_bercak','iou','dice','prediksi']).to_csv(HASIL/'p7_evaluasi_bercak.csv',index=False)
    fig.tight_layout(); fig.savefig(HASIL/'p7_overlay.png',dpi=140); plt.close(fig); print(ring)
if __name__=='__main__': main()
