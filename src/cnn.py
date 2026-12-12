"""P12: CNN 128x128 + MobileNetV2 ImageNet (opsional jika bobot tersedia)."""
import os,copy,time,json,random
from pathlib import Path
import numpy as np,pandas as pd,cv2,matplotlib.pyplot as plt,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from torchvision import models,transforms
from sklearn.metrics import accuracy_score,f1_score,classification_report,ConfusionMatrixDisplay
from geometri import normalisasi
H=Path('hasil'); D=Path('data/sintetis_tahap2'); KELAS=['sehat','ringan','berat']; SEED=1068

def siapkan():
    df=pd.read_csv(D/'label.csv'); x=np.stack([normalisasi(cv2.imread(str(D/'citra'/n))) for n in df.nama_file]); y=np.array([KELAS.index(k) for k in df.kelas]); return df,torch.from_numpy(x).permute(0,3,1,2).float()/255,torch.from_numpy(y).long()

def model_cnn():
    return nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(32*32*32,3))

class Transfer(nn.Module):
    def __init__(self):
        super().__init__(); self.base=models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).features; self.base.requires_grad_(False); self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(1280,3))
    def forward(self,x):
        # torchvision ImageNet memakai mean/std, bukan rescaling -1..1 Keras
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]; std=x.new_tensor([.229,.224,.225])[None,:,None,None]; return self.head(self.base((x-mean)/std))
    def train(self,mode=True):
        super().train(mode); self.base.eval(); return self

def latih(model,tr,va,device,epochs=20,lr=.001,augment=False,stage='awal'):
    model.to(device); opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=lr); lossfn=nn.CrossEntropyLoss(); hist=[]; best=None; bestkey=(-1,float('-inf')); aug=transforms.Compose([transforms.RandomHorizontalFlip(),transforms.RandomAffine(10,translate=(.05,.05),scale=(.95,1.05))]);
    for ep in range(epochs):
        model.train(); total=ok=0; loss_sum=0
        for x,y in tr:
            x,y=x.to(device),y.to(device); x=aug(x) if augment else x; opt.zero_grad(); logits=model(x); loss=lossfn(logits,y); loss.backward(); opt.step(); total+=len(y); ok+=(logits.argmax(1)==y).sum().item(); loss_sum+=loss.item()*len(y)
        model.eval(); n=vok=0; vl=0
        with torch.no_grad():
            for x,y in va:
                x,y=x.to(device),y.to(device); o=model(x); n+=len(y); vok+=(o.argmax(1)==y).sum().item(); vl+=lossfn(o,y).item()*len(y)
        row={'tahap':stage,'epoch':ep+1,'loss_latih':loss_sum/total,'akurasi_latih':ok/total,'loss_validasi':vl/n,'akurasi_validasi':vok/n}; hist.append(row)
        key=(vok/n,-vl/n)
        if key>bestkey: bestkey=key; best=copy.deepcopy(model.state_dict())
    model.load_state_dict(best); return hist,bestkey

def evaluasi(model,te,df,device,nama):
    model.eval(); pred=[]; probs=[]
    with torch.no_grad():
        for x,_ in te:
            p=model(x.to(device)).softmax(1).cpu().numpy(); probs.extend(p.max(1)); pred.extend(p.argmax(1))
    pred=np.array(KELAS)[pred]; y=df.kelas; out=df[['nama_file','kelas','kondisi_cahaya','id_daun']].copy(); out['prediksi']=pred; out['keyakinan']=probs; out.to_csv(H/f'p12_{nama}_prediksi.csv',index=False); pd.DataFrame(classification_report(y,pred,labels=KELAS,output_dict=True,zero_division=0)).T.to_csv(H/f'p12_{nama}_laporan.csv'); ConfusionMatrixDisplay.from_predictions(y,pred,labels=KELAS,cmap='Greens'); plt.title(nama); plt.tight_layout(); plt.savefig(H/f'p12_{nama}_confusion.png',dpi=140); plt.close(); return {'model':nama,'akurasi_uji':accuracy_score(y,pred),'f1_makro_uji':f1_score(y,pred,average='macro')}

def oklusi(model,x,device,nama):
    model.eval(); x=x.to(device); blur=torch.nn.functional.avg_pool2d(x[None],9,stride=1,padding=4)[0]; base=model(x[None]).softmax(1); c=base.argmax(1).item(); vals=[]; inputs=[]
    for y in range(0,128,16):
        for z in range(0,128,16):
            a=x.clone(); a[:,y:y+16,z:z+16]=blur[:,y:y+16,z:z+16]; inputs.append(a)
    with torch.no_grad(): vals=(base[0,c]-model(torch.stack(inputs)).softmax(1)[:,c]).cpu().detach().numpy().reshape(8,8)
    fig,ax=plt.subplots(1,2,figsize=(6,3)); im=x.cpu().permute(1,2,0); ax[0].imshow(im); ax[0].set_title('Input'); ax[1].imshow(im); hm=ax[1].imshow(cv2.resize(vals,(128,128)),alpha=.55,cmap='coolwarm'); ax[1].set_title('Oklusi: '+KELAS[c]); fig.colorbar(hm,ax=ax[1],fraction=.05); [a.axis('off') for a in ax]; fig.tight_layout(); fig.savefig(H/f'p12_{nama}_oklusi.png',dpi=140); plt.close(fig)

def main(transfer=False,epochs=20):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(4); device='cuda' if torch.cuda.is_available() else 'cpu'; df,x,y=siapkan();
    def loader(s,shuffle=False):
        idx=np.flatnonzero(df.split==s); return DataLoader(TensorDataset(x[idx],y[idx]),batch_size=16,shuffle=shuffle,generator=torch.Generator().manual_seed(SEED))
    tr,va,te=loader('latih',True),loader('validasi'),loader('uji'); hasil=[]; Path('model').mkdir(exist_ok=True); models_run=[]
    for nama,aug in [('cnn_dasar',False),('cnn_augmentasi',True)]:
        torch.manual_seed(SEED); m=model_cnn(); hist,key=latih(m,tr,va,device,epochs=epochs,augment=aug); models_run.append((nama,m,hist,key)); print(nama,key,flush=True)
    status='Belum dijalankan: bobot ImageNet membutuhkan unduhan; jalankan --transfer di Colab.'
    if transfer:
        try:
            m=Transfer(); h1,k1=latih(m,tr,va,device,epochs=8,augment=True,stage='kepala'); best=copy.deepcopy(m.state_dict());
            for l in list(m.base.children())[-5:]: l.requires_grad_(True)
            h2,k2=latih(m,tr,va,device,epochs=5,lr=1e-5,augment=True,stage='fine_tuning');
            if k1>=k2: m.load_state_dict(best)
            models_run.append(('mobilenetv2',m,h1+h2,max(k1,k2))); status='Transfer learning selesai; 5 blok akhir torchvision dibuka, berbeda dari 30 layer Keras.'
        except Exception as e: status='Transfer learning gagal: '+str(e); print(status)
    for nama,m,hist,key in models_run:
        pd.DataFrame(hist).to_csv(H/f'p12_{nama}_riwayat.csv',index=False); torch.save(m.state_dict(),f'model/p12_{nama}.pt'); hasil.append({**evaluasi(m,te,df[df.split=='uji'],device,nama),'akurasi_validasi_terbaik':key[0]}); idx=np.flatnonzero((df.split=='uji')&(df.kelas=='ringan'))[0]; oklusi(m,x[idx],device,nama)
    pd.DataFrame(hasil).to_csv(H/'p12_perbandingan.csv',index=False); (H/'p12_status.json').write_text(json.dumps({'transfer':status,'device':device,'epochs':epochs,'parameter_cnn':sum(p.numel() for p in model_cnn().parameters())},indent=2));
    fig,axs=plt.subplots(1,2,figsize=(10,4));
    for nama,m,hist,key in models_run:
        d=pd.DataFrame(hist); axs[0].plot(d.akurasi_latih,label=nama+' latih'); axs[0].plot(d.akurasi_validasi,'--',label=nama+' val'); axs[1].plot(d.loss_latih,label=nama+' latih'); axs[1].plot(d.loss_validasi,'--',label=nama+' val')
    for ax,title in zip(axs,['Akurasi','Loss']): ax.set_title(title); ax.set_xlabel('Epoch'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(H/'p12_kurva.png',dpi=140); plt.close(fig); print(hasil,status)
if __name__=='__main__':
    import argparse; p=argparse.ArgumentParser(); p.add_argument('--transfer',action='store_true'); p.add_argument('--epochs',type=int,default=20); args=p.parse_args(); main(args.transfer,args.epochs)
