"""P11: grid search pada latih, seleksi model di validasi, uji setelah dikunci."""
import pandas as pd,numpy as np,matplotlib.pyplot as plt,joblib,json
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV,StratifiedKFold
from sklearn.metrics import accuracy_score,f1_score,classification_report,ConfusionMatrixDisplay
from fitur import tabel,FITUR6
SEED=1068; H=Path('hasil'); KELAS=['sehat','ringan','berat']

def main():
    df=tabel('data/sintetis_tahap2'); df.to_csv(H/'p11_fitur_tahap2.csv',index=False); allf=list(df.columns[-54:]); tr=df[df.split=='latih']; va=df[df.split=='validasi']; te=df[df.split=='uji']; rows=[]; candidates=[]
    cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    for fn,cols in [('6 fitur',FITUR6),('54 fitur',allf)]:
        for name,model,grid in [('KNN',KNeighborsClassifier(),{'kneighborsclassifier__n_neighbors':[1,3,5,7,9,11]}),('SVM',SVC(),{'svc__C':[.1,1,10,100],'svc__gamma':['scale',.01,.1,1,10]})]:
            g=GridSearchCV(make_pipeline(StandardScaler(),model),grid,cv=cv,scoring='f1_macro',return_train_score=True,n_jobs=1).fit(tr[cols],tr.kelas)
            pred=g.predict(va[cols]); score=f1_score(va.kelas,pred,average='macro'); rows.append([name,fn,g.best_score_,score,accuracy_score(va.kelas,pred),str(g.best_params_)]); candidates.append((score,g,cols,name,fn)); pd.DataFrame(g.cv_results_).to_csv(H/f'p11_grid_{name}_{len(cols)}.csv',index=False)
    rs=pd.DataFrame(rows,columns=['model','fitur','f1_cv','f1_validasi','akurasi_validasi','parameter']); rs.to_csv(H/'p11_perbandingan.csv',index=False)
    score,g,cols,name,fn=max(candidates,key=lambda t:t[0]); pred=g.predict(te[cols]); acc=accuracy_score(te.kelas,pred); f1=f1_score(te.kelas,pred,average='macro'); report=classification_report(te.kelas,pred,labels=KELAS,output_dict=True,zero_division=0); pd.DataFrame(report).T.to_csv(H/'p11_laporan_klasifikasi.csv')
    out=te[['nama_file','kelas','kondisi_cahaya','id_daun']].copy(); out['prediksi']=pred; out['benar']=out.kelas==out.prediksi; out.to_csv(H/'p11_prediksi_uji.csv',index=False); out[~out.benar].to_csv(H/'p11_kekeliruan.csv',index=False); out.groupby('kondisi_cahaya').benar.mean().to_csv(H/'p11_akurasi_kondisi.csv')
    Path('model').mkdir(exist_ok=True); joblib.dump({'model':g.best_estimator_,'fitur':cols,'kelas':KELAS},'model/p11_model.joblib'); (H/'p11_ringkasan.json').write_text(json.dumps({'model':name,'fitur':fn,'akurasi_uji':acc,'f1_makro_uji':f1,'parameter':g.best_params_},indent=2));
    ConfusionMatrixDisplay.from_predictions(te.kelas,pred,labels=KELAS,cmap='Greens'); plt.title('P11 — uji 60 daun baru'); plt.tight_layout(); plt.savefig(H/'p11_confusion.png',dpi=140); plt.close(); rs.set_index(['model','fitur'])[['f1_cv','f1_validasi']].plot.bar(rot=20,ylim=(0,1),figsize=(8,4)); plt.tight_layout(); plt.savefig(H/'p11_validasi.png',dpi=140); plt.close(); print(rs); print(name,fn,acc,f1)
if __name__=='__main__': main()
