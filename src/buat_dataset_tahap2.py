"""300 daun baru; substream dari SEED NIM, bukan pengulangan P1."""
import numpy as np
import buat_dataset_sintetis as dasar
from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd
SEED = 1068

def main():
    dasar.N_PER_KELAS = 100
    dasar.OUT = 'data/sintetis_tahap2'
    dasar.rng = np.random.default_rng(np.random.SeedSequence([SEED, 2]))
    dasar.main()
    df = pd.read_csv(Path(dasar.OUT)/'label.csv')
    df['id_daun'] = 't2_' + df.nama_file.str[:-4]
    strata = df.kelas+'_'+df.kondisi_cahaya
    latih, sisa = train_test_split(df.index, test_size=.4, stratify=strata, random_state=SEED)
    val, uji = train_test_split(sisa, test_size=.5, stratify=strata.loc[sisa], random_state=SEED)
    df['split'] = 'latih'; df.loc[val,'split']='validasi'; df.loc[uji,'split']='uji'
    df.to_csv(Path(dasar.OUT)/'label.csv',index=False)
    df.to_csv('hasil/p11_pembagian_data.csv',index=False)
if __name__=='__main__': main()
