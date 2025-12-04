import os
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, 'apple_quality.csv')

def veri_yukle():
    df = pd.read_csv(DATA_PATH)
    if 'A_id' in df.columns:
        df = df.drop('A_id', axis=1)
    df = df.dropna()
    df = df[df['Quality'].isin(['good', 'bad'])]
    X = df.drop('Quality', axis=1).values
    y = df['Quality'].values
    le = LabelEncoder()
    y = le.fit_transform(y)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    return X, y

def en_iyi_parametre_bul(X, y):
    param_grid = {
        'hidden_layer_sizes': [(50,), (100,), (50, 25), (100, 50), (100, 50, 25)],
        'activation': ['relu', 'tanh'],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate_init': [0.001, 0.01],
        'max_iter': [500]
    }
    mlp = MLPClassifier(random_state=42, early_stopping=True)
    grid = GridSearchCV(mlp, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X, y)
    return grid.best_params_, grid.best_score_

def konfuzyon_yazdir(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    print("\n  Konfuzyon Matrisi:")
    print("  " + "-" * 28)
    print(f"                  Tahmin")
    print(f"                  Bad    Good")
    print(f"  Gercek Bad    {cm[0,0]:>5}   {cm[0,1]:>5}")
    print(f"  Gercek Good   {cm[1,0]:>5}   {cm[1,1]:>5}")
    print("  " + "-" * 28)

def deney1(X, y, params):
    print("\n" + "=" * 55)
    print("DENEY 1: EGITIM VERISINI TEST OLARAK KULLANMA")
    print("=" * 55)
    print("Aciklama: Tum veri ile egitilir, ayni veri ile test edilir.")
    
    mlp = MLPClassifier(**params, random_state=42)
    mlp.fit(X, y)
    y_pred = mlp.predict(X)
    acc = accuracy_score(y, y_pred)
    
    print(f"\nDogruluk: {acc:.4f} ({acc*100:.2f}%)")
    konfuzyon_yazdir(y, y_pred)
    return acc

def deney2(X, y, params):
    print("\n" + "=" * 55)
    print("DENEY 2: 5-FOLD CROSS VALIDATION")
    print("=" * 55)
    print("Aciklama: Veri 5 parcaya bolunur, 4 egitim 1 test.")
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sonuclar = []
    y_true_tum, y_pred_tum = [], []
    
    print("\nFold Sonuclari:")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        mlp = MLPClassifier(**params, random_state=42)
        mlp.fit(X[train_idx], y[train_idx])
        y_pred = mlp.predict(X[test_idx])
        acc = accuracy_score(y[test_idx], y_pred)
        sonuclar.append(acc)
        y_true_tum.extend(y[test_idx])
        y_pred_tum.extend(y_pred)
        print(f"  Fold {fold}: {acc:.4f} ({acc*100:.2f}%)")
    
    print(f"\nOrtalama: {np.mean(sonuclar):.4f} | Std: {np.std(sonuclar):.4f}")
    konfuzyon_yazdir(y_true_tum, y_pred_tum)
    return np.mean(sonuclar), np.std(sonuclar)

def deney3(X, y, params):
    print("\n" + "=" * 55)
    print("DENEY 3: 10-FOLD CROSS VALIDATION")
    print("=" * 55)
    print("Aciklama: Veri 10 parcaya bolunur, 9 egitim 1 test.")
    
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    sonuclar = []
    y_true_tum, y_pred_tum = [], []
    
    print("\nFold Sonuclari:")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        mlp = MLPClassifier(**params, random_state=42)
        mlp.fit(X[train_idx], y[train_idx])
        y_pred = mlp.predict(X[test_idx])
        acc = accuracy_score(y[test_idx], y_pred)
        sonuclar.append(acc)
        y_true_tum.extend(y[test_idx])
        y_pred_tum.extend(y_pred)
        print(f"  Fold {fold:2d}: {acc:.4f} ({acc*100:.2f}%)")
    
    print(f"\nOrtalama: {np.mean(sonuclar):.4f} | Std: {np.std(sonuclar):.4f}")
    konfuzyon_yazdir(y_true_tum, y_pred_tum)
    return np.mean(sonuclar), np.std(sonuclar)

def deney4(X, y, params):
    print("\n" + "=" * 55)
    print("DENEY 4: %75-%25 TRAIN-TEST SPLIT (5 Farkli Seed)")
    print("=" * 55)
    print("Aciklama: %75 egitim, %25 test olarak 5 kez tekrarlanir.")
    
    seeds = [42, 123, 456, 789, 1000]
    sonuclar = []
    y_true_tum, y_pred_tum = [], []
    
    print("\nDeneme Sonuclari:")
    for i, seed in enumerate(seeds, 1):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
        mlp = MLPClassifier(**params, random_state=42)
        mlp.fit(X_train, y_train)
        y_pred = mlp.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        sonuclar.append(acc)
        y_true_tum.extend(y_test)
        y_pred_tum.extend(y_pred)
        print(f"  Deneme {i} (seed={seed:4d}): {acc:.4f} ({acc*100:.2f}%)")
    
    print(f"\nOrtalama: {np.mean(sonuclar):.4f} | Std: {np.std(sonuclar):.4f}")
    konfuzyon_yazdir(y_true_tum, y_pred_tum)
    return np.mean(sonuclar), np.std(sonuclar)

def main():
    print("\n" + "#" * 55)
    print("  YAPAY SINIR AGLARINA GIRIS - FINAL PROJESI")
    print("  ELMA KALITESI SINIFLANDIRMA")
    print("#" * 55)
    
    print("\n[1] Veri yukleniyor...")
    X, y = veri_yukle()
    print(f"    Ornek: {len(X)} | Ozellik: 7 | Siniflar: Good/Bad")
    
    print("\n[2] En iyi parametreler araniyor (GridSearchCV)...")
    params, cv_score = en_iyi_parametre_bul(X, y)
    
    hidden = params['hidden_layer_sizes']
    print(f"\n" + "=" * 55)
    print("EN UYGUN PARAMETRELER VE AG TOPOLOJISI")
    print("=" * 55)
    print(f"  Gizli Katmanlar : {hidden}")
    print(f"  Aktivasyon      : {params['activation'].upper()}")
    print(f"  Alpha           : {params['alpha']}")
    print(f"  Ogrenme Orani   : {params['learning_rate_init']}")
    print(f"  Max Iterasyon   : {params['max_iter']}")
    print(f"\n  Ag Yapisi: 7 -> {' -> '.join(map(str, hidden))} -> 2")
    print(f"  CV Skoru : {cv_score:.4f}")
    
    print("\n[3] Deneyler calistiriliyor...")
    
    acc1 = deney1(X, y, params)
    acc2, std2 = deney2(X, y, params)
    acc3, std3 = deney3(X, y, params)
    acc4, std4 = deney4(X, y, params)
    
    print("\n" + "=" * 55)
    print("SONUC OZETI")
    print("=" * 55)
    print(f"  1. Egitim=Test      : {acc1:.4f} ({acc1*100:.2f}%)")
    print(f"  2. 5-Fold CV        : {acc2:.4f} +/- {std2:.4f}")
    print(f"  3. 10-Fold CV       : {acc3:.4f} +/- {std3:.4f}")
    print(f"  4. 75-25 Split      : {acc4:.4f} +/- {std4:.4f}")
    
    print("\n" + "#" * 55)
    print("  PROGRAM TAMAMLANDI")
    print("#" * 55)
    print("\nGorseller icin: python gui_visualizer.py")

if __name__ == "__main__":
    main()
