import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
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

def parametre_bul(X, y):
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
    return grid.best_params_

def ag_topolojisi_ciz(params):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_facecolor('#f5f5f5')
    fig.patch.set_facecolor('#f5f5f5')
    
    hidden = params.get('hidden_layer_sizes', (100,))
    if isinstance(hidden, int):
        hidden = (hidden,)
    
    katmanlar = [7] + list(hidden) + [2]
    renkler = ['#3498db', '#9b59b6', '#9b59b6', '#e74c3c']
    etiketler = ['GIRIS (7)', f'GIZLI 1 ({hidden[0]})']
    if len(hidden) > 1:
        etiketler.append(f'GIZLI 2 ({hidden[1]})')
    etiketler.append('CIKIS (2)')
    
    x_pos = np.linspace(0.15, 0.85, len(katmanlar))
    
    for i, (n, x) in enumerate(zip(katmanlar, x_pos)):
        goster = min(n, 6)
        y_pos = np.linspace(0.2, 0.8, goster)
        
        for y in y_pos:
            c = Circle((x, y), 0.03, color=renkler[min(i, 3)], ec='white', lw=2, zorder=3)
            ax.add_patch(c)
        
        if n > 6:
            ax.text(x, 0.5, '...', ha='center', va='center', fontsize=14, fontweight='bold')
        
        ax.text(x, 0.08, etiketler[i], ha='center', fontsize=10, fontweight='bold', color=renkler[min(i, 3)])
        
        if i < len(katmanlar) - 1:
            next_goster = min(katmanlar[i+1], 6)
            next_y = np.linspace(0.2, 0.8, next_goster)
            for y1 in y_pos:
                for y2 in next_y:
                    ax.plot([x, x_pos[i+1]], [y1, y2], color='#bdc3c7', alpha=0.3, lw=0.5, zorder=1)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title(f"AG TOPOLOJISI: 7 -> {' -> '.join(map(str, hidden))} -> 2\n"
                 f"Aktivasyon: {params['activation'].upper()} | Alpha: {params['alpha']}", 
                 fontsize=12, fontweight='bold', pad=15)
    
    plt.tight_layout()
    plt.savefig('ag_topolojisi.png', dpi=150, bbox_inches='tight', facecolor='#f5f5f5')
    print("  [OK] ag_topolojisi.png")
    return fig

def konfuzyon_ciz(X, y, params):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle('KONFUZYON MATRISLERI', fontsize=14, fontweight='bold')
    
    mlp = MLPClassifier(**params, random_state=42)
    mlp.fit(X, y)
    cm1 = confusion_matrix(y, mlp.predict(X))
    acc1 = accuracy_score(y, mlp.predict(X))
    
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y2_true, y2_pred = [], []
    for tr, te in skf5.split(X, y):
        m = MLPClassifier(**params, random_state=42)
        m.fit(X[tr], y[tr])
        y2_pred.extend(m.predict(X[te]))
        y2_true.extend(y[te])
    cm2 = confusion_matrix(y2_true, y2_pred)
    acc2 = accuracy_score(y2_true, y2_pred)
    
    skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    y3_true, y3_pred = [], []
    for tr, te in skf10.split(X, y):
        m = MLPClassifier(**params, random_state=42)
        m.fit(X[tr], y[tr])
        y3_pred.extend(m.predict(X[te]))
        y3_true.extend(y[te])
    cm3 = confusion_matrix(y3_true, y3_pred)
    acc3 = accuracy_score(y3_true, y3_pred)
    
    y4_true, y4_pred = [], []
    for seed in [42, 123, 456, 789, 1000]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
        m = MLPClassifier(**params, random_state=42)
        m.fit(Xtr, ytr)
        y4_pred.extend(m.predict(Xte))
        y4_true.extend(yte)
    cm4 = confusion_matrix(y4_true, y4_pred)
    acc4 = accuracy_score(y4_true, y4_pred)
    
    data = [(cm1, acc1, "Deney 1: Egitim=Test"), 
            (cm2, acc2, "Deney 2: 5-Fold CV"),
            (cm3, acc3, "Deney 3: 10-Fold CV"), 
            (cm4, acc4, "Deney 4: 75-25 Split")]
    
    for ax, (cm, acc, title) in zip(axes.flat, data):
        ax.imshow(cm, cmap='Blues')
        for i in range(2):
            for j in range(2):
                color = 'white' if cm[i,j] > cm.max()/2 else 'black'
                ax.text(j, i, str(cm[i,j]), ha='center', va='center', fontsize=12, fontweight='bold', color=color)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Bad', 'Good'])
        ax.set_yticklabels(['Bad', 'Good'])
        ax.set_xlabel('Tahmin')
        ax.set_ylabel('Gercek')
        ax.set_title(f'{title}\n%{acc*100:.1f}', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('konfuzyon_matrisleri.png', dpi=150, bbox_inches='tight')
    print("  [OK] konfuzyon_matrisleri.png")
    return fig

def karsilastirma_ciz(X, y, params):
    mlp = MLPClassifier(**params, random_state=42)
    mlp.fit(X, y)
    acc1 = accuracy_score(y, mlp.predict(X))
    
    s2 = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        m = MLPClassifier(**params, random_state=42)
        m.fit(X[tr], y[tr])
        s2.append(accuracy_score(y[te], m.predict(X[te])))
    
    s3 = []
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=42).split(X, y):
        m = MLPClassifier(**params, random_state=42)
        m.fit(X[tr], y[tr])
        s3.append(accuracy_score(y[te], m.predict(X[te])))
    
    s4 = []
    for seed in [42, 123, 456, 789, 1000]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
        m = MLPClassifier(**params, random_state=42)
        m.fit(Xtr, ytr)
        s4.append(accuracy_score(yte, m.predict(Xte)))
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    isimler = ['Egitim=Test', '5-Fold CV', '10-Fold CV', '75-25 Split']
    degerler = [acc1, np.mean(s2), np.mean(s3), np.mean(s4)]
    hatalar = [0, np.std(s2), np.std(s3), np.std(s4)]
    renkler = ['#3498db', '#2ecc71', '#9b59b6', '#e74c3c']
    
    bars = ax.bar(isimler, degerler, color=renkler, edgecolor='black', lw=1.5)
    ax.errorbar(isimler, degerler, yerr=hatalar, fmt='none', color='black', capsize=4)
    
    for bar, val in zip(bars, degerler):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'%{val*100:.1f}', ha='center', fontsize=10, fontweight='bold')
    
    ax.set_ylim(0.88, 1.01)
    ax.set_ylabel('Dogruluk')
    ax.set_title('DENEY SONUCLARI KARSILASTIRMASI', fontsize=12, fontweight='bold')
    ax.axhline(0.9, color='red', ls='--', alpha=0.5, label='%90')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sonuc_karsilastirma.png', dpi=150, bbox_inches='tight')
    print("  [OK] sonuc_karsilastirma.png")
    return fig

if __name__ == "__main__":
    print("\n" + "=" * 45)
    print("  GORSEL OLUSTURMA")
    print("=" * 45)
    
    print("\n[1] Veri yukleniyor...")
    X, y = veri_yukle()
    
    print("[2] Parametreler hesaplaniyor...")
    params = parametre_bul(X, y)
    print(f"    Katmanlar: {params['hidden_layer_sizes']}")
    
    print("\n[3] Gorseller olusturuluyor...")
    ag_topolojisi_ciz(params)
    konfuzyon_ciz(X, y, params)
    karsilastirma_ciz(X, y, params)
    
    print("\n" + "=" * 45)
    print("  TAMAMLANDI!")
    print("  Dosyalar:")
    print("    - ag_topolojisi.png")
    print("    - konfuzyon_matrisleri.png")
    print("    - sonuc_karsilastirma.png")
    print("=" * 45)
    
    plt.show()
