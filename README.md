# Dizertatie — FER cu Confident Learning

**Titlu:** Metodă de micșorare a efectului incertitudinilor de adnotare  
în problema recunoașterii expresiilor faciale

---

## Prezentare generală

Proiectul implementează metoda **Confident Learning** (Northcutt et al., 2021)
pentru a detecta și elimina eșantioanele greșit etichetate din seturile de date
pentru recunoașterea expresiilor faciale (FER), urmând să compare performanța
față de un model de referință antrenat pe datele originale.

---

## Structura proiectului

```
Dizertatie_Matei/
├── main.py                        # Punct de intrare principal
├── config.py                      # Configurație globală
├── requirements.txt
│
├── data/
│   └── raw/
│       ├── fer2013.csv            # FER2013 (descărcat de pe Kaggle)
│       └── rafdb/                 # RAF-DB (opțional)
│
├── src/
│   ├── data/
│   │   ├── dataset.py             # FER2013Dataset, RAFDBDataset
│   │   └── transforms.py         # Augmentări train/val
│   ├── models/
│   │   └── fer_model.py           # ResNet-50 / EfficientNet cu head custom
│   ├── training/
│   │   ├── trainer.py             # Buclă de antrenament, early stopping
│   │   └── evaluate.py            # Metrici, raport clasificare
│   ├── cl/
│   │   ├── confident_learning_scratch.py  # τ_j, C, Q̂, flag issues (from scratch)
│   │   └── pipeline.py            # CV probabilități + apel CL
│   └── utils/
│       └── visualization.py       # Grafice (CM, curbe, comparații)
│
├── experiments/
│   ├── run_baseline.py            # Experiment de referință
│   └── run_cl.py                  # Experiment Confident Learning
│
└── outputs/                       # Rezultate generate automat
```

---

## Instalare

```bash
pip install -r requirements.txt
```

> Dacă ai GPU NVIDIA, instalează PyTorch cu suport CUDA de la [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Date

### FER2013 (recomandat pentru început)
1. Descarcă `fer2013.csv` de pe [Kaggle — FER2013](https://www.kaggle.com/datasets/msambare/fer2013)
2. Plasează fișierul la `data/raw/fer2013.csv`

### RAF-DB (opțional)
1. Solicită accesul pe [whdeng.cn/raf](http://www.whdeng.cn/raf/model1.html)
2. Extrage arhiva astfel:
   ```
   data/raw/rafdb/
       EmoLabel/list_patition_label.txt
       Image/aligned/*.jpg
   ```

---

## Utilizare

### Rulează ambele experimente (recomandat)
```bash
python main.py --experiment both --dataset fer2013
```

### Numai modelul de referință
```bash
python main.py --experiment baseline --dataset fer2013
```

### Numai Confident Learning
```bash
python main.py --experiment cl --dataset fer2013
```

### Opțiuni complete
```
--experiment  {baseline, cl, both}         (implicit: both)
--dataset     {fer2013, rafdb}             (implicit: fer2013)
--data_root   <cale>                       (implicit: data/raw)
--backbone    {resnet18, resnet50, efficientnet_b0}  (implicit: resnet50)
--epochs      <int>                        (implicit: 50)
--batch_size  <int>                        (implicit: 64)
--lr          <float>                      (implicit: 1e-4)
--n_folds     <int>                        (implicit: 5)
--output_dir  <cale>                       (implicit: outputs)
--seed        <int>                        (implicit: 42)
--no_pretrained                            dezactivează ImageNet weights
--no_class_weights                         dezactivează reponderea claselor
--cl_issue_selection {prune,mismatch,both} cum se marchează erorile (implicit: both)
--cl_calibration_iters <int>               iterații calibrare C (implicit: 25)
```

---

## Fluxul Confident Learning

```
Date brute (etichete zgomotoase)
        │
        ▼
[1] K-Fold Cross-Validation
    ├─ K modele antrenate independent
    └─ Probabilități out-of-sample pentru TOATE eșantioanele
        │
        ▼
[2] Implementare from-scratch (Northcutt et al., 2021)
    ├─ τ_j = prag de încredere per clasă (medie top-m pe exemple cu argmax=j)
    ├─ C[i,j] = număr exemple cu etichetă dată i, predicție confidentă j
    ├─ Calibrare C (IPF: marginale = distribuția etichetelor observate)
    ├─ Q̂ = C_cal / sum(C_cal)  (estimare distribuție jointă latentă)
    └─ Flag: prune după ρ̂_i + (opțional) mismatch confident argmax≠etichetă
        │
        ▼
[3] Eliminare zgomot
    └─ Dataset curățat (fără eșantioane problematice)
        │
        ▼
[4] Reantrenare model pe dataset curat
        │
        ▼
[5] Evaluare și comparație cu modelul de referință
```

---

## Rezultate generate automat

| Fișier | Conținut |
|---|---|
| `class_distribution.png` | Distribuția claselor din antrenament |
| `training_curves.png` | Pierdere și acuratețe per epocă |
| `confusion_matrix.png` | Matricea de confuzie pe setul de test |
| `noise_analysis.png` | Rata estimată de zgomot per clasă (CL) |
| `comparison_overall.png` | Comparație metrici globale |
| `comparison_per_class_f1.png` | F1 per clasă: Referință vs CL |
| `metrics.json` | Metrici numerice |
| `comparison_summary.json` | Rezumat complet al comparației |
| `cl_scratch_thresholds.npy` | Vector τ (un prag per clasă) |
| `cl_scratch_confident_joint_raw.npy` | Matricea de numărătoare C (înainte de calibrare) |
| `cl_scratch_confident_joint_calibrated.npy` | C după IPF (marginale = π_y observat) |
| `cl_scratch_joint_distribution.npy` | Q̂ = C_cal normalizat |
| `cl_scratch_noise_rates.npy` | ρ̂_i estimate din Q̂ |
| `cl_scratch_summary.json` | Rezumat numeric (inclusiv C, Q̂, τ) pentru disertație |

---

## Bibliografie

Northcutt, C., Jiang, L., & Chuang, I. (2021).
Confident learning: Estimating uncertainty in dataset labels.
*Journal of Artificial Intelligence Research*, 70, 1373–1411.
