

# 🎭 Real-time Emotion Detection

**Webcam orqali yuzdagi kayfiyatni real vaqtda aniqlaydigan CNN-asoslangan deep learning loyihasi** 🧠✨

[Python](https://www.python.org/)
[TensorFlow](https://www.tensorflow.org/)
[OpenCV](https://opencv.org/)
[Tests](tests/)
[License](#-litsenziya)



😠 angry  •  🤢 disgust  •  😨 fear  •  😄 happy  •  😐 neutral  •  😢 sad  •  😲 surprise

Model FER2013 datasetida o'qitilgan va yuqoridagi **7 ta kayfiyatni** aniqlay oladi. Loyiha uch qismdan iborat: 🧠 **CNN model** (yuz ifodasini tanish), 👁️ **OpenCV pipeline** (yuzni topish va kadrni tayyorlash) va 🎨 **zamonaviy real-time interfeys** (ramka, ishonch darajasi, FPS ko'rsatkichi bilan).

### 🖼️ Interfeys — jonli namoyish



*Model 7 ta kayfiyatning har birini qanday aniqlashini ko'rsatuvchi jonli namoyish 🎬*

Har bir aniqlangan yuz atrofida 🔲 burchak-ramka uslubidagi belgi, 🏷️ kayfiyat nomi va ishonch foizini ko'rsatuvchi yorliq, ekran tepasida esa 📊 umumiy holat (yuzlar soni, FPS) chiziladi.

---

## 📊 Loyha natijalari


| Metrika            | Qiymat                 |
| ------------------ | ---------------------- |
| 🎯 Test accuracy   | **69%**                |
| 📐 Macro F1-score  | 0.67                   |
| 🏆 Eng yaxshi sinf | Happy (88%)            |
| 🖼️ Train rasmlar  | 28,709                 |
| 🧪 Test rasmlar    | 7,178                  |
| 💾 Model hajmi     | ~10 MB                 |
| ⏱️ O'qitish vaqti  | ~30 min (Colab T4 GPU) |


### 📈 O'qitish jarayoni

Training History

Train va validation accuracy yaqin — model overfit qilmagan ✅. Loss barqaror pasayib, 30-epoch atrofida barqarorlashgan.

### 🔥 Confusion Matrix

Confusion Matrix

**Kuzatishlar:**

- ✅ `happy` va `surprise` eng yaxshi tanildi (88% va 80%)
- ⚠️ `fear` ↔ `sad` va `sad` ↔ `neutral` o'rtasida qiyinchilik bor (bu FER2013'ning klassik muammosi — insonlar ham bu yuz ifodalarini aralashtirib yuborishadi)

---

## 🏗️ Loyha strukturasi

```
MoodDetection/
├── data/                       # FER2013 dataset (gitignore'da)
│   └── moods/
│       ├── train/              # 7 ta kayfiyat papkasi
│       └── test/
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory Data Analysis
│   └── 01_train_colab.ipynb    # Colab'da model o'qitish
├── src/
│   ├── model.py                # CNN arxitekturasi
│   ├── preprocessing.py        # Rasm tayyorlash funksiyalari
│   └── predict.py              # Real-time inference (webcam)
├── models/
│   └── emotion.weights.h5      # O'qitilgan model og'irliklari
├── tests/                      # Unit testlar (pytest)
│   ├── test_model.py
│   └── test_preprocessing.py
├── assets/                     # Grafiklar, vizualizatsiyalar va demo.gif
├── .venv/                      # Virtual environment (gitignore'da)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Tezkor start

### 1. Repository'ni klonlash

```bash
git clone https://github.com/YShohzamon/MoodDetection.git
cd MoodDetection
```

### 2. Virtual environment yaratish

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# yoki
.venv\Scripts\activate      # Windows
```

### 3. Kutubxonalarni o'rnatish

```bash
pip install -r requirements.txt
```

### 4. Modelni tayyorlash

`models/emotion.weights.h5` fayli loyhada mavjud. Agar yo'q bo'lsa yoki qaytadan o'qitmoqchi bo'lsangiz:

1. `[notebooks/01_train_colab.ipynb](notebooks/01_train_colab.ipynb)` faylini Google Colab'da oching
2. FER2013 datasetini [Kaggle'dan](https://www.kaggle.com/datasets/msambare/fer2013) yuklab oling va Google Drive'ga joylang
3. Notebook'ni ketma-ket ishga tushiring
4. Olingan `.weights.h5` faylni `models/` papkaga ko'chiring

### 5. Ishga tushirish

**Real-time webcam:**

```bash
python src/predict.py
```

**Bitta rasm bilan:**

```bash
python src/predict.py --image path/to/photo.jpg
```

Chiqish uchun `q` tugmasini bosing (rasm rejimida — istalgan tugma).

**Qo'shimcha argumentlar:**


| Argument         | Tavsif                                                              | Standart                    |
| ---------------- | ------------------------------------------------------------------- | --------------------------- |
| `--image PATH`   | Webcam o'rniga bitta rasm bilan ishlash                             | —                           |
| `--output PATH`  | (`--image` bilan) natija rasm qayerga saqlansin                     | `output.jpg`                |
| `--weights PATH` | Model og'irliklari fayli                                            | `models/emotion.weights.h5` |
| `--skip N`       | Webcam'da har N+1 kadrda bittasida bashorat qilinadi (tezlik uchun) | `2`                         |


```bash
# Har kadrda bashorat (sekinroq, lekin eng aniq)
python src/predict.py --skip 0

# Sekin kompyuterlarda yanada tezroq ishlashi uchun
python src/predict.py --skip 4
```

---

### 🎨 Interfeys xususiyatlari

- 🔲 **Burchak-ramka (corner-box)** — to'liq to'rtburchak o'rniga zamonaviy, kamroq "shovqin" qiluvchi ramka uslubi
- 🏷️ **Yarim shaffof yorliq** — kayfiyat nomi va ishonch foizi (masalan `HAPPY 92%`) + vizual progress-bar
- 📊 **HUD panel** — ekran tepasida sarlavha va aniqlangan yuzlar soni, webcam rejimida qo'shimcha **FPS** ko'rsatkichi
- ⚡ **Frame-skip optimizatsiyasi** — har kadrda emas, har N-kadrda bir marta yuz aniqlash/bashorat qilish orqali past quvvatli kompyuterlarda ham interfeys "qotib qolmaydi", silliq ishlaydi (`--skip` argumenti bilan sozlanadi)

---

## 🧠 Model arxitekturasi

Custom CNN, 3 ta convolutional blok va to'liq bog'langan qatlamlardan iborat:

```
Input (48x48x1)
    ↓
[Conv2D(64) → BN → Conv2D(64) → BN → MaxPool → Dropout(0.25)]
    ↓
[Conv2D(128) → BN → Conv2D(128) → BN → MaxPool → Dropout(0.25)]
    ↓
[Conv2D(256) → BN → Conv2D(256) → BN → MaxPool → Dropout(0.25)]
    ↓
[Flatten → Dense(256) → BN → Dropout(0.5)]
    ↓
Dense(7, softmax)
```

**Asosiy texnikalar:**

- 🧮 **BatchNormalization** — o'qitishni tezlashtiradi va barqarorlashtiradi
- 🎲 **Dropout (0.25-0.5)** — overfitting'ning oldini oladi
- 🔄 **Data Augmentation** — rasmlarni burish, siljitish, ko'zguda akslantirish
- 🧩 **Modular design** — arxitektura (`model.py`) va og'irliklar (`.weights.h5`) alohida saqlanadi, bu Keras versiyalari mosligi muammosini hal qiladi

**Optimizatsiya:**

- ⚙️ Optimizer: Adam (learning_rate=0.001)
- 📉 Loss: Categorical Crossentropy
- 🛎️ Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

---

## 🔄 Ishlash mantig'i

```
Webcam kadr → (har N-kadrda bittasida) OpenCV Haar Cascade (yuzni topish)
            → Yuzni kesib olish va 48x48 grayscale'ga keltirish
            → Normalizatsiya ([0, 255] → [0, 1])
            → CNN model bashorat (7 ta sinf)
            → Eng yuqori ehtimollikdagi kayfiyat
            → Ekranda burchak-ramka, ishonch progress-bar va HUD (FPS, yuzlar soni) chizish
```

Haar Cascade klassifikatori dastur ishga tushganda **bir marta** yuklanib keshda saqlanadi (har kadrda qayta o'qilmaydi) — bu, `--skip` argumenti bilan birga, real-time videoni sezilarli tezlashtiradi va interfeysning "qotib qolishi"ning oldini oladi.

---

## 📈 Dataset

**FER2013** — Facial Expression Recognition dataset, 35,887 ta grayscale rasm (48x48 piksel), 7 ta kayfiyat sinfi.

### 📊 Sinflar taqsimoti

Class Distribution

⚠️ Dataset balanslangan emas — `happy` sinfida eng ko'p (~~7000), `disgust` da eng kam (~~500) rasmlar bor. Bu modelning `disgust` ni yaxshi o'rganmasligiga olib keladi, lekin augmentation orqali ta'sirini kamaytirdik.

### 🖼️ Namuna rasmlar

Sample Images

### 🧬 Mean Image — har bir kayfiyatning o'rtacha tasviri

Mean Images

Mean image kuzatishlari:

- 😄 **Happy** — og'iz atrofida kulgu izlari aniq ko'rinadi
- 😲 **Surprise** — ko'zlar va og'iz keng ochiq
- 😠😢😐 **Angry/Sad/Neutral** — bir-biriga juda o'xshash (shuning uchun model ham ularni aralashtiradi)
- 🤢 **Disgust** — rasmlar kam bo'lgani uchun "shovqinli" ko'rinadi

**Dataset manbai:** [FER2013 - Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)

---

## 🧪 Testlar

Loyhada `pytest` orqali avtomatik testlar mavjud:

```bash
pytest tests/ -v
```

Tests Passing

Testlar quyidagilarni qamrab oladi:

- 🧹 `**test_preprocessing.py**` — rasm tayyorlash funksiyalari
  - To'g'ri shape (1, 48, 48, 1)
  - Normalizatsiya [0, 1] oralig'ida
  - Grayscale va rangli rasmlar bilan ishlash
  - Sinflar alifbo tartibida
- 🧠 `**test_model.py**` — model arxitekturasi
  - To'g'ri kirish/chiqish shape'lari
  - Layer'lar mavjudligi
  - Kompilyatsiya muvaffaqiyatli o'tishi
  - O'rgatiluvchi parametrlar mavjudligi

---

## 🛠️ Texnologiyalar


| Kategoriya          | Texnologiya              |
| ------------------- | ------------------------ |
| 🐍 Til              | Python 3.10              |
| 🧠 Deep Learning    | TensorFlow / Keras       |
| 👁️ Computer Vision | OpenCV (Haar Cascade)    |
| 🔢 Data             | NumPy, Pillow            |
| 📊 Vizualizatsiya   | Matplotlib, scikit-learn |
| 🧪 Testing          | pytest                   |
| ☁️ Training         | Google Colab (T4 GPU)    |


---

## 💡 O'rganilgan saboqlar

Bu loyha quyidagi mavzularni o'rganishga yordam berdi:

1. 🔗 **End-to-end ML pipeline** — datadan deploymentgacha
2. 🧠 **CNN arxitekturasi** — Conv2D, BatchNorm, Dropout, Pooling
3. 🔄 **Data augmentation** — rasm o'zgartirishlari modelni mustahkamroq qiladi
4. ☁️ **Transfer between environments** — Colab'da o'qitish, lokalda inference
5. 🧩 **Modular code design** — arxitektura va og'irliklarni alohida saqlash versiya muammolarini hal qiladi
6. 🎥 **Real-time inference** — OpenCV va webcam bilan ishlash
7. ✅ **Testing** — ML loyhalarda ham unit testlar muhim


---

## 📄 Litsenziya

MIT License — bemalol ishlatishingiz mumkin.

---

## 🙏 Minnatdorchilik

- **FER2013 dataset** — Pierre-Luc Carrier va Aaron Courville
- **TensorFlow va Keras** jamoasi
- **OpenCV** kontributorlari

---

⭐ Agar loyha foydali bo'lsa, star bering!