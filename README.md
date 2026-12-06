# Face Recognition-Based Door Entry System 🚪🧠

## 🌍EN

### Overview
A prototype face recognition system for door access control. Faces are detected with **MTCNN**,
turned into 512-dimensional **FaceNet** embeddings, and compared with the stored embeddings of
registered users using **cosine distance**. It works on a webcam stream, a video file or a single
image, and includes a small **PostgreSQL** user database (with bcrypt-hashed ID numbers and
passwords).

> **Project context:** Built in Feb–May 2025 as a prototype. It is not a production access-control
> system (see *Known limitations*).

⚠️ Privacy Notice: Real user data (images, names, ID numbers) is not included in this repository.
Face images, embeddings and your `labels.json` / `.env` are git-ignored. Add your own data locally.

### Technologies Used
Python · OpenCV · MTCNN (face detection) · FaceNet via keras-facenet (face embeddings) ·
Keras & TensorFlow · SciPy · PostgreSQL (psycopg2) · bcrypt

### Features
- Face recognition from a webcam (default), a video file or an image, with names drawn on the frame
- Per-user FaceNet embeddings for fast comparison (no retraining needed to add a person)
- Configurable recognition threshold (cosine distance)
- Data augmentation script to create extra training images (rotation, brightness, zoom, flip)
- PostgreSQL `users` table with bcrypt-hashed ID numbers and passwords, filled from a JSON file
- An earlier experiment: a small CNN classifier trained from scratch (`model/`)

### How it works

```mermaid
flowchart LR
    I[Webcam / video / image] --> D[MTCNN<br/>face detection]
    D --> C[Crop + resize<br/>160×160]
    C --> E[FaceNet<br/>512-d embedding]
    E --> S{Cosine distance to<br/>stored embeddings}
    K[(embeddings/<br/>user_id.npy)] --> S
    S -->|below threshold| N[user_id → name<br/>labels.json]
    S -->|otherwise| U[Taninmiyor<br/>unknown]
```

1. **Enrolment:** `embedding.py` detects the face in each image of `<dataset>/<user_id>/`, computes a
   FaceNet embedding per image and saves them to `embeddings/<user_id>.npy`.
2. **Recognition:** `face_recognition.py` detects every face in the frame, computes its embedding and
   finds the closest stored embedding. If its cosine distance is below the threshold (default 0.6),
   the face is labelled with that user's name from `labels.json`; otherwise "Taninmiyor" (unknown).
3. **User database:** `insert_users.py` stores user records in PostgreSQL. Note: recognition currently
   maps `user_id → name` through `labels.json`; it does **not** query the database yet.

### Project structure

| File | Description |
|---|---|
| `config.py` | Settings from `.env` (paths, threshold, DB credentials) and `labels.json` loading |
| `face_recognition/embedding.py` | Builds per-user FaceNet embeddings from the image dataset |
| `face_recognition/face_recognition.py` | Recognition from webcam, video file or image |
| `face_recognition/data_augmentation.py` | Creates augmented copies of the face images |
| `database/connection.py` | PostgreSQL connection (credentials from `.env`) |
| `database/insert_users.py`, `database/main.py` | Insert users from `users.json` (ID number and password hashed with bcrypt) |
| `database/users.json` | Example user records (placeholder data) |
| `schema.sql` | `users` table definition |
| `model/face_recognition_model.py` | Earlier experiment: trains a small CNN classifier (150×150 input) on the image folders |
| `model/predict_face_from_image.py` | Predicts with that CNN classifier |
| `model/model_info.txt` | Notes on the live-camera issue |

### Setup

Requirements: Python 3.10 or 3.11 (TensorFlow 2.15), a webcam for live recognition, PostgreSQL for
the user database.

```bash
git clone https://github.com/Sudenazkaranfil/face-recognition-door-entry-system
cd face-recognition-door-entry-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
cp labels.example.json labels.json
```

### Configuration

| Setting (`.env`) | Default | Meaning |
|---|---|---|
| `FACE_DATASET_DIR` | `face_dataset` | `<dataset>/<user_id>/*.jpg` |
| `EMBEDDINGS_DIR` | `embeddings` | where `<user_id>.npy` files are stored |
| `LABELS_FILE` | `labels.json` | `{"<user_id>": "<name>"}` mapping shown on screen |
| `MAX_COSINE_DISTANCE` | `0.6` | match threshold (lower = stricter) |
| `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT` | – | PostgreSQL connection |

### Usage

Run the commands from the repository root.

**1. Add user images.** One folder per user, named with the user's id:

```
face_dataset/
├── 1/  img1.jpg  img2.jpg  ...
└── 2/  img1.jpg  ...
```

Put the names in `labels.json`, e.g. `{"1": "Alice", "2": "Bob"}`. Optionally create more images:
`python face_recognition/data_augmentation.py --input face_dataset --output augmented_dataset`

**2. Generate embeddings.**

```bash
python face_recognition/embedding.py                     # or --dataset augmented_dataset
```

**3. Recognise faces in an image.**

```bash
python face_recognition/face_recognition.py --source photo.jpg --save result.jpg
```

**4. Recognise faces from the webcam (or a video file).** Press `q` to quit.

```bash
python face_recognition/face_recognition.py                 # webcam 0
python face_recognition/face_recognition.py --source clip.mp4
```

**User database (optional).**

```bash
psql -d face_db -f schema.sql
cd database && python main.py                            # inserts the users from users.json
```

### Screenshots / demo

| Recognition on an image | Live webcam |
|---|---|
| ![Image recognition](docs/screenshots/image_recognition.png) | ![Webcam recognition](docs/screenshots/webcam_recognition.png) |

### Known limitations
- **Live-camera recognition is less reliable than recognition on still images.** During testing,
  results on still images were good, while live-camera recognition had problems that were attributed
  to lighting, resolution and face angle (see `model/model_info.txt`). The following points in the
  code are likely contributors. They are **not fixed or verified yet**:
  - **Colour order:** OpenCV reads frames as BGR, while MTCNN and FaceNet expect RGB. Neither
    enrolment nor recognition converts (`cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`), so both run on
    inputs the models weren't trained on. Fixing it requires regenerating the embeddings.
  - **Low-quality detections:** detections are not filtered by MTCNN's `confidence` or by face size,
    so small or blurry webcam faces are also matched.
  - **Single-image matching:** each face is matched to the single closest stored image with a fairly
    loose threshold (0.6). Averaging each user's embeddings, voting over several frames and tuning the
    threshold on your own data should be more stable.
  - **Speed:** MTCNN + FaceNet run on every frame, which gives a low frame rate on a CPU; processing
    every N-th frame or a downscaled frame would help.
- The user database is not linked to recognition yet (names come from `labels.json`).
- No liveness detection: a printed photo or a screen could be recognised as the person.
- Not evaluated on a held-out test set, so no accuracy figures are reported.

---

## 🌍TR

### Genel Bakış
Kapı giriş kontrolü için geliştirilmiş bir yüz tanıma prototipi. Yüzler **MTCNN** ile tespit edilir,
**FaceNet** ile 512 boyutlu embedding'lere dönüştürülür ve kayıtlı kullanıcıların embedding'leriyle
**kosinüs mesafesi** kullanılarak karşılaştırılır. Web kamerası, video dosyası veya tek bir görüntü
üzerinde çalışır. Kullanıcılar için küçük bir **PostgreSQL** veritabanı içerir (TC kimlik numarası
ve şifreler bcrypt ile hash'lenir).

> **Proje bağlamı:** Şubat–Mayıs 2025 arasında prototip olarak geliştirildi; gerçek bir giriş kontrol
> sistemi olarak kullanıma hazır değildir (bkz. *Bilinen Sınırlamalar*).

⚠️ Gizlilik Uyarısı: Gerçek kullanıcı verileri (görüntüler, isimler, kimlik numaraları) bu depoda yer
almaz. Yüz görüntüleri, embedding'ler, `labels.json` ve `.env` dosyaları git tarafından yok sayılır.

### Kullanılan Teknolojiler
Python · OpenCV · MTCNN · FaceNet (keras-facenet) · Keras & TensorFlow · SciPy · PostgreSQL · bcrypt

### Özellikler
- Web kamerası (varsayılan), video dosyası veya görüntüden yüz tanıma
- Kullanıcı başına FaceNet embedding'leri (yeni kişi eklemek için yeniden eğitim gerekmez)
- Ayarlanabilir tanıma eşiği (kosinüs mesafesi)
- Veri artırma betiği (döndürme, parlaklık, yakınlaştırma, çevirme)
- Kimlik numarası ve şifreleri bcrypt ile hash'lenen PostgreSQL kullanıcı tablosu
- Önceki bir deney: sıfırdan eğitilen küçük bir CNN sınıflandırıcı (`model/`)

### Kurulum ve Kullanım (kısaca)
1. `pip install -r requirements.txt` (Python 3.10 veya 3.11)
2. `.env.example` → `.env`, `labels.example.json` → `labels.json` olarak kopyalayın.
3. Kullanıcı görüntülerini `face_dataset/<kullanici_id>/` klasörlerine koyun.
4. Embedding'leri oluşturun: `python face_recognition/embedding.py`
5. Görüntüden tanıma: `python face_recognition/face_recognition.py --source foto.jpg --save sonuc.jpg`
6. Kameradan tanıma: `python face_recognition/face_recognition.py` (çıkmak için `q`)
7. (İsteğe bağlı) Veritabanı: `psql -d face_db -f schema.sql`, ardından `cd database && python main.py`

Ayrıntılar ve tüm ayarlar için yukarıdaki İngilizce bölüme bakın.

### Bilinen Sınırlamalar
- **Canlı kamerada tanıma, sabit görüntülere göre daha az güvenilir.** Muhtemel nedenler (henüz
  düzeltilmedi ve doğrulanmadı): OpenCV görüntüleri BGR okurken MTCNN ve FaceNet RGB bekler;
  düşük güvenli veya küçük yüz tespitleri elenmez; her yüz tek bir referans görüntüyle ve oldukça
  gevşek bir eşikle (0.6) karşılaştırılır; her karede iki model çalıştığı için CPU'da kare hızı düşüktür.
- Kullanıcı veritabanı henüz tanımaya bağlı değildir (isimler `labels.json` dosyasından gelir).
- Canlılık (liveness) kontrolü yoktur; basılı bir fotoğraf tanınabilir.
- Ayrı bir test setiyle değerlendirilmediği için doğruluk oranı verilmemiştir.
