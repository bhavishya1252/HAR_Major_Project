# Human Activity Recognition (HAR) - Major Project

An end-to-end Deep Learning & Computer Vision system that recognizes and classifies human physical activities with **93.38% test accuracy**.

Includes a full-featured **Django Web Dashboard**, **Real-Time Live Camera CV Recognition** (Farneback Optical Flow + HOG/Haar Posture Classifier), **Dataset Sample Evaluator**, **Sensor/Video Upload Classifier**, and **CLI Testing Tools**.

---

## Key Features

- **Deep Learning Sensor Classifier**: 4-layer MLP (`561 -> 256 -> 128 -> 64 -> 6`) trained on UCI HAR smartphone sensor data with pure-NumPy inference (`< 1 ms`).
- **6 Physical Activities Recognized**:
  1. `WALKING`
  2. `WALKING_UPSTAIRS`
  3. `WALKING_DOWNSTAIRS`
  4. `SITTING`
  5. `STANDING`
  6. `LAYING`
- **Real-Time Live Camera & Video AI**: Browser webcam (`WebRTC`) or live video stream analyzed frame-by-frame with bounding-box overlay, optical flow vector, and probability gauges.
- **Dataset Sample Tester**: Interactive evaluator for UCI HAR test samples (full 2,947 local samples or bundled 30 cloud demo samples).
- **File / Video Upload**: Upload UCI HAR 561-feature sensor files (`.txt`, `.csv`) or recorded videos (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) with activity timeline extraction.
- **User Authentication & History**: Register, Login, Logout, and user-specific `ActivityPrediction` database logs.

---

## Project Architecture

```
HAR_Major_Project/
│
├── models/
│   ├── har_model.keras          # Trained Keras model
│   ├── har_weights.npz          # Pure NumPy weights for fast inference
│   └── demo_test_samples.npz    # 30 bundled test samples for cloud deployment
│
├── src/
│   ├── har_predictor.py         # Pure NumPy sensor MLP inference + batch parser
│   ├── video_har.py             # OpenCV optical flow & HOG/Haar CV activity analyzer
│   ├── app.py                   # Interactive CLI prediction tester
│   ├── live_prediction.py       # Desktop OpenCV live camera window
│   ├── pose_test.py             # Webcam human & posture detection diagnostic
│   ├── test_prediction.py       # Single-sample CLI check
│   ├── train_model.py           # Optional Keras training script (requires TensorFlow)
│   └── test_system.py           # End-to-end integration test suite
│
├── har_website/
│   ├── core/
│   │   ├── models.py            # ActivityPrediction database model
│   │   ├── views.py             # Auth, Dashboard, Live CV API, Upload, History, /health/
│   │   ├── urls.py              # URL routing
│   │   ├── tests.py             # Django unit & integration test suite
│   │   └── templates/core/      # Shared base.html + responsive dark UI templates
│   ├── har_website/
│   │   ├── settings.py          # Dev & production settings (WhiteNoise, env vars, DB URL)
│   │   ├── urls.py
│   │   └── wsgi.py
│   └── manage.py
│
├── requirements.txt             # Production dependencies
├── Procfile                     # PaaS start command (Render / Railway / Heroku)
├── render.yaml                  # One-click Render Blueprint
├── Dockerfile                   # Production container image
└── .python-version              # Python 3.12.8
```

---

## Run Locally

```powershell
.\venv\Scripts\python.exe har_website/manage.py migrate
.\venv\Scripts\python.exe har_website/manage.py runserver
```

Open **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)** and register a new account (or log in locally with `admin` / `admin123`).

### Run Tests

```powershell
.\venv\Scripts\python.exe har_website/manage.py test core
.\venv\Scripts\python.exe src/test_system.py
```

---

## Cloud Deployment

This repository is ready for one-click deployment on **Render**, **Railway**, or **Docker**:

### Option A: Vercel (Serverless + Mobile HTTPS Live Camera)
1. Push your repo to GitHub.
2. Go to [vercel.com/new](https://vercel.com/new) and import `bhavishya1252/HAR_Major_Project`.
3. Vercel automatically detects `vercel.json` and `api/index.py`.
4. Add environment variable `SECRET_KEY` (and optional `DATABASE_URL` from Neon/Supabase Postgres for permanent accounts & history across cold starts).
5. Click **Deploy** — open the `https://*.vercel.app` link on your **mobile phone** anywhere!

### Option B: Render (Blueprint via `render.yaml`)
1. Push your repo to GitHub.
2. In Render Dashboard, click **New + -> Blueprint** and select `bhavishya1252/HAR_Major_Project`.
3. Render automatically reads `render.yaml`, builds with `requirements.txt`, runs `collectstatic` + `migrate`, and starts Gunicorn with health check at `/health/`.

### Option B: Railway / Heroku (`Procfile`)
- Connect the GitHub repo; `Procfile` runs migrations, `collectstatic`, and starts `gunicorn --chdir har_website har_website.wsgi:application`.
- Set environment variables: `DEBUG=False`, `SECRET_KEY=<strong-random-key>`.

### Option C: Docker
```bash
docker build -t har-app .
docker run -p 8000:8000 -e SECRET_KEY="change-me" har-app
```

---

## Model Performance

| Metric | Score |
|---|---|
| **Test Accuracy** | **93.38%** (2,947 UCI HAR test samples) |
| **Input Shape** | 561 features |
| **Output Classes** | 6 classes |
| **Inference Latency** | < 1 ms (NumPy Engine) |
