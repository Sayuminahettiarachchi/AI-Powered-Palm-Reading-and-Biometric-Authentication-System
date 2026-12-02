# Palm Reader AI: Mystic & Academic Edition
**NIBM / Kandy Innovation Centre — Digital Image Processing (ICA 01)**  
*AI-Powered Dual-Palm Reading, 6-Stage OpenCV DIP Pipeline, YOLOv11-Pose Feature Extractor (`palm_yolo_best.pt`) & Context-Aware RAG Chatbot*

---

## 1. Overview & Architecture
This repository contains a complete, end-to-end **AI-Powered Palm Reading and Intelligent Chatbot Application** developed for **In-Class Assessment 01 (Digital Image Processing)**. It provides:
1. **Mobile-First Web Application (PWA)** served directly by FastAPI (`frontend/`) featuring a live camera scanner with hand-guide overlays, animated laser progress bars, neon keypoint line overlays, interactive 6-stage OpenCV DIP laboratory, comparative reading report, and context-aware chatbot.
2. **Native Flutter Mobile Application Project** (`flutter_app/`) connected to the same Python FastAPI backend for Android/iOS/Web execution.
3. **Custom YOLOv11n-Pose Model (`models/palm_yolo_best.pt`)** trained to detect and trace 10 anatomical keypoints `(x, y, conf)` along each of the 4 major palm lines:
   - `heart` (Heart Line / හෘද රේඛාව)
   - `head` (Head Line / ශීර්ෂ රේඛාව)
   - `life` (Life Line / ජීවන රේඛාව)
   - `fate` (Fate Line / දෛව රේඛාව)
4. **6-Stage OpenCV Digital Image Processing Pipeline (`backend/image_processor.py`)**:
   - Stage 01: Aspect-ratio resizing, RGB-to-Grayscale conversion & Min-Max Intensity Normalization
   - Stage 02: Edge-Preserving Noise Reduction (Gaussian Smoothing + Bilateral Filter)
   - Stage 03: Local Contrast Enhancement via **CLAHE** (`clipLimit=3.2, tileGridSize=(8,8)`)
   - Stage 04: Morphological Black-Hat Crease Isolation (`cv2.MORPH_BLACKHAT` + `cv2.MORPH_CLOSE`)
   - Stage 05: Multi-Scale Directional Gradients (**Sobel** + **Canny** hysteresis edge detection)
   - Stage 06: YCrCb + HSV Skin Segmentation & Convex Hull Contour Geometry
5. **Specialized Palmistry LLM via Hybrid RAG (`backend/knowledge_base.py` & `backend/llm_service.py`)**:
   - Uses the official **Google Gemini SDK (`google-genai` >= 2.30.1, `gemini-3.8-flash` / `gemini-4-argon`)** or **OpenAI SDK (`gpt-4o-mini` / `gpt-4o`)** grounded in a curated 8-section Palmistry Knowledge Base (`[KB-*]`).

---

## 2. Project Directory Structure
```text
max/
├── app.py                          # FastAPI Server entry point (REST API + Mobile Web App UI)
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── README.md                       # Setup & execution guide
├── TECHNICAL_REPORT.md             # 5-8 Page Academic Technical Report (Deliverable 08)
├── models/
│   └── palm_yolo_best.pt           # Trained YOLOv11n-Pose model (4 classes, 10 keypoints/line)
├── backend/
│   ├── config.py                   # Runtime & .env API key manager
│   ├── validator.py                # Task 01: Dual-palm format, blur, lighting & hand validation
│   ├── image_processor.py          # Task 02: 6-stage OpenCV DIP & enhancement pipeline
│   ├── feature_extractor.py        # Task 03: YOLOv11-Pose inference, neon spline rendering & geometry
│   ├── knowledge_base.py           # Task 04: Curated Palmistry Knowledge Base & RAG retriever
│   └── llm_service.py              # Task 04 & 05: Gemini/OpenAI RAG report & Context-Aware Chatbot
├── frontend/
│   ├── index.html                  # Mobile-First Web App (PWA)
│   ├── manifest.json               # PWA manifest
│   ├── css/styles.css              # Cosmic Mystic Mobile UI stylesheet
│   ├── js/app.js                   # Frontend state, camera viewfinder & API integration
│   └── assets/
│       ├── cosmic_palm_logo.jpg    # App emblem
│       └── sample_palms/           # 3 Valid Left/Right Test Pairs + 1 Blurry/Dark Error Test Case
└── flutter_app/
    ├── pubspec.yaml                # Flutter mobile dependencies
    └── lib/
        ├── main.dart               # Flutter Mobile UI (5 Tabs)
        └── services/api_service.dart
```

---

## 3. Setup & Execution Steps

### Step 1: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 2: Configure LLM API Key
You can configure your **Google Gemini API Key** (or **OpenAI API Key**) in **either** of two ways:
1. **Directly in the Mobile App UI (Recommended)**: Click the **🔑 API** button in the top navigation bar, paste your Gemini or OpenAI API key, and click **Save API Key & Activate LLM**.
2. **Via `.env` file**: Copy `.env.example` to `.env` and set `GEMINI_API_KEY=your_key_here`.

### Step 3: Start the Application Server
```powershell
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```
Then open **[http://localhost:8000](http://localhost:8000)** in your browser (or on your mobile phone connected to the same Wi-Fi network).

### Step 4: Running the Flutter Mobile App (Optional)
```powershell
cd flutter_app
flutter pub get
flutter run -d chrome
```

---

## 4. Academic & Responsible AI Notice
Palmistry is a traditional cultural and entertainment practice, **not** a scientifically validated method for predicting personality, health, wealth, relationships, or future events. All generated interpretations are explicitly labeled for educational and entertainment purposes only.
