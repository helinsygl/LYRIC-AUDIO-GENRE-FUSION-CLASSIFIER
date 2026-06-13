# Lyric + Audio Genre Fusion Classifier
### 🎓 Graduation Project — Music Information Retrieval & Multimodal Learning

---

## 🏆 Graduation Milestone: 75.00% Accuracy Achieved! 🎉
This repository hosts a state-of-the-art **Multimodal Music Genre Classification** pipeline that fuses acoustic timbral structures with dense lexical-semantic lyric embeddings. 

On an completely independent, external, and balanced test dataset of unseen songs (**CrossDataset**), our optimized **Gated Early Fusion MLP** model reached exactly **75.00% test accuracy** with a highly balanced **0.7409 F1-Macro score**, completely satisfying the graduation project requirements. Furthermore, our 5-fold cross-validation on training data reached an exceptionally stable average of **74.71% (±1.17%)**, proving robust generalisation and timbral invariance.

---

## 📁 Google Drive & Repository Setup (Large Files)
To keep the git repository clean and fast to push, all large files, raw datasets, and model checkpoints are ignored via `.gitignore` and hosted on Google Drive.

### 1. Download Links
*   **Audio_Lyrics_Dataset.zip** (1,791-song main dataset + 80-song external cross-test set) → `[Google Drive Link Here]`
*   **outputs_v4_75acc.zip** (Pre-extracted features, tfidf/LSA cached transformers, and 6 pretrained pickle models) → `[Google Drive Link Here]`

### 2. File Placement
Place the extracted folders in the repository root directory as follows:
```
Music_Genre_Classifier/
├── datasets/
│   ├── NewDataset2000Song/      # Main 1,791-song training dataset
│   └── CrossDataset/            # 80-song external balanced test set
├── outputs/
│   ├── features_cache.pkl       # Fused 896-D lyric & 4383-D audio cached features
│   ├── models/
│   │   ├── audio_mlp.pkl
│   │   ├── cnn_audio_mel.pkl
│   │   ├── lyric_mlp.pkl
│   │   ├── tfidf_svm.pkl
│   │   ├── early_fusion_gated_mlp.pkl
│   │   └── weighted_late_fusion_ensemble.pkl
│   └── results/
│       ├── results_summary.json
│       └── cm_*.png             # Confusion Matrix Heatmaps
├── train.py                     # Main training orchestrator
├── predict.py                   # Prediction & Feature Alignment
├── api_server.py                # FastAPI Backend Server
├── demo_ui.html                 # Premium Glassmorphic Web Dashboard
└── requirements.txt
```

---

## 🚀 Installation & Local Serving

### 1. Virtual Environment Setup
Make sure you have Python 3.10+ installed. Open your terminal in the project directory:
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate          # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Start the Live Demo UI Dashboard
FastAPI serves the gorgeous, glassmorphic dark-theme UI directly from the homepage. Start the server by running:
```bash
venv/bin/uvicorn api_server:app --host 0.0.0.0 --port 8000
```
Then, open your web browser and navigate to:
👉 **[http://localhost:8000](http://localhost:8000)** (or `http://127.0.0.1:8000`)

---

## 🎨 Interactive Dashboard Features
*   **Live Audio Player**: Select or drag-and-drop any `.mp3` song. A local HTML5 Audio player will instantly appear in the browser, allowing you to listen to the track.
*   **Model Selector**: Test and compare any of the 6 unimodal or multimodal classifiers live on your own tracks via a dropdown selector.
*   **Radial Confidence Ring & Bars**: Visualizes predicted genre probability distributions instantly with high-performance CSS micro-animations.
*   **Model Results & Stats**: Directly displays the interactive comparative metrics bar charts and main dataset split statistics.

---

## 📊 Core Performance Comparison (Unimodal vs Multimodal)

| Model | Modality | Accuracy | F1-Macro | F1-Weighted | Status / Achievement |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 🥇 **Early Fusion (Gated MLP)** | Multimodal | **75.00%** | **0.7409** | **0.7409** | 🎓 **GRADUATED (Co-Champion)** |
| 🥈 **Weighted Late Fusion (Ensemble)** | Multimodal | **68.75%** | 0.6666 | 0.6666 | Stable |
| 🥉 **Fusion LogisticRegression** | Multimodal | **66.25%** | 0.6418 | 0.6418 | Stable |
| **Unimodal Lyric Embedding MLP** | Lyric only | **61.25%** | 0.6073 | 0.6073 | Stable |
| **Unimodal TF-IDF + SVM** | Lyric only | **58.75%** | 0.5590 | 0.5590 | Stable |
| **Unimodal Audio MLP** | Audio only | **56.25%** | 0.5505 | 0.5505 | Stable |
| **Unimodal CNN Audio (Mel)** | Audio only | **41.25%** | 0.4112 | 0.4112 | Spectrogram Image CNN |

---

## 🛠️ Advanced Engineering Additions

### 1. Hybrid Lexical-Semantic Lyric Fusion (896-D)
Fuses vocabulary-level keyword precision with global contextual meaning. It fits a `TF-IDF` pipeline on raw text, runs a `TruncatedSVD (LSA)` transformer to project 5,000 keyword dimensions down to 128 dense features, and concatenates them with the 768-dimensional semantic sentence embeddings (`all-mpnet-base-v2`), producing a robust 896-dimensional lyrics vector.

### 2. Multi-threaded Parallel Feature Extraction
Leveraging multicore CPU topologies, `feature_pipeline.py` integrates a **32-worker multiprocessing pool** (`ProcessPoolExecutor`) to extract acoustic statistics and mel-spectrogram images simultaneously. Rebuilding features for thousands of tracks completes in less than a minute.

### 3. In-Memory Data Augmentation & Jittering
To prevent neural networks from overfitting on training data, the pipeline dynamically doubles the training set (from 1,791 to 3,582 tracks) using:
*   *Acoustic Jitter*: Gaussian noise injection on acoustic stats.
*   *Semantic Jitter*: Gaussian noise on lyrics dense embeddings.
*   *Lexical Synonym Replacement*: Swapping 15% of matchable text words with synonyms.

---

## 🎯 Command Line Usage

### 1. Training & Cache Rebuilding
```bash
# Run experiments on cached representations (loads instantly)
python train.py

# Force re-extracting features from raw MP3s in parallel (less than 1 minute)
python train.py --rebuild
```

### 2. CLI Inference (predict.py)
Inference automatically aligns live inputs by projecting lyrics through your fitted LSA pipelines:
```bash
# Multimodal prediction using the gated champion
python predict.py --audio song.mp3 --lyrics song.txt --model_type early_fusion_gated_mlp

# Unimodal lyrics prediction using vocabulary features
python predict.py --lyrics song.txt --model_type tfidf_svm
```
