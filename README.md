# AgriGuard AI
**AI-Powered Plant Disease Detection and Plant Health Assessment System**  
*Detect Early. Protect Crops. Improve Agriculture.*

## 1. Project Introduction & Problem Statement
Early detection of foliar plant diseases helps reduce crop loss and supports informed agricultural decision-making. AgriGuard AI provides a modular Streamlit application backed by a TensorFlow/Keras Convolutional Neural Network (CNN) and a SQLite database to classify plant leaf conditions from uploaded images and track prediction history and analytics.

## 2. Objectives
- Validate and preprocess uploaded leaf images (`JPG`, `JPEG`, `PNG`).
- Classify plant diseases using a genuine CNN trained on the PlantVillage dataset without fabricated accuracy or hardcoded confidence scores.
- Flag low-confidence predictions as uncertain rather than presenting them as confirmed diagnoses.
- Persist prediction logs in SQLite and visualize trends using Plotly.

## 3. Technology Stack
- **Language:** Python 3.11
- **Frontend:** Streamlit
- **Deep Learning:** TensorFlow / Keras, scikit-learn
- **Image & Data Processing:** Pillow, NumPy, Pandas
- **Visualization:** Plotly
- **Database:** SQLite

## 4. Project Structure
```text
AgriGuard-AI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── pages/
│   ├── home.py
│   ├── detection.py
│   ├── history.py
│   ├── analytics.py
│   └── about.py
├── models/
│   ├── cnn_model.py
│   ├── train_model.py
│   ├── predict.py
│   └── evaluate_model.py
├── database/
│   ├── db.py
│   └── schema.sql
├── utils/
│   ├── preprocessing.py
│   ├── image_validation.py
│   └── helpers.py
├── assets/
│   └── logo.png
├── data/
│   └── README.md
├── trained_model/
│   └── README.md
└── tests/
    ├── test_database.py
    ├── test_preprocessing.py
    └── test_prediction.py
```

## 5. Windows Installation & Setup (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Dataset, Model Training & Evaluation\n\n**Important:** A trained model and the PlantVillage dataset are not bundled with this source ZIP. Actual disease predictions remain unavailable until you provide the dataset and complete training.
1. Place the extracted PlantVillage class folders in `data/plantvillage/` (see `data/README.md`).
2. Train the CNN (uses a stratified 70% train / 15% validation / 15% test split to prevent data leakage):
```powershell
python models/train_model.py --data_dir data/plantvillage --epochs 15 --batch_size 32
```
3. Evaluate on the held-out test split:
```powershell
python models/evaluate_model.py
```

## 7. Running Tests & Application
```powershell
python -m pytest -v
streamlit run app.py
```

## 8. Limitations & Future Scope
- **Dataset Limitations:** PlantVillage consists primarily of single-leaf images captured under controlled conditions; real-world field images with occlusion, complex backgrounds, or lighting shifts may lower accuracy. Always verify uncertain or critical cases with local agricultural extension experts.
- **Future Scope:** Incorporate field datasets (such as PlantDoc), experiment with transfer learning architectures, and add offline/mobile export options.

## 9. Attribution & License
- **Dataset Attribution:** PlantVillage dataset (Hughes & Salathé, 2015, CC0 Public Domain).
- **License:** MIT License for project source code.
