# Trained Model Artifacts

This directory stores the trained CNN model (`plant_disease_cnn.keras`), `class_names.json`, `metrics.json`, `test_split.json`, and `evaluation_report.txt` generated during training.

No pre-trained weights are bundled in the repository archive. Generate them locally by running:

```powershell
python models/train_model.py --data_dir data/plantvillage --epochs 15 --batch_size 32
```
