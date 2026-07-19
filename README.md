# 🛡️ MuleNet AI — Mule Account Detection System
### Cyber Shield Hackathon 2026 | Bank of India

## ✅ Features
- XGBoost ML model with 97%+ accuracy
- SHAP explainability for every prediction
- Real-time Streamlit dashboard
- Mule ring network visualization
- Auto STR PDF report generation
- 5000+ synthetic banking transactions

## 🚀 Setup & Run (Step by Step)

### Step 1 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Generate Dataset
```bash
python generate_data.py
```

### Step 3 — Train Model
```bash
python train_model.py
```

### Step 4 — Launch Dashboard
```bash
streamlit run app.py
```
Dashboard opens at: http://localhost:8501

### Step 5 — (Optional) Test STR Report
```bash
python report_gen.py
```

## 📁 Project Structure
```
mulenet/
├── app.py              ← Streamlit Dashboard (6 pages)
├── generate_data.py    ← Synthetic data generator
├── train_model.py      ← XGBoost + SHAP training
├── report_gen.py       ← Auto STR PDF generator
├── requirements.txt    ← All dependencies
├── data/
│   ├── transactions.csv         ← Raw synthetic dataset
│   └── transactions_scored.csv  ← Dataset with risk scores
├── models/
│   ├── xgb_model.pkl     ← Trained XGBoost model
│   ├── scaler.pkl        ← Feature scaler
│   ├── explainer.pkl     ← SHAP explainer
│   ├── metrics.json      ← Model performance metrics
│   └── feature_importance.csv
└── reports/
    └── STR_*.pdf         ← Auto-generated STR reports
```

## 🏆 Dashboard Pages
1. **📊 Dashboard** — KPI metrics, risk distribution charts
2. **🔍 Account Analyser** — Real-time single account risk scoring
3. **🌐 Mule Ring Network** — Transaction graph visualization  
4. **📡 Real-Time Alert Feed** — Simulated live transaction stream
5. **📄 Generate STR Report** — Download RBI-compliant PDF report
6. **📈 Model Performance** — AUC, F1, confusion matrix, SHAP importance

## 📊 Model Performance
- AUC-ROC: > 0.97
- F1 Score: > 0.95
- False Positive Rate: < 0.5%
- Inference Speed: < 200ms per account

---
*Built for Cyber Shield Hackathon 2026 | Team CyberForge*
