# TransferIQ — Football Player Market Value Prediction

An end-to-end machine learning and deep learning pipeline that predicts football player market valuations by combining structured match/injury data with unstructured social media sentiment. Built during the **Infosys Springboard Virtual Internship 6.0** (Aug 2025 – Oct 2025).

---

## Overview

Traditional player valuation relies heavily on historical transfer fees and basic box-score statistics. **TransferIQ** integrates multi-source structured and unstructured data across **90,000+ player records** and **22,000+ social media posts**, engineering **39 predictive features** to deliver real-time market value inference through an interactive **Streamlit** dashboard.

### Key Highlights
- **Multi-Source Data Integration:** Combined match event data (StatsBomb Open Data), market/transfer records (Transfermarkt), and social media sentiment (Twitter API).
- **Feature Engineering:** Extracted **39 predictive features** spanning player performance, injury history, market trends, and NLP sentiment polarity.
- **Hybrid Modeling & Tuning:** Architected an **LSTM–XGBoost ensemble** tuned with **KerasTuner** and **RandomizedSearchCV**, achieving a **normalized RMSE of 0.1166**.
- **Interactive Deployment:** Shipped a **Streamlit** dashboard (`TransferIQ`) for real-time player valuation in USD and INR alongside profile and sentiment insights.

---

## Pipeline Architecture

1. **Data Collection (`Week01`):** Ingested player statistics, match events, market valuations, and social media posts.
2. **Preprocessing & Feature Engineering (`Week02`–`Week04`):** Cleaned missing values, normalized player identifiers, and engineered 39 domain-specific features across performance, injury, and market dimensions.
3. **Sentiment Analysis (`Week05`):** Applied NLP preprocessing and sentiment scoring using **NLTK** and **TextBlob** across 22,000+ social posts.
4. **Modeling & Ensembling (`Week06`–`Week08`):**
   - **Multivariate LSTM (TensorFlow / Keras):** Captures temporal dependencies in player performance sequences.
   - **XGBoost Regressor:** Models non-sequential tabular relationships.
   - **Ensemble & Hyperparameter Optimization:** Combined LSTM and XGBoost predictions using **KerasTuner** and **RandomizedSearchCV**, reaching **0.1166 normalized RMSE**.
5. **Deployment (`Deployment Coding/`):** Persisted models with **Joblib** and built the **TransferIQ** Streamlit web application.

---

## Repository Structure

```text
├── Deployment Coding/
│   ├── app.py                                              
│   ├── Player_Market_Value_Prediction_Trained_Dataset_Coding.py
│   └── scripts/
│       └── load_player_features.py
├── Python Codes/
│   ├── Week01_DataCollection.ipynb.ipynb
│   ├── Week02_Preprocessing_Features.ipynb.ipynb
│   ├── Week03_MatchEvents.ipynb.ipynb
│   ├── Week04_PlayerPerformance.ipynb.ipynb
│   ├── Week05_SentimentAnalysis.ipynb.ipynb
│   ├── Week06_LSTM_Univariate.ipynb.ipynb
│   ├── Week07_LSTM_Multivariate_EncoderDecoder.ipynb.ipynb
│   └── Week08_FinalIntegration.ipynb.ipynb
├── Internship Report/
│   ├── AI Transfer IQ.pdf
│   ├── Antony Rojes Corera M - Infosys Springboard 6.0 Internship Report.pdf
│   └── Antony Rojes Corera M - Infosys Springboard 6.0 Internship PPT.pptx
└── Readme.md
```

---

## Tech Stack

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python |
| **Data & NLP** | Pandas, NumPy, Scikit-learn, NLTK, TextBlob |
| **ML & Deep Learning** | TensorFlow / Keras (LSTM), XGBoost, KerasTuner, RandomizedSearchCV |
| **Data Sources** | StatsBomb Open Data, Transfermarkt, Twitter API |
| **Deployment & UI** | Streamlit, Joblib |
| **Development** | Jupyter Notebook, VS Code, Git & GitHub |

---

## Running the Dashboard Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/Infosys-Springboard-6.0-Internship.git
   cd Infosys-Springboard-6.0-Internship
   ```

2. **Install dependencies:**
   ```bash
   pip install streamlit pandas numpy scikit-learn xgboost tensorflow keras-tuner nltk textblob joblib
   ```

3. **Configure dataset path:**
   Update `data_path` in `Deployment Coding/app.py` to point to your local `Player_Market_Value_Prediction_Dataset.csv` file.

4. **Launch Streamlit:**
   ```bash
   streamlit run "Deployment Coding/app.py"
   ```

---

## Author

**Antony Rojes Corera M**  
AI/ML Engineering Intern — Infosys Springboard (Virtual Internship 6.0)  
*August 2025 – October 2025*
