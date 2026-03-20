# SentinelX Anomaly Intelligence Platform

Run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Supported dataset styles
- CICIDS2017 / intrusion CSVs with `Label`
- KDD / NSL-KDD style datasets
- Time-series anomaly CSVs with `timestamp`, `value`, `predicted`, `is_anomaly`
- Fraud / structured anomaly datasets with `class`, `target`, `label`, or `is_anomaly`

## Key features
- Automatic label detection and mapping
- Professional enterprise dashboard
- SVM + XGBoost + Autoencoder weighted ensemble
- SHAP explainability
- Real-time streaming replay
- Exportable predictions and experiment summary

## Important note
The app is adaptive, but not every random CSV in the world is a valid anomaly dataset.
For best results, use datasets with a compatible label column and meaningful structured features.
