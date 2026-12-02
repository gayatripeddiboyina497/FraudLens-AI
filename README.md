# 🛡️ FraudLens AI
### Explainable Transaction Risk Intelligence

🚀 **Live Demo:** https://fraudlens-ai-demo.streamlit.app/

FraudLens AI is a machine-learning-based transaction risk analysis application built using Python and Streamlit. It analyzes financial transactions and identifies potentially suspicious activity for further investigation.

## Features

- Individual transaction risk analysis
- Batch transaction analysis using CSV uploads
- Machine learning-based risk prediction
- Risk classification: Low, Medium, High, Critical
- Configurable investigation threshold
- Transaction history dashboard
- Risk distribution and investigation status charts
- CSV export of transaction history

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Jupyter Notebook

## Project Structure

```text
FraudLens-AI/
├── models/
│   └── fraudlens_calibrated_model.pkl
├── app.py
├── 01_Fraud_Detection_Investigation.ipynb
└── requirements.txt
```

## Run Locally

1. Clone this repository.
2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
python -m streamlit run app.py
```

## Important Note

The application generates model-based risk predictions. A flagged transaction is not confirmation of fraud; it requires further investigation.

### Dataset

This project uses the **Credit Card Transactions Fraud Detection** dataset from Kaggle by Kartik Shenoy.

**Dataset source:** https://www.kaggle.com/datasets/kartik2112/fraud-detection

To reproduce the notebook analysis:

1. Download the dataset from Kaggle.
2. Extract the files `fraudTrain.csv` and `fraudTest.csv`.
3. Place them in the `data/raw/` folder.
4. Run the Jupyter Notebook.

**Note:** The original dataset files are not included in this repository because of their large file sizes.

## Author

Gayatri Naga Malleswari Peddiboyina
