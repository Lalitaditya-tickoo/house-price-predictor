notepad README.md

```



Paste this, save and close:

```

\# 🏠 House Price Predictor



An end-to-end Machine Learning project that predicts house prices using multiple regression models with a Streamlit web interface for real-time predictions.



!\[Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge\&logo=python\&logoColor=white)

!\[scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange?style=for-the-badge\&logo=scikit-learn\&logoColor=white)

!\[Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red?style=for-the-badge\&logo=streamlit\&logoColor=white)



\---



\## Demo



!\[Streamlit App Demo](plots/app\_screenshot.png)



\---



\## Model Results



| Model | R2 Score | MAE | RMSE |

|-------|----------|-----|------|

| Linear Regression | 0.5758 | $53,320 | $74,558 |

| Ridge Regression | 0.5758 | $53,319 | $74,556 |

| Lasso Regression | 0.5758 | $53,320 | $74,557 |

| Random Forest | 0.8021 | $33,192 | $50,921 |

| \*\*Gradient Boosting\*\* | \*\*0.8293\*\* | \*\*$31,402\*\* | \*\*$47,302\*\* |



\### Exploratory Data Analysis

!\[EDA](plots/eda\_analysis.png)



\### Model Performance Comparison

!\[Model Comparison](plots/model\_comparison.png)



\### Feature Importance

!\[Feature Importance](plots/feature\_importance.png)



\---



\## Tech Stack



\- \*\*Language:\*\* Python 3.8+

\- \*\*ML:\*\* scikit-learn (Random Forest, Gradient Boosting, Linear/Ridge/Lasso)

\- \*\*Web App:\*\* Streamlit

\- \*\*Data:\*\* pandas, NumPy

\- \*\*Visualization:\*\* matplotlib, seaborn

\- \*\*Model Persistence:\*\* joblib



\---



\## Project Structure

```

house-price-predictor/

├── app.py                  # Streamlit web application

├── src/

│   ├── \_\_init\_\_.py

│   └── train.py            # Model training pipeline

├── models/                 # Saved models (generated)

├── plots/                  # Visualizations (generated)

├── requirements.txt

├── .gitignore

└── README.md

```



\---



\## How to Run



1\. Clone the repository

```

git clone https://github.com/Lalitaditya-tickoo/house-price-predictor.git

cd house-price-predictor

```



2\. Install dependencies

```

pip install -r requirements.txt

```



3\. Train the model

```

python src/train.py

```



4\. Launch the web app

```

streamlit run app.py

```



\---



\## Key Findings



\- Median Income is the strongest predictor of house prices

\- Geographic location significantly impacts prices — coastal areas cost more

\- Gradient Boosting outperforms all other models with R2 = 0.8293

\- Non-linear models capture complex relationships that linear regression misses



\---



\## What I Learned



\- Building end-to-end ML pipelines from data loading to deployment

\- Comparing multiple regression models with cross-validation

\- Feature scaling and engineering for regression tasks

\- Building interactive web apps with Streamlit

\- Model persistence with joblib for production deployment



\---



\## Author



\*\*Lalitaditya Tickoo\*\*



\*Built as part of my Machine Learning portfolio | 2026\*

