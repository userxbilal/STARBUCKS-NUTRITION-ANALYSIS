# Starbucks Nutrition Analysis Using Decision Tree

A Streamlit dashboard for exploring Starbucks drink nutrition and estimating calories
with a Decision Tree Regressor. University Machine Learning project.

## Objectives
- Explore the nutritional values of Starbucks drinks.
- Compare calories, sugar and fat across drinks and categories.
- Train and honestly evaluate a calorie prediction model.

## Technologies
Python, Pandas, NumPy, Scikit-learn, Streamlit, Matplotlib, Seaborn, Joblib.

## Features
- Overview, nutrition explorer and calorie prediction
- Charts: highest and lowest calories, categories, sugar, fat, distribution
- Model performance and dataset preview

## Machine learning algorithm
A **Decision Tree Regressor** splits the data using yes/no questions (for example,
"is sodium above a certain value?"). The average calories in the final group is the
prediction. The tree uses `max_depth=10`, `min_samples_leaf=2` and `random_state=42`.

- **Target:** calories
- **Inputs:** category, beverage, preparation, sodium, cholesterol, caffeine
- **Excluded to avoid target leakage:** fat, carbohydrates, sugars, fibre and protein,
  because calories are largely calculated from them
- **Preprocessing:** median or most-frequent imputation and one-hot encoding in a Pipeline
- **Split:** 80% training, 20% testing

## Evaluation metrics
| Metric | Meaning | Better |
|---|---|---|
| MAE | Average size of the error, in calories | Lower |
| MSE | Average squared error; punishes big mistakes | Lower |
| RMSE | Square root of MSE, in calories | Lower |
| R² | Share of calorie variation explained | Closer to 1 |

A second check (grouped cross-validation) hides every size of a drink during training.

## Dataset
1. Open https://www.kaggle.com/datasets/starbucks/starbucks-menu and sign in.
2. Download the data and unzip it.
3. Take `starbucks_drinkMenu_expanded.csv` (242 rows, 18 columns).
4. Rename it to `starbucks.csv` and put it in the `data` folder.

## Project structure
```
starbucks-nutrition-analysis/
├── app.py                 # Streamlit interface
├── model.py               # Data cleaning and model
├── requirements.txt       # Libraries
├── README.md              # Documentation
├── .gitignore             # Files Git should skip
├── .streamlit/config.toml # Colour theme
└── data/starbucks.csv     # Downloaded from Kaggle
```

## Installation and running locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Optional: `python model.py` prints the scores and saves `model.joblib`.
The app trains its own model, so it does not need that file.

## Deploy on Streamlit Community Cloud
1. Push this folder, including `data/starbucks.csv`, to GitHub.
2. Sign in at https://share.streamlit.io with GitHub.
3. Choose **Create app**, then deploy from an existing repository.
4. Select the repository, branch `main` and main file `app.py`.
5. Click **Deploy**.

## Limitations
The dataset is small and old. Predictions are estimates, not verified nutrition facts.
This is a student project and is not affiliated with Starbucks.
