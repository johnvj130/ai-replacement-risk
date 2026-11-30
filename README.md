# AI Impact on Jobs Prediction Using Machine Learning

Predicts **AI_Replacement_Risk** (0 to 1) of a job from 10 input features using three regression models, with a Streamlit web app.

## Files
| File | Purpose |
|------|---------|
| AI_Impact_on_Jobs.csv | Dataset (4,999 records, 11 columns) |
| project.ipynb | Data checks, preprocessing, training, evaluation, graphs |
| app.py | Streamlit app (Dashboard, Prediction, Model Comparison) |
| requirements.txt | Python libraries |

## Method
- Target: `AI_Replacement_Risk`; all other 10 columns are features.
- 3 numerical columns are scaled; 7 categorical columns are one-hot encoded (`ColumnTransformer` + `Pipeline`).
- 80:20 train/test split, `random_state=42`.
- Models: Multiple Linear Regression, Decision Tree Regressor, Random Forest Regressor.
- Metrics: R², MAE, MSE, RMSE.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Open the notebook with `jupyter notebook project.ipynb` (keep the CSV in the same folder).

## Note on results
In this dataset the input columns have almost no relationship with the target (correlations are close to 0), so all three models score around R² ≈ 0. The pipeline is correct; the limitation comes from the data. The app picks the "best" model by highest R².
