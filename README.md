# California Housing Price Regression

End-to-end regression workflow on the California Housing dataset (`housing.csv`, 20,640 districts, 10 columns) in `california_housing.ipynb`.

## Workflow
- **Data & EDA:** Missing-value audit (`total_bedrooms`), histograms, California population/price scatter map, and correlation analysis.
- **Splitting:** 80/20 `StratifiedShuffleSplit` on `income_cat` (16,512 train, 4,128 test), exporting `input.csv`.
- **Preprocessing:** `ColumnTransformer` combining a numeric `Pipeline` (`SimpleImputer(strategy="median")` + `StandardScaler`) and `OneHotEncoder(handle_unknown="ignore")` for `ocean_proximity`.
- **Modeling & Export:** Trained `LinearRegression`, `DecisionTreeRegressor`, and `RandomForestRegressor`, saved artifacts with `joblib`, and exported predictions to `output.csv`.
