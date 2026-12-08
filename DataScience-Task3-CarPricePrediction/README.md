# Used Car Price Prediction

A supervised machine learning project for estimating used car selling prices from historical vehicle data. The project compares a linear regression baseline against a Random Forest regressor to assess whether nonlinear modeling improves prediction performance.

Developed as part of the Data Science Internship at Oasis Infobyte (Task 3).

## 1. Problem Statement

Pricing a used vehicle is a multivariable regression problem. Factors such as manufacturing year, brand, kilometers driven, fuel type, transmission and ownership history contribute to differences in resale value.

The objective is to build a reproducible machine learning pipeline that estimates vehicle selling prices, evaluates prediction errors and identifies the features that contribute most to model performance.

## 2. Dataset

The project uses the [Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho), available on Kaggle.

<table>
  <thead>
    <tr>
      <th>Attribute</th>
      <th>Details</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Data source</td>
      <td>CarDekho</td>
    </tr>
    <tr>
      <td>File format</td>
      <td>CSV</td>
    </tr>
    <tr>
      <td>Target variable</td>
      <td><code>selling_price</code></td>
    </tr>
    <tr>
      <td>Target unit</td>
      <td>INR</td>
    </tr>
    <tr>
      <td>Learning task</td>
      <td>Supervised regression</td>
    </tr>
  </tbody>
</table>

### Data Dictionary

<table>
  <thead>
    <tr>
      <th>Variable</th>
      <th>Type</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>name</code></td>
      <td>Categorical</td>
      <td>Vehicle name and model</td>
    </tr>
    <tr>
      <td><code>year</code></td>
      <td>Numerical</td>
      <td>Manufacturing year</td>
    </tr>
    <tr>
      <td><code>selling_price</code></td>
      <td>Numerical</td>
      <td>Recorded selling price</td>
    </tr>
    <tr>
      <td><code>km_driven</code></td>
      <td>Numerical</td>
      <td>Total distance driven in kilometers</td>
    </tr>
    <tr>
      <td><code>fuel</code></td>
      <td>Categorical</td>
      <td>Fuel type</td>
    </tr>
    <tr>
      <td><code>seller_type</code></td>
      <td>Categorical</td>
      <td>Seller classification</td>
    </tr>
    <tr>
      <td><code>transmission</code></td>
      <td>Categorical</td>
      <td>Transmission type</td>
    </tr>
    <tr>
      <td><code>owner</code></td>
      <td>Categorical</td>
      <td>Vehicle ownership history</td>
    </tr>
  </tbody>
</table>

The dataset is downloaded separately from its original source to maintain clear data provenance.

## 3. Methodology

### Data Preparation

The preprocessing stage addresses data quality issues before model training:

- Standardization of column names and categorical values.
- Removal of duplicate records.
- Conversion of numerical variables to appropriate data types.
- Identification of missing and invalid values.
- Removal of records with missing or non-positive selling prices.

Missing numerical features are handled using median imputation, while missing categorical features are handled using most-frequent imputation.

Imputation and encoding are fitted on the training data through a scikit-learn pipeline to prevent information leakage from the test set.

### Feature Engineering

Two additional features are derived from the original dataset.

<table>
  <thead>
    <tr>
      <th>Feature</th>
      <th>Transformation</th>
      <th>Rationale</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>car_age</code></td>
      <td>Reference year − manufacturing year</td>
      <td>Represents vehicle age and potential depreciation</td>
    </tr>
    <tr>
      <td><code>brand</code></td>
      <td>Extracted from the vehicle name</td>
      <td>Captures brand-related pricing differences</td>
    </tr>
  </tbody>
</table>

A fixed reference year of 2026 is used for reproducibility. Since the dataset does not contain transaction dates, this feature is a transformation of manufacturing year rather than the actual age at the time of sale.

Categorical variables are transformed using One-Hot Encoding with unknown-category handling.

### Exploratory Data Analysis

The exploratory analysis examines price distributions, vehicle characteristics and relationships between numerical variables.

<table>
  <thead>
    <tr>
      <th>Analysis</th>
      <th>Purpose</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Selling price distribution</td>
      <td>Assess skewness and variation in vehicle prices</td>
    </tr>
    <tr>
      <td>Price by fuel type</td>
      <td>Compare price distributions across fuel categories</td>
    </tr>
    <tr>
      <td>Price against vehicle age</td>
      <td>Examine age-related pricing patterns</td>
    </tr>
    <tr>
      <td>Correlation matrix</td>
      <td>Assess linear relationships between numerical variables</td>
    </tr>
    <tr>
      <td>Brand distribution</td>
      <td>Identify the representation of manufacturers</td>
    </tr>
  </tbody>
</table>

The analysis and corresponding observations are documented in the Jupyter Notebook.

## 4. Model Development

Two regression models are evaluated using the same training and testing partitions.

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Purpose</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Linear Regression</td>
      <td>Establish an interpretable baseline</td>
    </tr>
    <tr>
      <td>Random Forest Regressor</td>
      <td>Capture nonlinear relationships and feature interactions</td>
    </tr>
  </tbody>
</table>

Linear Regression provides a reference point for evaluating whether a more complex ensemble model offers a meaningful improvement in predictive performance.

### Experimental Configuration

<table>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Training split</td>
      <td>80%</td>
    </tr>
    <tr>
      <td>Testing split</td>
      <td>20%</td>
    </tr>
    <tr>
      <td>Random seed</td>
      <td>42</td>
    </tr>
    <tr>
      <td>Numerical imputation</td>
      <td>Median</td>
    </tr>
    <tr>
      <td>Categorical imputation</td>
      <td>Most frequent</td>
    </tr>
    <tr>
      <td>Categorical encoding</td>
      <td>One-Hot Encoding</td>
    </tr>
    <tr>
      <td>Random Forest trees</td>
      <td>200</td>
    </tr>
    <tr>
      <td>Model comparison criterion</td>
      <td>RMSE</td>
    </tr>
  </tbody>
</table>

Preprocessing and model estimation are combined into a single pipeline to ensure consistent transformations during training and inference.

## 5. Model Evaluation

Model performance is assessed using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and the coefficient of determination (R²).

MAE represents the average absolute prediction error in INR. RMSE places a greater penalty on large prediction errors, while R² measures performance relative to a constant mean prediction.

### Experimental Results

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th align="right">MAE (INR)</th>
      <th align="right">RMSE (INR)</th>
      <th align="right">R²</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Linear Regression</td>
      <td align="right">206,368.40</td>
      <td align="right">431,734.10</td>
      <td align="right">0.4214</td>
    </tr>
    <tr>
      <td><strong>Random Forest Regressor</strong></td>
      <td align="right"><strong>158,350.56</strong></td>
      <td align="right"><strong>365,790.57</strong></td>
      <td align="right"><strong>0.5846</strong></td>
    </tr>
  </tbody>
</table>

Results will be populated after notebook execution.

The preferred model is identified by its holdout RMSE, with MAE and R² used as supporting metrics. Since the same holdout set is used for model comparison, these results should not be interpreted as an independent estimate of the selected model's final generalization performance.

Evaluation results are exported to `outputs/model_results.csv`.

### Prediction Diagnostics

An actual-versus-predicted price plot is used to examine prediction quality and identify substantial deviations between estimated and observed selling prices.

![Actual vs Predicted Prices](outputs/07_actual_vs_predicted.png)

## 6. Feature Importance

Permutation importance is used to evaluate the contribution of individual input features to the selected model.

The method measures the increase in prediction error when the values of a feature are randomly shuffled while the remaining features are unchanged.

![Feature Importance](outputs/08_feature_importance.png)

Feature importance reflects predictive contribution rather than a causal relationship with vehicle prices.

## 7. Project Structure

```text
DataScience-Task3-CarPricePrediction/
│
├── dataset/
│   └── car_data.csv
│
├── models/
│   └── car_price_model.joblib
│
├── outputs/
│   ├── 01_price_distribution.png
│   ├── 02_price_vs_fuel.png
│   ├── 03_price_vs_age.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_top_car_brands.png
│   ├── 06_model_comparison.png
│   ├── 07_actual_vs_predicted.png
│   ├── 08_feature_importance.png
│   ├── model_results.csv
│   └── feature_importance.csv
│
├── CarPricePrediction.ipynb
├── requirements.txt
└── README.md
```

The notebook generates the analysis outputs and serialized model artifact during execution.

## 8. Reproducing the Experiment

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/OIBSIP.git

cd OIBSIP/DataScience-Task3-CarPricePrediction
```

### Set up the environment

Create a dedicated Python environment.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

Install the project dependencies.

```bash
python -m pip install -r requirements.txt
```

### Prepare the dataset

Download `CAR DETAILS FROM CAR DEKHO.csv` from the original Kaggle dataset.

Rename the file to `car_data.csv` and place it at:

```text
dataset/car_data.csv
```

### Run the notebook

```bash
jupyter notebook
```

Open `CarPricePrediction.ipynb` and execute all cells sequentially using the configured Python environment.

## 9. Model Inference

The trained preprocessing and regression pipeline is serialized using Joblib.

The saved artifact contains the selected model, model name, feature configuration and reference year.

Example inference:

```python
import joblib
import pandas as pd

artifact = joblib.load(
    "models/car_price_model.joblib"
)

model = artifact["model"]
reference_year = artifact["reference_year"]

vehicle = pd.DataFrame([{
    "car_age": reference_year - 2017,
    "km_driven": 50000,
    "brand": "maruti",
    "fuel": "petrol",
    "seller_type": "individual",
    "transmission": "manual",
    "owner": "first owner"
}])

prediction = model.predict(vehicle)[0]

print(f"Estimated selling price: INR {prediction:,.2f}")
```

Only load serialized model files from trusted sources.

## 10. Limitations

- Historical vehicle prices may not reflect current market conditions.
- Important valuation factors such as accident history, service records and physical condition are unavailable.
- Brand-level features do not fully capture differences between individual vehicle models and variants.
- Fuel efficiency is not available in the selected dataset; kilometers driven represents vehicle usage rather than fuel economy.
- A random train/test split does not establish performance on future market data.
- Additional validation is required before using the model for commercial vehicle valuation.

Potential improvements include cross-validation, hyperparameter optimization, model-level feature extraction and evaluation using more recent vehicle transaction data.

## 11. Technical Stack

<table>
  <thead>
    <tr>
      <th>Component</th>
      <th>Technology</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Programming</td>
      <td>Python</td>
    </tr>
    <tr>
      <td>Data processing</td>
      <td>Pandas, NumPy</td>
    </tr>
    <tr>
      <td>Visualization</td>
      <td>Matplotlib, Seaborn</td>
    </tr>
    <tr>
      <td>Machine learning</td>
      <td>Scikit-learn</td>
    </tr>
    <tr>
      <td>Model persistence</td>
      <td>Joblib</td>
    </tr>
    <tr>
      <td>Development</td>
      <td>Jupyter Notebook, VS Code</td>
    </tr>
    <tr>
      <td>Version control</td>
      <td>Git, GitHub</td>
    </tr>
  </tbody>
</table>

## 12. References

- [CarDekho Vehicle Dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Seaborn Documentation](https://seaborn.pydata.org/)
- [Oasis Infobyte](https://oasisinfobyte.com/)

## Author

**Your Full Name**

Data Science Intern, Oasis Infobyte

- GitHub: https://github.com/PrathameshJadhav05
- LinkedIn: https://www.linkedin.com/in/prathamesh-jadhav-93880a424/
- Project demonstration: Add demo video link

---

Oasis Infobyte Data Science Internship | Task 3 | OIBSIP

