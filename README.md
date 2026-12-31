# FINAL PROJECT | TIME SERIES ECONOMETRICS

<p align="center">
  <img src="./Profile/kelompok7.png" alt="Group 7 Profile" width="60%">
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Georgia&size=22&duration=3000&pause=1000&color=FF9BCB&center=true&vCenter=true&width=600&lines=Welcome+to+Group+7!;Five+minds%2C+one+team!;Turning+Data+into+Meaningful+Insights!" alt="Typing SVG" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ITS-FF9BCB?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Time%20Series%20Econometrics-A9DDF5?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Group%2007-FFB6D9?style=for-the-badge" />
</p>

<p align="center">
  🌷 <i>Five minds, one team, endless possibilities!</i> 🌷
</p>

---

## About Us

We are five seventh semester Statistics students at Institut Teknologi Sepuluh Nopember (ITS), passionate about data analytics, statistical modeling, and data-driven problem-solving.

We enjoy exploring data, discovering meaningful patterns, and also transforming complex information into valuable insights.

---

## Our Team

| Name | Student ID |
|---|:---:|
| Maria Immaculata Dyah Hita Widowati | 5003231027 |
| Adelia Tria Amanda | 5003231038 |
| Auliya Nasywa Hafiyyanti | 5003231068 |
| Artera Dwi Septianingtyas | 5003231118 |
| Kayla Yasmine Hernanda Putri | 5003231147 |

**Lecturer:** Novri Suhermi, S.Si., M.Sc.

---

# DATA ANALYSIS & IMPLEMENTATION

## 1. Research Overview

### 1.1 Research Title

**Transmission of World CPO Prices to Indonesian Bulk Cooking Oil Prices under Price Policies: Does Combining a Transfer Function with Machine Learning Forecast Better?**

This research investigates how changes in international Crude Palm Oil (CPO) prices are transmitted to Indonesian bulk cooking oil prices. It also examines whether combining a Transfer Function model with machine learning methods can improve forecasting accuracy compared with standalone models.

The research focuses on two main objectives:

1. Identifying the magnitude and delay of international CPO price transmission to domestic bulk cooking oil prices, particularly during government price interventions in 2022.
2. Evaluating the forecasting performance of statistical, machine learning, and hybrid models using an ex-ante rolling-origin forecasting framework.

### 1.2 Dataset Description

The study uses monthly observations from April 2017 to October 2026, consisting of 115 observations.

Two CSV files are provided in the `Datasets` directory.

| File | Description | Variables |
|---|---|---|
| `Minyak.csv` | Monthly domestic bulk cooking oil prices and international CPO prices | Y and X_usd |
| `kurs.csv` | USD/IDR exchange-rate data | KURS |

The main variables used in the analysis are:

| Variable | Description | Unit | Source |
|---|---|---|---|
| Y | Indonesian bulk cooking oil price in traditional markets | Rp/kg | `Minyak.csv` |
| X_usd | World CPO price | USD/MT | `Minyak.csv` |
| KURS | Monthly average USD/IDR exchange rate | Rp/USD | `kurs.csv` |
| X | World CPO price converted into rupiah | Rp/kg | Calculated variable |

Because international CPO prices and domestic cooking oil prices use different measurement units, the international price is converted into rupiah per kilogram.

The conversion is performed using:

$$
X_t = \frac{X_{usd,t}\times KURS_t}{1000}
$$

The exchange-rate data originate from the FRED series `CCUSMA02IDM618N` and are stored in the local file `kurs.csv`. This allows the analysis to use the prepared exchange-rate data directly without requiring a new online download during execution.

### 1.3 Research Period and Data Partition

| Dataset | Period | Observations | Purpose |
|---|---|---:|---|
| Training | April 2017 – November 2024 | 92 | Model estimation and development |
| Validation | December 2022 – November 2024 | 24 rolling origins | Model selection and hyperparameter tuning |
| Testing | December 2024 – October 2026 | 23 | Final out-of-sample evaluation |

The validation period is part of the training sample and is not treated as an independent test dataset.

The forecasting framework applies:

- Forecasting horizons of 1 to 6 months.
- Rolling-origin evaluation.
- Model re-estimation at every forecast origin.
- Ex-ante forecasting, where unavailable future CPO prices are estimated using an AR(1) model.
- Final evaluation using the original Rp/kg scale.

---

## 2. Research Workflow

The complete implementation follows six major stages.

| Stage | Description | Main Output |
|---|---|---|
| Stage 0 | Environment setup and configuration | Initialized Python environment |
| Stage 1 | Data loading, currency conversion, and preprocessing | Prepared time series dataset |
| Stage 2 | Descriptive statistics and evaluation functions | Statistical summaries and evaluation functions |
| Stage 3 | Transfer Function identification and estimation | Selected Transfer Function model |
| Stage 4 | Standalone and hybrid forecasting models | Forecast results for all candidate models |
| Stage 5 | Final testing and statistical comparison | Final forecasting performance and model comparison |

The stages must be executed sequentially because subsequent procedures depend on the variables, functions, and model outputs generated in previous stages.

---

# 3. Implementation and Execution Steps

## Stage 0. Environment Setup and Configuration

### 0.1 Install Required Packages

```python
import importlib
import subprocess
import sys

for paket, modul in [
    ('neuralforecast', 'neuralforecast'),
    ('chronos-forecasting', 'chronos'),
    ('arch', 'arch'),
    ('shap', 'shap'),
    ('xgboost', 'xgboost')
]:
    try:
        importlib.import_module(modul)
    except ImportError:
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', paket
        ])
```

### 0.2 Import Libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import scipy.stats as st
from scipy.optimize import minimize_scalar

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor

from xgboost import XGBRegressor

import warnings
import time
import os
```

### 0.3 Define Global Configuration

The data paths, forecasting horizon, validation size, and random seed are defined before the analysis begins.

```python
# Dataset directory
DATA_DIR = 'Datasets'

MINYAK_PATH = os.path.join(
    DATA_DIR, 'Minyak.csv'
)

KURS_PATH = os.path.join(
    DATA_DIR, 'kurs.csv'
)

# Forecasting configuration
SPLIT_RATIO = 0.8
H = 6
N_VAL = 24

# Reproducibility
np.random.seed(42)
```

The main parameters are:

| Parameter | Value | Description |
|---|---:|---|
| `DATA_DIR` | `Datasets` | Directory containing the CSV files |
| `MINYAK_PATH` | `Datasets/Minyak.csv` | Path to the price dataset |
| `KURS_PATH` | `Datasets/kurs.csv` | Path to the exchange-rate dataset |
| `SPLIT_RATIO` | 0.8 | Training proportion |
| `H` | 6 | Maximum forecasting horizon |
| `N_VAL` | 24 | Number of validation rolling origins |
| Random seed | 42 | Reproducibility setting |

A back-transformation function is also defined to convert forecasts of the differenced logarithmic series back into the original price scale.

```python
def back_transform(dlnY_hat, Y_prev):
    return (
        np.asarray(Y_prev)
        * np.exp(np.asarray(dlnY_hat))
    )
```

---

## Stage 1. Data Loading, Currency Conversion, and Preparation

This stage loads the two CSV files from the repository, combines the price and exchange-rate information, and prepares the data for econometric analysis.

### 1.1 Import Raw Price Data

The first dataset contains domestic bulk cooking oil prices and international CPO prices.

```python
df = pd.read_csv(MINYAK_PATH)

df.columns = df.columns.str.strip()
df = df.dropna(how='all')

print("Price dataset shape:", df.shape)
display(df.head())
```

The year column is forward-filled because the original dataset records the year only in the first row of each year. The month names are then converted into numerical values.

```python
COL_YEAR = 'Tahun'
COL_MONTH = 'Bulan'

COL_Y = 'Minyak Indo Curah (Rp/kg)'
COL_X = 'Harga Palm Oil ($/mt)'

df[COL_YEAR] = df[COL_YEAR].ffill()

bulan_map = {
    'jan': 1, 'feb': 2, 'mar': 3,
    'apr': 4, 'mei': 5, 'jun': 6,
    'jul': 7, 'agu': 8, 'sep': 9,
    'sept': 9, 'okt': 10, 'nov': 11,
    'des': 12
}

bulan_num = (
    df[COL_MONTH]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(bulan_map)
)

assert bulan_num.notna().all(), (
    "Ada nama bulan tak dikenal"
)
```

The date variable is constructed as a monthly time index, and the price columns are converted into numerical values.

### 1.2 Import Exchange-Rate Data

The second dataset contains the USD/IDR exchange-rate information. The file is loaded directly from the `Datasets` directory.

```python
df_kurs = pd.read_csv(KURS_PATH)

df_kurs.columns = (
    df_kurs.columns
    .str.strip()
)

print("Exchange-rate dataset shape:", df_kurs.shape)
display(df_kurs.head())
```

The date and exchange-rate columns are then prepared for monthly alignment.

```python
# Sesuaikan nama kolom berikut dengan header
# yang terdapat pada kurs.csv.

COL_DATE_KURS = 'Tanggal'
COL_VALUE_KURS = 'Kurs'

df_kurs[COL_DATE_KURS] = pd.to_datetime(
    df_kurs[COL_DATE_KURS],
    errors='coerce'
)

df_kurs[COL_VALUE_KURS] = pd.to_numeric(
    df_kurs[COL_VALUE_KURS],
    errors='coerce'
)

df_kurs = df_kurs.dropna(
    subset=[
        COL_DATE_KURS,
        COL_VALUE_KURS
    ]
)

df_kurs['Period'] = (
    df_kurs[COL_DATE_KURS]
    .dt.to_period('M')
)

kurs_monthly = (
    df_kurs
    .groupby('Period')[COL_VALUE_KURS]
    .mean()
    .rename('KURS')
)
```

The daily exchange-rate observations are aggregated into monthly averages so that they can be aligned with the monthly CPO and domestic cooking oil price data.

### 1.3 Construct Monthly Price Dataset and Convert CPO Prices

After preparing the price and exchange-rate data, the observations are combined using a common monthly time index.

The converted CPO price is calculated using:

```python
data['KURS'] = (
    data.index.to_period('M')
    .map(kurs_monthly)
)

data['X'] = (
    data['X_usd']
    * data['KURS']
    / 1000
)
```

The resulting variable `X` represents international CPO prices converted into rupiah per kilogram.

The data are then checked to ensure that the exchange-rate values are aligned with the corresponding monthly observations.

```python
print("Missing values:")
display(data.isna().sum())

print("Prepared dataset:")
display(data.head())
```

### 1.4 Document Variables and Data Sources

The implementation creates a data documentation table containing variable codes, descriptions, measurement units, data sources, and transformations.

| Variable | Description | Unit | Source |
|---|---|---|---|
| Y | Domestic bulk cooking oil price | Rp/kg | `Minyak.csv` |
| X_usd | World CPO price | USD/MT | `Minyak.csv` |
| KURS | Monthly average USD/IDR exchange rate | Rp/USD | `kurs.csv` |
| X | World CPO price converted into rupiah | Rp/kg | X_usd × KURS / 1000 |

### 1.5 Define Training and Testing Periods

The data are divided chronologically using an 80:20 training-testing proportion.

```python
SPLIT_RATIO = 0.8

n_train = int(
    len(data) * SPLIT_RATIO
)

train = data.iloc[:n_train].copy()
test = data.iloc[n_train:].copy()
```

The resulting partition consists of 92 training observations and 23 testing observations.

The 24 validation rolling origins are subsequently selected from the end of the training period.

### 1.6 Box-Cox Transformation Assessment

The Box-Cox transformation is evaluated using Maximum Likelihood Estimation (MLE) and the Guerrero method.

```python
def guerrero_lambda(
    x,
    period=12,
    lower=-2,
    upper=2
):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]

    g = x[
        len(x) - (len(x) // period) * period:
    ].reshape(-1, period)

    mu = g.mean(1)
    sd = g.std(1, ddof=1)

    cv_ = lambda lam: (
        np.std(
            sd / mu ** (1 - lam),
            ddof=1
        )
        / np.mean(
            sd / mu ** (1 - lam)
        )
    )

    return minimize_scalar(
        cv_,
        bounds=(lower, upper),
        method='bounded'
    ).x
```

The transformation parameters are examined for the domestic cooking oil price and the converted international CPO price.

### 1.7 Logarithmic Transformation and Missing Value Treatment

The logarithmic transformation is applied to the price variables.

Missing observations in the domestic cooking oil price series are handled using linear interpolation on the logarithmic scale within the training period.

The six missing observations identified in the original domestic price series are:

- September 2017.
- June 2018.
- January 2020.
- January 2021.
- May 2022.
- June 2022.

The imputed series is retained for subsequent modeling.

### 1.8 First Differencing and Stationarity Testing

The logarithmic price series are transformed into first differences.

```python
data['dlnY'] = data['lnY'].diff()
data['dlnX'] = data['lnX'].diff()
```

Stationarity is assessed using:

1. Augmented Dickey-Fuller (ADF) test.
2. Kwiatkowski-Phillips-Schmidt-Shin (KPSS) test.
3. Zivot-Andrews test.

The results are used to determine the appropriate series for the Transfer Function identification process.

---

## Stage 2. Descriptive Statistics and Evaluation Functions

### 2.1 Descriptive Statistics

Descriptive statistics are calculated to understand the distribution and characteristics of the variables.

The analysis includes the number of observations, mean, standard deviation, minimum, maximum, and coefficient of variation.

The descriptive analysis is also compared across three economic periods:

| Period | Description |
|---|---|
| Full Sample | April 2017 – October 2026 |
| Pre-HET | 2017 – 2021 |
| Transition | 2022 |
| Post-HET | 2023 – 2026 |

### 2.2 Define Forecasting Evaluation Metrics

The forecasting evaluation functions are prepared before estimating the forecasting models.

The primary metric is Mean Absolute Scaled Error (MASE), while RMSE, MAE, MAPE, and RMSSE are used as additional evaluation metrics.

```python
ytr_lvl = train['Y_imp'].values

MASE_SCALE = np.mean(
    np.abs(np.diff(ytr_lvl))
)

RMSSE_SCALE = np.sqrt(
    np.mean(np.diff(ytr_lvl) ** 2)
)

def metrik(a, p):
    a = np.asarray(a, float)
    p = np.asarray(p, float)

    e = a - p

    return {
        'MASE': (
            np.mean(np.abs(e))
            / MASE_SCALE
        ),
        'RMSE': np.sqrt(
            np.mean(e ** 2)
        ),
        'MAE': np.mean(
            np.abs(e)
        ),
        'MAPE (%)': (
            100 * np.mean(
                np.abs(e / a)
            )
        ),
        'RMSSE': (
            np.sqrt(np.mean(e ** 2))
            / RMSSE_SCALE
        )
    }
```

The Diebold-Mariano test with Harvey-Leybourne-Newbold correction and the Clark-West test are also prepared for comparing forecasting accuracy.

---

## Stage 3. Transfer Function Identification and Estimation

This stage identifies the relationship between international CPO prices and domestic cooking oil prices using the training dataset only.

### 3.1 Prewhitening Model Selection

Prewhitening is conducted to remove the autocorrelation structure of the input series before examining the relationship between the input and output variables.

The first differences of the logarithmic CPO price and domestic cooking oil price series are used.

Candidate ARMA models are evaluated based on AIC, parameter significance, and Ljung-Box residual diagnostics.

The selected AR(1) model is used as the prewhitening filter.

### 3.2 Prewhitening and Cross-Correlation Function

After selecting the prewhitening filter, the same AR(1) filter is applied to the input and output series.

The Cross-Correlation Function (CCF) is calculated to identify the transmission delay.

The analysis identifies a one-month transmission delay, corresponding to `b = 1`.

### 3.3 Feedback Test

A two-way Granger causality test is conducted to assess whether domestic cooking oil prices also provide significant predictive information for international CPO prices.

### 3.4 Intervention and Outlier Identification

Government policies implemented during 2022 are represented through intervention variables.

The candidate intervention variables include the February and March 2022 price ceiling policies, the May 2022 CPO export ban, and statistical outliers identified from the initial model residuals.

The intervention variables are constructed using additive outlier (AO) and level shift (LS) specifications.

### 3.5 Transfer Function Model Estimation

The Transfer Function model is estimated using Conditional Least Squares (CLS).

The selected specification is:

**TF(1,0,0) with AR(1) noise and one-month input delay.**

### 3.6 Residual Diagnostics

The residuals of the estimated Transfer Function model are examined using Ljung-Box, residual ACF, residual-input cross-correlation, ARCH, and Jarque-Bera diagnostics.

### 3.7 Parameter Stability

Parameter stability is examined using Chow, Quandt Likelihood Ratio (QLR), and CUSUM tests.

---

## Stage 4. Forecasting Models and Hybrid Combinations

All candidate models use the same rolling-origin evaluation framework.

### 4.1 Rolling-Origin Forecasting Framework

The forecasting procedure re-estimates each model at every forecast origin.

```python
H = 6
N_VAL = 24

ORIG_TEST = list(
    range(n_trm - 1, N - 1)
)

ORIG_VAL = list(
    range(
        n_trm - 1 - N_VAL,
        n_trm - 1
    )
)
```

Future CPO price changes are estimated using the AR(1) input model to maintain an ex-ante forecasting framework.

### 4.2 Naive Forecasting

The naive model is used as the baseline forecasting benchmark.

### 4.3 ARIMA Model

Candidate ARIMA specifications are estimated using the domestic cooking oil price series.

The selected model is **ARIMA(1,1,2) with a constant and intervention variables**.

### 4.4 Transfer Function Forecasting

The selected Transfer Function model is estimated again at each rolling origin, using the available CPO price information, one-month delay, intervention variables, and estimated noise structure.

### 4.5 Standalone Machine Learning: SVR and XGBoost

Two standalone machine learning models are implemented:

- Support Vector Regression (SVR).
- Extreme Gradient Boosting (XGBoost).

Both models use lagged values of differenced logarithmic domestic cooking oil prices and international CPO prices, together with intervention variables.

```python
L_ML = 6

def fitur_ml(yv, xv, Dv, t):
    return np.r_[
        yv[t - L_ML:t][::-1],
        xv[t - L_ML:t][::-1],
        Dv[t]
    ]
```

Hyperparameter tuning is conducted using the validation period. The best configuration is selected based on the lowest validation MASE.

### 4.6 Deep Learning Forecasting

Three deep learning forecasting models are evaluated:

- NHITS.
- NBEATSx.
- TiDE.

The models are compared using validation performance and different target specifications.

### 4.7 Chronos-2 Zero-Shot Forecasting

Chronos-2 is used as a pretrained foundation model for time series forecasting.

```python
import torch

from chronos import Chronos2Pipeline

zs_pipe = Chronos2Pipeline.from_pretrained(
    'amazon/chronos-2',
    device_map=(
        'cuda'
        if torch.cuda.is_available()
        else 'cpu'
    )
)
```

Two configurations are evaluated: univariate forecasting using domestic cooking oil prices and forecasting with world CPO prices as an additional covariate.

### 4.8 Hybrid TF–Machine Learning: C2

The C2 approach combines the Transfer Function model with machine learning by modeling the residual component of the Transfer Function.

The hybrid models include TF + SVR and TF + XGBoost.

### 4.9 Forecast Combination: C3

The C3 approach combines forecasts produced by the Transfer Function model and standalone machine learning models.

$$
\hat{Y}_{C3,t+h} = w \cdot \hat{Y}_{TF,t+h} + (1-w) \cdot \hat{Y}_{ML,t+h}
$$

The weight `w` is selected using the validation period. An equal-weight combination is also examined as a benchmark.

### 4.10 Transfer Function-Based Input Selection: C1

The C1 approach uses the lag structure identified through Transfer Function analysis to determine the input variables for machine learning.

### 4.11 Stacking Approach: C4

The C4 approach uses Transfer Function forecasts as an additional explanatory feature for machine learning.

Both SVR and XGBoost are evaluated within the C1 and C4 approaches.

---

## Stage 5. Final Test Evaluation and Model Comparison

The final testing stage evaluates the forecasting performance of all candidate models using the reserved test period.

The evaluation procedure includes:

1. Generating forecasts for horizons 1 to 6 months.
2. Re-estimating models at each test origin.
3. Converting forecasts back into the original Rp/kg scale.
4. Calculating MASE, RMSE, MAE, MAPE, and RMSSE.
5. Comparing the forecasting accuracy of all models.
6. Conducting Diebold-Mariano tests with Harvey-Leybourne-Newbold correction.
7. Conducting Clark-West tests for relevant nested model comparisons.
8. Performing Model Confidence Set analysis.
9. Producing final comparison tables and forecasting visualizations.

MASE is used as the primary evaluation metric. A lower MASE indicates better forecasting accuracy relative to the in-sample naive benchmark.

---

# 4. Repository Structure

The repository contains the group profile, two raw datasets, project documentation, and the main analysis code.

```text
Final-Project-EDW-7/
│
├── Profile/
│   └── kelompok7.png
│
├── Datasets/
│   ├── Minyak.csv
│   └── kurs.csv
│
├── README.md
│
└── [Main analysis code]
```

| Directory/File | Description |
|---|---|
| `Profile/` | Contains the group profile image. |
| `Datasets/` | Contains the raw price and exchange-rate datasets. |
| `Minyak.csv` | Contains domestic bulk cooking oil and world CPO price data. |
| `kurs.csv` | Contains USD/IDR exchange-rate data. |
| `README.md` | Provides project documentation and execution instructions. |
| Main analysis code | Contains the Python implementation for all research stages. |

---

# 5. Installation and Requirements

The project is developed in Python and can be executed using Google Colab or a local Jupyter Notebook environment.

### 5.1 Clone the Repository

```bash
git clone https://github.com/sevenedw/Final-Project-EDW-7.git

cd Final-Project-EDW-7
```

### 5.2 Install Dependencies

```bash
python -m pip install --upgrade pip

pip install numpy pandas matplotlib scipy statsmodels scikit-learn xgboost arch shap neuralforecast chronos-forecasting jupyter ipykernel
```

### 5.3 Verify Dataset Availability

Before running the analysis, ensure that both CSV files are available in the `Datasets` directory.

```python
import os

print(os.listdir('Datasets'))

assert os.path.exists('Datasets/Minyak.csv')
assert os.path.exists('Datasets/kurs.csv')

print("Both datasets are available.")
```

---

# 6. How to Run the Project

## Option 1. Google Colab

Google Colab is recommended because deep learning and Chronos-2 may benefit from GPU acceleration.

**Step 1. Open Google Colab**

Visit [Google Colab](https://colab.research.google.com/).

**Step 2. Clone the repository**

```python
!git clone https://github.com/sevenedw/Final-Project-EDW-7.git
```

**Step 3. Set the working directory**

```python
%cd /content/Final-Project-EDW-7
```

**Step 4. Verify the datasets**

```python
import os

print(os.listdir())
print(os.listdir('Datasets'))
```

**Step 5. Configure the runtime**

Select:

`Runtime → Change runtime type → T4 GPU`

GPU access is optional but recommended for deep learning and Chronos-2 execution.

**Step 6. Open the main analysis notebook**

Open the main Python analysis notebook from the repository using the Colab file browser.

**Step 7. Execute the analysis**

Select:

`Runtime → Run all`

Alternatively, execute the cells sequentially following the stages described in this README.

## Option 2. Local Jupyter Notebook

After cloning the repository and installing the dependencies, run:

```bash
jupyter notebook
```

Open the main analysis notebook from the repository directory.

Ensure that the working directory is the repository root so that both relative paths, `Datasets/Minyak.csv` and `Datasets/kurs.csv`, can be accessed correctly.

---

# 7. Execution Checklist

| Order | Stage | Main Procedure | Expected Output |
|---:|---|---|---|
| 1 | 0.1 | Install required packages | Dependencies installed |
| 2 | 0.2 | Import Python libraries | Computational environment initialized |
| 3 | 0.3 | Define global parameters and data paths | Global configuration |
| 4 | 1.1 | Import `Minyak.csv` | Monthly price dataset |
| 5 | 1.2 | Import `kurs.csv` | Exchange-rate dataset |
| 6 | 1.3 | Combine data and convert CPO prices | CPO prices in Rp/kg |
| 7 | 1.4 | Document variables and sources | Data documentation |
| 8 | 1.5 | Define training and testing periods | Training and test datasets |
| 9 | 1.6 | Evaluate Box-Cox transformation | Transformation parameters |
| 10 | 1.7 | Log transformation and missing value treatment | Prepared price series |
| 11 | 1.8 | First differencing and stationarity tests | Stationarity results |
| 12 | 2.1 | Calculate descriptive statistics | Descriptive statistics |
| 13 | 2.2 | Define forecasting evaluation functions | Evaluation functions |
| 14 | 3.1 | Select prewhitening ARMA model | AR(1) filter |
| 15 | 3.2 | Conduct prewhitening and CCF analysis | Transmission delay |
| 16 | 3.3 | Conduct feedback testing and identify interventions | Intervention specification |
| 17 | 3.4 | Estimate Transfer Function model | Selected TF model |
| 18 | 3.5 | Conduct diagnostic and stability tests | Model adequacy results |
| 19 | 4.1–4.3 | Estimate Naive, ARIMA, and TF | Baseline forecasts |
| 20 | 4.4–4.5 | Estimate SVR and XGBoost | Machine learning forecasts |
| 21 | 4.6–4.7 | Estimate deep learning and Chronos-2 | Advanced forecasting results |
| 22 | 4.8–4.11 | Estimate C1, C2, C3, and C4 | Hybrid and combination forecasts |
| 23 | 5 | Evaluate the test period and compare models | Final evaluation results |

**Important execution considerations:**

- Execute the stages sequentially.
- Ensure both CSV files are available before starting the analysis.
- Use training data for Transfer Function identification.
- Use validation data for hyperparameter selection and model combination weights.
- Do not use test observations to select model configurations.
- Maintain the same forecasting horizons and rolling-origin protocol across candidate models.
- Convert forecasts back to the original Rp/kg scale before calculating the final metrics.

---

# 8. Reproducibility and Data Sources

| Data | Source | Local File / Reference |
|---|---|---|
| Domestic bulk cooking oil price | Group dataset | `Datasets/Minyak.csv` |
| World CPO price | Group dataset | `Datasets/Minyak.csv` |
| USD/IDR exchange rate | FRED series `CCUSMA02IDM618N` | `Datasets/kurs.csv` |
| Chronos-2 pretrained model | Hugging Face | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) |

The exchange-rate data are stored locally in `kurs.csv`, so the currency conversion process does not require downloading the FRED series again during execution.

The project applies a random seed of 42 where applicable. The training, validation, and testing periods are defined chronologically to maintain the integrity of the forecasting evaluation.

The Chronos-2 model requires internet access to retrieve its pretrained weights from Hugging Face. GPU execution is recommended for computational efficiency, although CPU execution is also possible.

---

# 9. Main Findings

The Transfer Function analysis identifies a one-month transmission delay from international CPO prices to Indonesian bulk cooking oil prices.

The estimated Transfer Function model indicates that a 1% increase in world CPO prices is followed by an approximately 0.22% increase in domestic bulk cooking oil prices.

The March 2022 price ceiling intervention is associated with a temporary decline in domestic cooking oil prices. The parameter stability tests do not indicate significant structural instability.

For forecasting performance, the standalone SVR model achieves an average test MASE of 0.865, while the Transfer Function model achieves 0.917.

The TF+SVR hybrid model achieves an average test MASE of 0.895. An equal-weight C3 combination is also examined, achieving an average test MASE of 0.863.

Although the equal-weight combination provides a competitive forecasting result, the statistical comparison does not establish a significant forecasting advantage of the hybrid approach over its standalone components.

These findings indicate that combining econometric and machine learning approaches can produce competitive forecasting results, although improved forecasting accuracy is not guaranteed.

---

# 10. Acknowledgement

This project was completed as part of the **Time Series Econometrics** course at the Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS), under the supervision of **Novri Suhermi, S.Si., M.Sc.**

We would like to express our appreciation for the guidance, feedback, and support provided throughout the development of this research project.

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=FFB6D9&height=120&section=footer&text=Made%20by%20Group%207&fontSize=24&fontColor=ffffff&animation=twinkling" width="100%" />
</p>

<p align="center">
  Institut Teknologi Sepuluh Nopember
</p>
