# Stock Market Prediction

A Python machine learning and deep learning notebook exploring Nifty 50 closing-price estimation and historical time-series modeling.

## Project overview

- Clean dates, price columns, trading volumes and percentage changes.
- Compare Linear Regression, Support Vector Regression (SVR) and Random Forest.
- Create 60-step historical windows and train a stacked LSTM network with dropout.
- Visualize model predictions and training/validation loss.
- Evaluate performance with MAE, RMSE, MSE and R².

## Technologies

Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · Matplotlib · Jupyter

## Saved results from the original notebook

| Regression model | MAE (index points) | RMSE (index points) |
| --- | ---: | ---: |
| Linear Regression | 26.00 | 40.96 |
| SVR | 3728.91 | 4991.15 |
| Random Forest | 36.37 | 65.27 |

LSTM: MSE 0.0014, RMSE 0.0374, MAE 0.0298, R² 0.9202. These errors are on the **scaled target**, not index points. These are notebook outputs, not independently reproduced measurements.

## Setup and usage

1. Install Python 3.10 or a compatible TensorFlow-supported version.
2. Download the original dataset and place it as described in [data/README.md](data/README.md).
3. From the repository root, run:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open `stock_market_prediction.ipynb` and run the cells in order. The original notebook is in `original/`, including its saved outputs. The local copy adjusts the Kaggle CSV path, fixes an import typo and adds missing imports; its outputs have been cleared to avoid presenting them as a new run.

## Limitations

The regression comparison uses a random split and same-day market features (including percentage change); these can leak information about the close. The LSTM uses a chronological split but scales data before splitting and uses the test set for validation. A rigorous forecasting experiment should use past-only features, train-only scaling and separate validation/test periods. This is an educational experiment, not a validated trading system. Execution has not been verified because the dataset was not supplied.

## Credits

Original Kaggle notebook: [fork-of-stock-market-predection by ashishp001](https://www.kaggle.com/code/ashishp001/fork-of-stock-market-predection). Original source and recorded outputs are preserved. Dataset and notebook rights remain with their respective owners; confirm permissions before publishing. No new open-source license is asserted.
