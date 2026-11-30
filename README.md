# 💧 Water Outbreak Prediction (LSTM)

A Streamlit app that loads a trained **LSTM** model (`typhoid_lstm_model.keras`) to score the risk of a water-borne disease (typhoid) outbreak from water-quality inputs.

> Part of my **Swasthya Alert** work on early warning for water-borne disease. The Random Forest version of the same idea (working app) is in [water-outbreak-app-final-](https://github.com/jaigupta7/water-outbreak-app-final-).

## What it does
- Takes water parameters in a web form: pH, turbidity (NTU), temperature (°C), TDS (ppm), dissolved oxygen (mg/L)
- Passes them to the LSTM model and gets a single score
- Shows **HIGH RISK** if the score is above 0.5, otherwise **LOW RISK**

## Model
Read from the saved model file (`typhoid_lstm_model.keras`, saved with Keras 3.10):

| Layer | Details |
|---|---|
| Input | sequence of 20 time steps × 20 features |
| LSTM | 64 units, `return_sequences=True` |
| Dropout | 0.2 |
| LSTM | 32 units |
| Dropout | 0.2 |
| Dense | 16 units, ReLU |
| Dense | 1 unit, linear output |

- Loss: mean squared error (MSE), so the model outputs a continuous risk score
- Framework: TensorFlow / Keras

## Dataset
- Time-series water-quality and typhoid case data
- _TODO (Jai): add dataset name / source link_

## Results
- _TODO (Jai): add test metrics from the training notebook (e.g. MSE / MAE)_

## Status / known issues
Being upfront so anyone running it knows what to expect:
- The model expects input shaped `(batch, 20, 20)`, but `app.py` currently sends 5 values reshaped to `(1, 5, 1)`. The input pipeline needs to be updated to build the 20 × 20 sequence used in training.
- `requirements.txt` pins `tensorflow==2.12.0`, but the model was saved with Keras 3. Use TensorFlow 2.16+ to load it.

## How to run
```bash
git clone https://github.com/jaigupta7/water-outbreak-app.git
cd water-outbreak-app
pip install streamlit numpy "tensorflow>=2.16"
streamlit run app.py
```

## Tech stack
Python · TensorFlow / Keras (LSTM) · NumPy · Streamlit

## Files
- `app.py`: Streamlit UI and prediction logic
- `typhoid_lstm_model.keras`: trained LSTM model
- `requirements.txt`: Python dependencies
