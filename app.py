from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
import joblib

app = Flask(__name__)

# Load model & scaler
model = load_model('model_ann.h5')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # =========================
    # INPUT DARI FORM
    # =========================
    min_temp = float(request.form['MinTemp'])
    max_temp = float(request.form['MaxTemp'])
    rainfall = float(request.form['Rainfall'])

    humidity9am = float(request.form['Humidity9am'])
    humidity3pm = float(request.form['Humidity3pm'])

    pressure9am = float(request.form['Pressure9am'])
    pressure3pm = float(request.form['Pressure3pm'])

    temp9am = float(request.form['Temp9am'])
    temp3pm = float(request.form['Temp3pm'])

    month = int(request.form['Month'])

    # =========================
    # CYCLIC ENCODING BULAN
    # =========================
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    # =========================
    # SUSUN 26 FITUR (URUT!)
    # SESUAI TRAINING
    # =========================
    input_data = np.array([[
    min_temp,           # 1 MinTemp
    max_temp,           # 2 MaxTemp
    rainfall,           # 3 Rainfall
    0,                  # 4 Evaporation
    0,                  # 5 Sunshine  ← INI YANG KURANG
    0,                  # 6 WindGustSpeed
    0,                  # 7 WindSpeed9am
    0,                  # 8 WindSpeed3pm
    humidity9am,        # 9 Humidity9am
    humidity3pm,        # 10 Humidity3pm
    pressure9am,        # 11 Pressure9am
    pressure3pm,        # 12 Pressure3pm
    0,                  # 13 Cloud9am
    0,                  # 14 Cloud3pm
    temp9am,            # 15 Temp9am
    temp3pm,            # 16 Temp3pm
    month_sin,          # 17 month_sin
    month_cos,          # 18 month_cos
    0,                  # 19 day_sin
    0,                  # 20 day_cos
    2024,               # 21 year
    0,                  # 22 Location
    0,                  # 23 WindDir9am
    0,                  # 24 WindDir3pm
    1,                  # 25 RainToday
    0                   # 26 ⬅️ TAMBAHAN (AMAN)
]])


    # =========================
    # SCALING & PREDICT
    # =========================
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0][0]

    hasil = "YES 🌧️" if prediction >= 0.5 else "NO ☀️"

    return render_template(
        'index.html',
        prediction_text=f"Rain Tomorrow: {hasil} (Prob: {prediction*100:.2f}%)"
    )

if __name__ == '__main__':
    app.run(debug=True)
