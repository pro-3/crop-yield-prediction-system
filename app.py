from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load(
    "model\\crop_yield_model.pkl"
)

feature_columns = joblib.load(
    "model\\feature_columns.pkl"
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    crop = request.form["crop"]
    season = request.form["season"]
    state = request.form["state"]

    year = int(request.form["year"])

    area = float(request.form["area"])

    fertilizer = float(
        request.form["fertilizer"]
    )

    pesticide = float(
        request.form["pesticide"]
    )

    temp = float(
        request.form["temperature"]
    )

    rainfall = float(
        request.form["rainfall"]
    )

    humidity = float(
        request.form["humidity"]
    )

    N = float(request.form["N"])
    P = float(request.form["P"])
    K = float(request.form["K"])
    pH = float(request.form["pH"])

    input_df = pd.DataFrame(
        columns=feature_columns
    )

    input_df.loc[0] = 0

    input_df["year"] = year
    input_df["area"] = area
    input_df["fertilizer"] = fertilizer
    input_df["pesticide"] = pesticide

    input_df["avg_temp_c"] = temp
    input_df["total_rainfall_mm"] = rainfall
    input_df["avg_humidity_percent"] = humidity

    input_df["N"] = N
    input_df["P"] = P
    input_df["K"] = K
    input_df["pH"] = pH

    crop_col = f"crop_{crop}"

    if crop_col in input_df.columns:
        input_df[crop_col] = 1

    season_col = f"season_{season}"

    if season_col in input_df.columns:
        input_df[season_col] = 1

    state_col = f"state_{state}"

    if state_col in input_df.columns:
        input_df[state_col] = 1

    prediction = model.predict(input_df)

    predicted_yield = np.expm1(prediction)[0]

    return render_template(
        "index.html",
        prediction=round(predicted_yield, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)