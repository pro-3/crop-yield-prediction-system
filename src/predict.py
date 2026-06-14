import pandas as pd
import joblib
import numpy as np
# load model
model = joblib.load("model\\crop_yield_model.pkl")


#feature columns
feature_columns = joblib.load("model\\feature_columns.pkl")


#for testing take user input for the features
crop = input("Enter Crop: ")
season = input("Enter Season: ")
state = input("Enter State: ")

year = int(input("Enter Year: "))
area = float(input("Enter Area: "))

fertilizer = float(input("Enter Fertilizer: "))
pesticide = float(input("Enter Pesticide: "))

temp = float(input("Enter Average Temperature: "))
rainfall = float(input("Enter Rainfall: "))
humidity = float(input("Enter Humidity: "))

N = float(input("Nitrogen: "))
P = float(input("Phosphorus: "))
K = float(input("Potassium: "))
pH = float(input("pH: "))


# create a dataframe for the input features
input_data = {
    "year": year,
    "area": area,
    "fertilizer": fertilizer,
    "pesticide": pesticide,
    "avg_temp_c": temp,
    "total_rainfall_mm": rainfall,
    "avg_humidity_percent": humidity,
    "N": N,
    "P": P,
    "K": K,
    "pH": pH
}

# handle one hot columns - create empty row
input_df = pd.DataFrame(columns=feature_columns)
input_df.loc[0] = 0

#fill numeric values
for key, value in input_data.items():
    input_df[key] = value

#set crop, season and state columns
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
yield_prediction = np.expm1(prediction)
print(f"\nPredicted Crop Yield: {yield_prediction[0]:.2f} quintals per hectare")