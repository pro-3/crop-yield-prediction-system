import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

crop_df=pd.read_csv("data/crop_yield.csv")
soil_df=pd.read_csv("data/state_soil_data.csv")
weather_df=pd.read_csv("data/state_weather_data.csv")

# print("\n====== Crop Yield Data ======")
# print(crop_df.head())
# print(crop_df.columns)
# print(crop_df.shape)

# print("\n====== Soil Data ======")
# print(soil_df.head())
# print(soil_df.columns)
# print(soil_df.shape)

# print("\n====== Weather Data ======")
# print(weather_df.head())
# print(weather_df.columns)
# print(weather_df.shape)


#merge crop+weather data
merged_df=pd.merge(crop_df,weather_df,on=["state","year"],how="left")

#merge soil data
merged_df=pd.merge(merged_df,soil_df,on=["state"],how="left" )

# print(merged_df.head())

# print("\nShape:")
# print(merged_df.shape)

# print("\nColumns:")
# print(merged_df.columns)

# # Check for missing values
# print("\nMissing Values:",merged_df.isnull().sum())

#the model cannot understand categorical data, so we need to encode it into numerical data. We can use label encoding for this purpose.
crop_encoder=LabelEncoder()
season_encoder=LabelEncoder()
state_encoder=LabelEncoder()

merged_df["crop_encoded"]=crop_encoder.fit_transform(merged_df["crop"])
merged_df["season_encoded"]=season_encoder.fit_transform(merged_df["season"])
merged_df["state_encoded"]=state_encoder.fit_transform(merged_df["state"])

# print("\nEncoded Data:")
# print(merged_df[["crop","crop_encoded","season","season_encoded","state","state_encoded"]].head(10))


#save the encoders for future use
# joblib.dump(crop_encoder, "C:\\Users\\karal\\Desktop\\ML-Projects\\crop_yield_prediction\\data\\crop_encoder.pkl")
# joblib.dump(season_encoder, "C:\\Users\\karal\\Desktop\\ML-Projects\\crop_yield_prediction\\data\\season_encoder.pkl")
# joblib.dump(state_encoder, "C:\\Users\\karal\\Desktop\\ML-Projects\\crop_yield_prediction\\data\\state_encoder.pkl")

#save the preprocessed dataset
merged_df.to_csv("C:\\Users\\karal\\Desktop\\ML-Projects\\crop_yield_prediction\\data\\preprocessed_crop_data.csv", index=False)