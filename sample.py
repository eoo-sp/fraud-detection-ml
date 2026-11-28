import json
import pandas as pd


df = pd.read_csv("creditcard.csv")

fraud_row = df[df["Class"] == 1].iloc[0].drop("Class")
normal_row = df[df["Class"] == 0].iloc[0].drop("Class")

with open("fraud_sample.json","w") as f:
  json.dump({"features": fraud_row.to_dict()}, f, indent=2)
  
with open("normal_sample.json","w") as f:
  json.dump({"features": normal_row.to_dict()}, f, indent=2)

print("Dono files ban gayi")    
