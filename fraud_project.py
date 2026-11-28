import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


np.random.seed(42)
n= 5000
fraud = np.random.rand(n) < 0.05
df = pd.DataFrame({
  "amount": np.where(fraud, np.random.lognormal(8, 1, n), np.random.lognormal(5.5, 1, n)),
  "hour": np.where(fraud, np.random.choice([0,1,2,3,4,23],n),np.random.randint(7,23,n)),
  "new_device": (np.random.rand(n)< np.where(fraud,0.7,0.05)).astype(int),
  "txns_last_hour": np.where(fraud, np.random.poisson(4, n), np.random.poisson(0.5, n) ),
  "is_fraud" : fraud.astype(int)
  
  
  
})
X= df.drop("is_fraud", axis=1)
y=df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
  X,y, test_size=0.2, random_state=42, stratify=y)

lr = LogisticRegression(max_iter=2000, class_weight="balanced")
lr.fit(X_train, y_train)
print("=== Logistic Regression ===")
print(classification_report(y_test, lr.predict(X_test)))

rf =  RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
rf.fit(X_train, y_train)
print("=== Random Forest ===")
print(classification_report(y_test,rf.predict(X_test)))



def check_transactions(amount, hour, new_device, txns_last_hour):
    row = pd.DataFrame([[amount, hour, new_device,txns_last_hour]], columns=X.columns)
    prob = rf.predict_proba(row)[0][1]
    return f"Fraud chance: {prob*100:.1f}% ->{'Fraud ALERT'  if prob > 0.5 else 'OK'}"
  


print(check_transactions(9000,2,1,5))
print(check_transactions(200, 15, 0,0))


