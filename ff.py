import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, precision_recall_curve
import joblib

df = pd.read_csv("creditcard.csv")
print(df.shape)
print(df["Class"].value_counts())

X = df.drop("Class", axis=1)
y = df ["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
lr = LogisticRegression(max_iter=3000,class_weight="balanced")
lr.fit(X_train, y_train)
p_lr = lr.predict_proba(X_test)[:, 1]
print("===Logistic regression ===")
print(classification_report(y_test, lr.predict(X_test)))
print("PR-AUC:", round(average_precision_score(y_test, p_lr), 3))

rf = RandomForestClassifier(n_estimators=100,class_weight="balanced",random_state=42,n_jobs=-1)
rf.fit(X_train, y_train)
p_rf = rf.predict_proba(X_test)[:, 1]
print("===Random Forest===")
print(classification_report(y_test, rf.predict(X_test)))
print("PR-AUC:", round(average_precision_score(y_test, p_rf),3))

gb = HistGradientBoostingClassifier(random_state=42)
gb.fit(X_train, y_train)
p_gb = gb.predict_proba(X_test)[:, 1]
print("Boosting PR-AUC:", round(average_precision_score(y_test, p_gb), 3))

print("\n---Score table(PR-AUC)---")
print("Logistic     :", round(average_precision_score(y_test, p_lr),3))
print("RandomFOrest  :", round(average_precision_score(y_test, p_lr),3))
print("Boosting:", round(average_precision_score(y_test, p_gb), 3))

prec,rec, thr = precision_recall_curve(y_test, p_rf)
f1s = 2* prec * rec/ (prec + rec + 1e-9)
best = float(thr[f1s[:-1].argmax()])
print("\nBest threshold:", round(best,3))
pred = (p_rf >= best).astype(int)
print(confusion_matrix(y_test, pred))

joblib.dump({"model": rf, "threshold":best, "columns": list(X.columns)},"real_fraud_model.joblib")
print("Model saved")