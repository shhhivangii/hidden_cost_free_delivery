from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.inspection import permutation_importance

ROOT=Path(__file__).resolve().parent
df=pd.read_csv(ROOT/"data"/"orders.csv")
target="loss_making_order"
# Exclude direct cost and contribution columns to prevent target leakage.
drop_cols=["order_id", "contribution_margin_inr", "loss_making_order",
           "delivery_cost_inr", "packaging_cost_inr", "payment_cost_inr", "support_cost_inr"]
X=df.drop(columns=drop_cols)
y=df[target]
num=X.select_dtypes(include=["number"]).columns.tolist()
cat=X.select_dtypes(include=["object"]).columns.tolist()
prep=ColumnTransformer([
 ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),
 ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat)
])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
models={
 "Logistic Regression":LogisticRegression(max_iter=1000,class_weight="balanced"),
 "Random Forest":RandomForestClassifier(n_estimators=300,max_depth=10,min_samples_leaf=4,class_weight="balanced",random_state=42,n_jobs=-1)
}
rows=[]
best=None; best_auc=-1
for name,est in models.items():
 pipe=Pipeline([("prep",prep),("model",est)])
 pipe.fit(Xtr,ytr)
 p=pipe.predict_proba(Xte)[:,1]
 pred=(p>=.5).astype(int)
 auc=roc_auc_score(yte,p)
 rows.append({"model":name,"accuracy":accuracy_score(yte,pred),"precision":precision_score(yte,pred,zero_division=0),"recall":recall_score(yte,pred,zero_division=0),"f1":f1_score(yte,pred,zero_division=0),"roc_auc":auc})
 print("\\n",name)
 print(classification_report(yte,pred,zero_division=0))
 print("Confusion matrix:\\n",confusion_matrix(yte,pred))
 if auc>best_auc: best_auc=auc; best=pipe; best_name=name
joblib.dump(best,ROOT/"models"/"loss_order_model.joblib")
pd.DataFrame(rows).to_csv(ROOT/"models"/"model_metrics.csv",index=False)
imp=permutation_importance(best,Xte,yte,n_repeats=8,random_state=42,scoring="roc_auc",n_jobs=-1)
pd.DataFrame({"feature":X.columns,"importance":imp.importances_mean}).sort_values("importance",ascending=False).to_csv(ROOT/"models"/"feature_importance.csv",index=False)
print("\\nModel comparison:")
print(pd.DataFrame(rows).sort_values("roc_auc",ascending=False).to_string(index=False))
print(f"\\nSaved best model: {best_name}; ROC-AUC={best_auc:.3f}")
