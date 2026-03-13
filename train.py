import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn
from dotenv import load_dotenv

load_dotenv()

# ---- أسطر الفحص وكشف المشكلة ----
print("----- Debugging Info -----")
print("URI :", os.getenv("MLFLOW_TRACKING_URI"))
print("USER:", os.getenv("MLFLOW_TRACKING_USERNAME"))
if os.getenv("MLFLOW_TRACKING_PASSWORD"):
    print("PASS: ✅ Password is found!")
else:
    print("PASS: ❌ Password is NONE!")
print("--------------------------")

def train():
    print("Starting training...")
    
    # السطر ده بيجبر MLflow يستخدم الرابط بتاعك
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        
    mlflow.set_experiment("Model_Training")
    
    X_train = pd.read_csv("data/X_train.csv")
    y_train = pd.read_csv("data/y_train.csv").squeeze()
    X_test = pd.read_csv("data/X_test.csv")
    y_test = pd.read_csv("data/y_test.csv").squeeze()

    with mlflow.start_run(run_name="baseline_random_forest"):
        n_estimators = 50
        max_depth = 5
        
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(model, "random_forest_model")
        
        print(f"Training complete. Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    train()