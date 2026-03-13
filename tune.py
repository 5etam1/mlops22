import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import mlflow
import mlflow.sklearn
from dotenv import load_dotenv

load_dotenv() # Loads your DagsHub credentials!

def tune():
    print("Starting hyperparameter tuning...")
    mlflow.set_experiment("Model_Tuning")
    
    X_train = pd.read_csv("data/X_train.csv")
    y_train = pd.read_csv("data/y_train.csv").squeeze()
    
    param_grid = {'n_estimators': [50, 100], 'max_depth': [5, 10]}
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, scoring='accuracy', verbose=1)
    
    with mlflow.start_run(run_name="rf_grid_search"):
        grid_search.fit(X_train, y_train)
        
        best_params = grid_search.best_params_
        mlflow.log_params(best_params)
        mlflow.log_metric("best_cv_accuracy", grid_search.best_score_)
        mlflow.sklearn.log_model(grid_search.best_estimator_, "best_rf_model")
        
        print(f"Tuning complete. Best params: {best_params}")

if __name__ == "__main__":
    tune()
