import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os  # ✅ importar os

class TabularML:
    def __init__(self, csv_path):
        # Caminho absoluto baseado na localização deste arquivo
        base_path = os.path.dirname(os.path.abspath(__file__))
        full_path = os.path.join(base_path, csv_path)
        self.data = pd.read_csv(full_path)
        self.model = RandomForestClassifier()
    
    def train(self, target_column):
        X = self.data.drop(columns=[target_column])
        y = self.data[target_column]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)
        print("Acurácia ML Tabular:", accuracy_score(y_test, preds))
        # Salvar modelo
        models_path = os.path.join(os.path.dirname(base_path), "models")
        os.makedirs(models_path, exist_ok=True)
        joblib.dump(self.model, os.path.join(models_path, "tabular_model.pkl"))
    
    def predict(self, X_new):
        return self.model.predict(X_new)
