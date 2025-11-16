from ml_tabular import TabularML
from cv_module import VisionAI
from nlp_module import NLP_AI
import pandas as pd
import os

# Caminho base do projeto
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ===== ML Tabular =====
csv_path = os.path.join(BASE_DIR, "../data/dataset.csv")
ml = TabularML(csv_path)
ml.train(target_column="target")
print("Exemplo de predição:", ml.predict(pd.DataFrame([[5.1, 3.5, 1.4, 0.2]])))

# ===== Visão Computacional =====
image_path = os.path.join(BASE_DIR, "../data/foto.jpg")
cv_ai = VisionAI()
cv_ai.detect_objects(image_path)

# ===== NLP =====
nlp_ai = NLP_AI()
resposta = nlp_ai.ask("Explique em poucas palavras o que é Inteligência Artificial:")
print("Resposta NLP:", resposta)
