"""
Model Inference Service
"""
import os
import numpy as np
import torch
from src.config.config import MODEL_PATH, INPUT_FEATURES_COUNT, PREDICTION_THRESHOLD
from src.models.neural_net import DrugInteractionModel
from src.utils.encoder import encode_cyp3a4

class PredictorService:
    def __init__(self, model_path: str = MODEL_PATH):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = DrugInteractionModel(input_size=INPUT_FEATURES_COUNT).to(self.device)
        self._load_weights(model_path)
        self.model.eval()

    def _load_weights(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model checkpoint not found at: {path}")
        state_dict = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state_dict)

    def predict(self, drug1: dict, drug2: dict) -> dict:
        """
        Calculates interaction probability for two drug parameter sets.
        """
        cyp1 = encode_cyp3a4(drug1['cyp3a4'])
        cyp2 = encode_cyp3a4(drug2['cyp3a4'])

        # Features format: [D1_bind, D1_renal, D1_logp, D2_bind, D2_renal, D2_logp, D1_cyp (4), D2_cyp (4)]
        features = np.array([[
            float(drug1['bindingAffinity']),
            float(drug1['renalClearance']),
            float(drug1['logp']),
            float(drug2['bindingAffinity']),
            float(drug2['renalClearance']),
            float(drug2['logp'])
        ] + cyp1.tolist() + cyp2.tolist()], dtype=np.float32)

        tensor_input = torch.tensor(features, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            prob = float(self.model(tensor_input).item())
            has_interaction = int(prob > PREDICTION_THRESHOLD)

        return {
            'interaction': has_interaction,
            'probability': prob,
            'message': 'High probability of interaction' if has_interaction == 1 else 'Low probability of interaction'
        }

# Singleton instance for high-throughput reuse
predictor = PredictorService()
