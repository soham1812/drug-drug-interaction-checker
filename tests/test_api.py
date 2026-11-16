"""
Unit and Integration Tests for DDI Service
"""
import pytest
from src.api.app_factory import create_app
from src.utils.encoder import encode_cyp3a4
import numpy as np

@pytest.fixture
def client():
    app = create_app()
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_encoder():
    enc = encode_cyp3a4(1)
    assert np.array_equal(enc, [0, 1, 0, 0])
    enc_inducer = encode_cyp3a4(3)
    assert np.array_equal(enc_inducer, [0, 0, 0, 1])

def test_health_endpoint(client):
    response = client.get('/health')
    assert response.status_code == 200
    data = response.get_json()
    assert data['status'] == 'healthy'

def test_predict_endpoint(client):
    payload = {
        "drug1": {
            "cyp3a4": 1,
            "bindingAffinity": 150.0,
            "renalClearance": 1.2,
            "logp": 2.4
        },
        "drug2": {
            "cyp3a4": 2,
            "bindingAffinity": 320.0,
            "renalClearance": 0.9,
            "logp": 3.1
        }
    }
    response = client.post('/predict', json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert 'interaction' in data
    assert 'probability' in data
    assert 0.0 <= data['probability'] <= 1.0
