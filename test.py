import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
from src.models.bcj_classifier import BCJClassifier
from sklearn.preprocessing import StandardScaler

def sensitivity_check():
    # 1. Load model AND scaler
    model = BCJClassifier()
    model.load_state_dict(torch.load('outputs/models/bcj_4point_v1.pth'))
    scaler = joblib.load('outputs/models/scaler.pkl')
    model.eval()

    # 2. Define a single physical point (s12, s23, s13, amp_1, amp_2)
    # Using values consistent with our data generator
    s12, s23, s13 = 50.0, 30.0, -80.0
    amp_1 = 1.0 / (s12 * s23)
    amp_2_true = (s12 / s13) * amp_1
    
    # 3. Perturb amp_2 from 50% to 150% of its true value
    perturbations = np.linspace(0.5, 1.5, 100)
    scores = []

    for p in perturbations:
        test_point = np.array([[s12, s23, s13, amp_1, amp_2_true * p]])
        test_point_scaled = scaler.transform(test_point)
        
        # Note: In a real scenario, use the same scaler used during training
        # For this demo, we'll convert to tensor directly
        with torch.no_grad():
            tensor_point = torch.tensor(test_point_scaled, dtype=torch.float32)
            prob = model(tensor_point).item()
            scores.append(prob)

    # 4. Plot the "Physicality Curve"
    plt.figure(figsize=(10, 6))
    plt.plot(perturbations, scores, label='Model Confidence', color='blue')
    plt.axvline(x=1.0, color='red', linestyle='--', label='Exact BCJ Satisfaction')
    plt.title("Sensitivity Analysis: Detection of BCJ Violation")
    plt.xlabel("Perturbation Factor (1.0 = Physical)")
    plt.ylabel("Probability of Being 'Physical'")
    plt.legend()
    plt.grid(True)
    plt.savefig('outputs/plots/sensitivity_test.png')
    plt.show()

if __name__ == "__main__":
    sensitivity_check()