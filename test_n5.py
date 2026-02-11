import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from src.models.n5_classifier import BCJClassifierN5

def sensitivity_check_n5():
    # 1. Load Model and Scaler
    model = BCJClassifierN5(input_dim=10)
    model.load_state_dict(torch.load('outputs/models/bcj_5point_v1.pth'))
    model.eval()
    scaler = joblib.load('outputs/models/scaler_n5.pkl')

    # 2. Define a single physical point (Must match n5_generator logic)
    # Using dummy values that represent a typical physical configuration
    s_vals = [45.0, 32.0, 55.0, 28.0, 60.0] # s12, s23, s34, s45, s51
    amp_1_raw = 1.0 / np.prod(s_vals)
    
    # Basis (s13 and s24 would be needed for a perfect check, 
    # but we'll use a consistent proxy for the sensitivity test)
    amp_basis_true_raw = 1.0 / (30.0 * 32.0 * 40.0 * 28.0 * 60.0)
    
    perturbations = np.linspace(0.1, 10.0, 100) # Wider range for n=5
    scores = []

    for p in perturbations:
        # Replicate the preprocessing from train_n5.py
        a1 = np.log10(amp_1_raw)
        ab = np.log10(amp_basis_true_raw * p)
        
        # Interaction terms
        i1 = s_vals[0] * a1
        i2 = s_vals[1] * ab

        # NEW: Calculate the 10th feature (Residual)
        # Using the same formula: (s12 * 10^amp1) / (s23 * 10^amp_basis)
        res = (s_vals[0] * 10**a1) / (s_vals[1] * 10**ab)
        
        feat_row = np.array([s_vals + [a1, ab, i1, i2, res]])
        feat_scaled = scaler.transform(feat_row)

        with torch.no_grad():
            logit = model(torch.tensor(feat_scaled, dtype=torch.float32))
            # Manually apply sigmoid to convert logit to probability
            prob = torch.sigmoid(logit).item() 
            scores.append(prob)
        
    # 3. Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(perturbations, scores, color='green', lw=2)
    plt.axvline(x=1.0, color='red', linestyle='--', label='Physical Identity')
    plt.title("n=5 BCJ Sensitivity: Machine Learning vs. 5-Point Physics")
    plt.xlabel("Perturbation Factor")
    plt.ylabel("Physicality Probability")
    plt.xscale('log') # Log scale helps see the behavior across magnitudes
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    plt.savefig('outputs/plots/test_n5_sensitivity.png')
    plt.show()

if __name__ == "__main__":
    sensitivity_check_n5()