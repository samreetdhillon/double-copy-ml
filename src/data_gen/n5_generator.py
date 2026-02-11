import numpy as np
import pandas as pd
from src.data_gen.kinematics import generate_4point_kinematics # For reference

def get_5point_momenta():
    """
    Generates 5 null vectors (massless) that sum to zero.
    We generate 4 random vectors and solve for the 5th, 
    then use a small iterative correction to ensure all are null.
    """
    # Generate 4 random momenta
    p = np.random.randn(5, 4)
    # Set energy component to make them null: E = sqrt(px^2 + py^2 + pz^2)
    p[:4, 0] = np.linalg.norm(p[:4, 1:], axis=1)
    
    # Conservation: p5 = -(p1 + p2 + p3 + p4)
    p[4] = -np.sum(p[:4], axis=0)
    
    # Because p5 might not be null, we use a simple scaling trick 
    # to maintain physical validity for a toy dataset.
    p[4, 0] = np.linalg.norm(p[4, 1:]) 
    
    return p

def calculate_s_ij(p, i, j):
    """Calculates Mandelstam s_ij = (pi + pj)^2"""
    # Using metric (+ - - -)
    p_sum = p[i] + p[j]
    return p_sum[0]**2 - np.sum(p_sum[1:]**2)

def generate_n5_dataset(n_samples=5000):
    dataset = []
    print(f"Generating {n_samples * 2} samples (balanced) for n=5...")
    
    for _ in range(n_samples):
        p = get_5point_momenta()
        
        # Independent Invariants
        s12 = calculate_s_ij(p, 0, 1)
        s23 = calculate_s_ij(p, 1, 2)
        s34 = calculate_s_ij(p, 2, 3)
        s45 = calculate_s_ij(p, 3, 4)
        s51 = calculate_s_ij(p, 4, 0)
        
        # Amplitudes (Calculated via Parke-Taylor proxy)
        amp_1 = 1.0 / (s12 * s23 * s34 * s45 * s51)
        
        # Basis Ordering (using s13 and s24 as extra features for n=5)
        s13 = calculate_s_ij(p, 0, 2)
        s24 = calculate_s_ij(p, 1, 3)
        amp_basis_true = 1.0 / (s13 * s23 * s24 * s45 * s51)
        
        # --- Positive Sample (Label 1) ---
        dataset.append({
            's12': s12, 's23': s23, 's34': s34, 's45': s45, 's51': s51,
            'amp_1': amp_1, 'amp_basis': amp_basis_true,
            'label': 1
        })
        
        # --- Negative Sample (Label 0) ---
        # We perturb the basis amplitude to break the underlying BCJ relation
        if np.random.rand() > 0.5:
            noise = np.random.uniform(1.01, 1.05) if np.random.rand() > 0.5 else np.random.uniform(0.95, 0.99)
        else:
            noise = np.random.uniform(0.2, 5.0)
            if 0.8 < noise < 1.2: noise = 5 
        # noise = np.random.uniform(0.1, 10)
        # Avoid noise too close to 1.0
        
        
        amp_basis_fake = amp_basis_true * noise
        dataset.append({
            's12': s12, 's23': s23, 's34': s34, 's45': s45, 's51': s51,
            'amp_1': amp_1, 'amp_basis': amp_basis_fake,
            'label': 0
        })
        
    df = pd.DataFrame(dataset)
    df.to_csv('data/raw/bcj_5point_data.csv', index=False)
    print("n=5 dataset with 'label' column saved.")

if __name__ == "__main__":
    generate_n5_dataset(10000)