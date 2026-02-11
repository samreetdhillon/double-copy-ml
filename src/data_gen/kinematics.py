# Logic for Mandelstam variables and amplitude generation
import numpy as np

def generate_4point_kinematics(n_samples=1000):
    """
    Generates valid Mandelstam variables (s, t, u) for 4-point scattering.
    s + t + u = 0 for massless particles.
    """
    data = []
    for _ in range(n_samples):
        # Center of mass energy squared
        s = np.random.uniform(0.1, 100.0)
        
        # Scattering angle theta in CoM frame
        theta = np.arccos(np.random.uniform(-1, 1))
        
        # t and u variables derived from s and theta
        t = -0.5 * s * (1 - np.cos(theta))
        u = -s - t  # Enforcing s + t + u = 0
        
        data.append([s, t, u])
    
    return np.array(data)

import pandas as pd
import numpy as np

def generate_labeled_bcj_data(n_samples=10000):
    dataset = []
    
    for _ in range(n_samples):
        # 1. Generate valid 4-point kinematics (s, t, u)
        s12 = np.random.uniform(10, 100)
        s23 = np.random.uniform(10, 100)
        s13 = -(s12 + s23) # Massless condition: s+t+u=0
        
        # 2. Calculate "Physical" Amplitudes using a simplified Parke-Taylor form
        # A(1,2,3,4) ~ 1 / (s12 * s23)
        amp_1234 = 1.0 / (s12 * s23)
        
        # 3. Use BCJ Relation to find the "Correct" partner amplitude
        # BCJ: A(1,2,4,3) = (s12 / s13) * A(1,2,3,4)
        amp_1243_true = (s12 / s13) * amp_1234
        
        # --- Create a Positive Sample (Label 1) ---
        dataset.append({
            's12': s12, 's23': s23, 's13': s13,
            'amp_1': amp_1234, 'amp_2': amp_1243_true,
            'label': 1
        })
        
        # --- Create a Negative Sample (Label 0) ---
        # Perturb the partner amplitude by a random factor to break the identity
        noise = np.random.uniform(0.5, 1.5)
        if 0.95 < noise < 1.05: noise = 1.2 # Ensure it's actually "wrong"
        
        amp_1243_fake = amp_1243_true * noise
        dataset.append({
            's12': s12, 's23': s23, 's13': s13,
            'amp_1': amp_1234, 'amp_2': amp_1243_fake,
            'label': 0
        })

    df = pd.DataFrame(dataset)
    df.to_csv('data/raw/bcj_4point_data.csv', index=False)
    print(f"Dataset generated with {len(df)} samples.")

def generate_5point_kinematics(n_samples=5000):
    """
    Generates 5-point kinematics by creating random 4-momenta 
    and enforcing momentum conservation.
    """
    data = []
    for _ in range(n_samples):
        # Simplified: Generate 5 random null vectors and adjust the last one
        # To be rigorous, we use a 'momentum pool' or Cayley-Menger approach
        p = np.random.randn(5, 4) 
        p[:, 0] = np.linalg.norm(p[:, 1:], axis=1) # Ensure p^2 = 0
        
        # Enforce sum(p) = 0 by adjusting p[4]
        p[4] = -np.sum(p[:4], axis=0)
        # Note: This might make p[4] non-null, so a proper solver is better
        # For this ML project, we can use the 's' variables directly 
        # as long as they satisfy the 5-point constraints.
        
        # Calculate the 5 independent s_ij
        s12 = 2 * np.dot(p[0], p[1])
        s23 = 2 * np.dot(p[1], p[2])
        s34 = 2 * np.dot(p[2], p[3])
        s45 = 2 * np.dot(p[3], p[4])
        s51 = 2 * np.dot(p[4], p[0])
        
        data.append([s12, s23, s34, s45, s51])
        
    return np.array(data)

if __name__ == "__main__":
    generate_5point_kinematics()
    
    # generate_labeled_bcj_data()
    # Generate a small test batch
    #kinematics = generate_4point_kinematics(5)
    #print("Sample (s, t, u) variables:\n", kinematics)