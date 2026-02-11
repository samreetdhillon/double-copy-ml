import numpy as np
import pandas as pd

def generate_klt_data(n_samples=10000):
    dataset = []
    for _ in range(n_samples):
        s12 = np.random.uniform(10, 100)
        s23 = np.random.uniform(10, 100)
        s13 = -(s12 + s23)
        
        # Gluon Amplitudes (Gauge)
        amp_1234 = 1.0 / (s12 * s23)
        amp_1243 = (s12 / s13) * amp_1234 # Using BCJ for the second ordering
        
        # Gravity Amplitude (Target)
        # KLT Relation: M4 = -s12 * A(1,2,3,4) * A(1,2,4,3)
        m4_gravity = -s12 * amp_1234 * amp_1243
        
        dataset.append({
            's12': s12, 's23': s23, 's13': s13,
            'amp_gauge1': amp_1234, 'amp_gauge2': amp_1243,
            'm4_gravity': m4_gravity
        })
    
    return pd.DataFrame(dataset)

if __name__ == "__main__":
    df = generate_klt_data()
    df.to_csv('data/raw/klt_4point_data.csv', index=False)
    print("KLT data generated and saved to data/raw/klt_4point_data.csv")