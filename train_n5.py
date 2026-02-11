import numpy as np
import torch
import pandas as pd
import joblib
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# from src.models.n5_classifier import BCJClassifierN5, train_n5_model
from src.models.n5_classifier import BCJClassifierN5, train_n5_model_refined

def run_n5_experiment():
    # 1. Load n=5 Data
    df = pd.read_csv('data/raw/bcj_5point_data.csv')

    # 2. Log-transform the amplitudes to bring them to a comparable scale with s_ij
    df['amp_1'] = np.log10(df['amp_1'].abs())
    df['amp_basis'] = np.log10(df['amp_basis'].abs())

    df['s12_amp1'] = df['s12'] * df['amp_1']
    df['s23_ampB'] = df['s23'] * df['amp_basis']
   
    # We need to generate 'Fake' data similar to the n=4 step 
    # to have a balanced classification task.
    # (Assuming you've added the perturbation logic to your n5_generator)
    features = ['s12', 's23', 's34', 's45', 's51', 'amp_1', 'amp_basis', 's12_amp1', 's23_ampB']
    X = df[features].values
    y = df['label'].values    
    
    # The 'Residual' feature: how much do the scaled amplitudes differ?
    # In a perfect world, (s12 * amp_1) / (s23 * amp_basis) should be a constant.
    df['bcj_residual'] = (df['s12'] * 10**df['amp_1']) / (df['s23'] * 10**df['amp_basis'])

    features = ['s12', 's23', 's34', 's45', 's51', 'amp_1', 'amp_basis', 's12_amp1', 's23_ampB', 'bcj_residual']
    # Note: Update input_dim to 10 in BCJClassifierN5

    # NOW extract the values for X (this ensures X has 10 columns)
    X = df[features].values
    y = df['label'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Scaled sample:", X_scaled[0])
    
    joblib.dump(scaler, 'outputs/models/scaler_n5.pkl')

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
    
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                             torch.tensor(y_train, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    print("Training n=5 BCJ Classifier...")
    model = train_n5_model_refined(train_loader)
    
    torch.save(model.state_dict(), 'outputs/models/bcj_5point_v1.pth')
    print("n=5 Model saved.")

if __name__ == "__main__":
    run_n5_experiment()