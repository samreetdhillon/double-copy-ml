import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import joblib
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.models.klt_regressor import KLTRegressor

def run_klt_experiment():
    # 1. Load KLT Data
    df = pd.read_csv('data/raw/klt_4point_data.csv')
    
    # Features: s12, s23, s13, amp_gauge1, amp_gauge2
    X = df[['s12', 's23', 's13', 'amp_gauge1', 'amp_gauge2']].values
    # Target: m4_gravity
    y = df['m4_gravity'].values.reshape(-1, 1)

    # 2. Preprocessing (Crucial for regression!)
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)

    joblib.dump(scaler_X, 'outputs/models/klt_scaler_X.pkl')
    joblib.dump(scaler_y, 'outputs/models/klt_scaler_y.pkl')

    # 3. Split and Load
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2)
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                             torch.tensor(y_train, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    # 4. Model, Loss, Optimizer
    model = KLTRegressor(input_dim=5)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 5. Training Loop
    print("Training KLT Regressor (Gauge^2 -> Gravity)...")
    for epoch in range(50):
        epoch_loss = 0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch} | MSE Loss: {epoch_loss/len(train_loader):.6f}")

    torch.save(model.state_dict(), 'outputs/models/klt_regressor_v1.pth')
    print("KLT Model saved.")

if __name__ == "__main__":
    run_klt_experiment()