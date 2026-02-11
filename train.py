import joblib
import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.models.bcj_classifier import BCJClassifier, train_model

def run_experiment():
    # 1. Load Data
    df = pd.read_csv('data/raw/bcj_4point_data.csv')
    
    # Features: s12, s23, s13, amp_1, amp_2 | Target: label
    X = df[['s12', 's23', 's13', 'amp_1', 'amp_2']].values
    y = df['label'].values

    # 2. Preprocessing
    # Standardizing features is crucial for neural networks to converge
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Convert to PyTorch Tensors
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                             torch.tensor(y_train, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    # 4. Training
    print("Starting training on BCJ Relations...")
    model = train_model(train_loader, epochs=30)

    # 5. Save the model
    torch.save(model.state_dict(), 'outputs/models/bcj_4point_v1.pth')
    print("Model saved to outputs/models/")

    joblib.dump(scaler, 'outputs/models/scaler.pkl')
    
if __name__ == "__main__":
    run_experiment()