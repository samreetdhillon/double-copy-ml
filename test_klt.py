import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from src.models.klt_regressor import KLTRegressor

def validate_klt():
    # 1. Load Model and Scalers
    model = KLTRegressor(input_dim=5)
    model.load_state_dict(torch.load('outputs/models/klt_regressor_v1.pth'))
    model.eval()
    
    scaler_X = joblib.load('outputs/models/klt_scaler_X.pkl')
    scaler_y = joblib.load('outputs/models/klt_scaler_y.pkl')

    # 2. Load the data (or generate a small validation set)
    df = pd.read_csv('data/raw/klt_4point_data.csv').sample(500)
    X_raw = df[['s12', 's23', 's13', 'amp_gauge1', 'amp_gauge2']].values
    y_true = df['m4_gravity'].values.reshape(-1, 1)

    # 3. Predict
    X_scaled = scaler_X.transform(X_raw)
    with torch.no_grad():
        y_pred_scaled = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
    
    # Inverse transform to get back to physical units
    y_pred = scaler_y.inverse_transform(y_pred_scaled)

    # 4. Plotting
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5, color='purple', label='Model Predictions')
    
    # Diagonal line
    lims = [np.min([y_true.min(), y_pred.min()]), np.max([y_true.max(), y_pred.max()])]
    plt.plot(lims, lims, 'r--', alpha=0.75, zorder=0, label='Ideal (Theoretical)')
    
    plt.xlabel('Theoretical Gravity Amplitude ($M_4$)')
    plt.ylabel('Predicted Gravity Amplitude ($\hat{M}_4$)')
    plt.title('KLT Relation: Machine Learning vs. Theoretical Gravity')
    plt.legend()
    plt.grid(True)
    plt.savefig('outputs/plots/klt_parity_plot.png')
    plt.show()

    # Calculate R-squared or Error percentage
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    print(f"Validation Complete. Mean Absolute Percentage Error: {mape:.2f}%")

if __name__ == "__main__":
    validate_klt()