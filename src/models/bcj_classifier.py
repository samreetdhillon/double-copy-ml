# BCJ identity neural network
import torch
import torch.nn as nn
import torch.optim as optim

class BCJClassifier(nn.Module):
    def __init__(self, input_dim=5):
        super(BCJClassifier, self).__init__()
        # 5 inputs -> 32 -> 16 -> 1 output (Binary)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid() 
        )
        
    forward = lambda self, x: self.net(x)

def train_model(train_loader, epochs=20):
    model = BCJClassifier()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(epochs):
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.squeeze(), labels.float())
            loss.backward()
            optimizer.step()
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch} | Loss: {loss.item():.4f}")
            
    return model