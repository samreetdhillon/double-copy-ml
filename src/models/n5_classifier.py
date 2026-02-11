import torch
import torch.nn as nn
import torch.optim as optim

class BCJClassifierN5(nn.Module):
    def __init__(self, input_dim=10): # 5 s_ij + 2 amplitudes
        super(BCJClassifierN5, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1), # Prevents memorizing the noise
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 1),
           # nn.Sigmoid()
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
        
    def forward(self, x):
        return self.net(x)

def train_n5_model(train_loader, epochs=100):
    model = BCJClassifierN5()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([0.5]))
    optimizer = optim.Adam(model.parameters(), lr=0.001) # Lower LR for stability
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.squeeze(), labels.float())
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if epoch % 10 == 0:
            print(f"Epoch {epoch} | Avg Loss: {total_loss/len(train_loader):.4f}")
            
        scheduler.step(total_loss/len(train_loader))
        
    return model

def train_n5_model_refined(train_loader, epochs=100):
    model = BCJClassifierN5()
    # weight=tensor([2.0]) tells the model to care twice as much about label 0
    # This is a bit of a 'physics-hammer' to enforce strictness
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([0.5]))
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            
            # Apply higher penalty for False Positives
            loss = criterion(outputs.view(-1), labels.float())
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss/len(train_loader)
        scheduler.step(avg_loss)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch} | Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']}")
            
    return model