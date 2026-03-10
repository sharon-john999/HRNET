import torch
import torch.nn as nn
import torch.optim as optim
from models.hrnet import build_hrnet_w32
from data_loader import build_dataloader
import os

# Configuration
ROOT_DIR = r"c:\Users\Sharon\Desktop\skylark"
LABEL_FILE = r"c:\Users\Sharon\Desktop\skylark\gcp_marks.json"
BATCH_SIZE = 4
NUM_CLASSES = 4 # none:0, cross:1, square:2, l-shape:3
LR = 0.0001
EPOCHS = 5

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize model
    model = build_hrnet_w32(num_classes=NUM_CLASSES).to(device)
    
    # Define losses
    criterion_heatmap = nn.MSELoss()
    criterion_classification = nn.CrossEntropyLoss()
    
    # Optimizer and Scaler for Mixed Precision
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))
    
    # Load data
    dataloader = build_dataloader(ROOT_DIR, LABEL_FILE, batch_size=BATCH_SIZE)
    
    print(f"Starting training on {len(dataloader.dataset)} images...")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for i, (images, heatmaps, classes) in enumerate(dataloader):
            images = images.to(device)
            heatmaps = heatmaps.to(device)
            classes = classes.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass with Autocast
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                pred_heatmaps, pred_classes = model(images)
                loss_hm = criterion_heatmap(pred_heatmaps, heatmaps)
                loss_cls = criterion_classification(pred_classes, classes)
                loss = loss_hm * 10.0 + loss_cls
            
            # Backward pass with Scaler
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            
            if (i + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}], Step [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Average Loss: {avg_loss:.4f}")
        
        # Save checkpoint
        torch.save(model.state_dict(), f'hrnet_gcp_epoch_{epoch+1}.pth')

if __name__ == "__main__":
    train()
