import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from models.hrnet import build_hrnet_w32
from utils import get_max_location
import os
import matplotlib.pyplot as plt

def inference(img_path, model_path, num_classes=4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_hrnet_w32(num_classes=num_classes).to(device)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded weights from {model_path}")
    else:
        print(f"Error: model weights {model_path} not found.")
        return

    model.eval()
    
    # Preprocess image
    image = Image.open(img_path).convert('RGB')
    orig_w, orig_h = image.size
    
    transform = T.Compose([
        T.Resize((672, 1024)), # Must match training resolution
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        heatmap, classes = model(input_tensor)
        
        # Get localized center (in heatmap coordinates)
        x, y, conf = get_max_location(heatmap)
        
        # Heatmap size is 1/4 of input size (168, 256)
        # Input size is (672, 1024)
        # Scale back to original image size
        final_x = x.item() * 4 * orig_w / 1024
        final_y = y.item() * 4 * orig_h / 672
        
        # Get predicted shape class
        class_id = torch.argmax(classes, dim=1).item()
        ID_TO_SHAPE = {0: "None", 1: "Cross", 2: "Square", 3: "L-Shape"}
        shape_name = ID_TO_SHAPE.get(class_id, "Unknown")
        
    print(f"Image: {os.path.basename(img_path)}")
    print(f"  Predicted Center: ({final_x:.1f}, {final_y:.1f})")
    print(f"  Confidence: {conf.item():.4f}")
    print(f"  Shape: {shape_name} ({class_id})")
    return final_x, final_y, shape_name

def run_subset_test(root_dir, model_path, n=5):
    import random
    all_images = []
    for subdir, _, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg')):
                all_images.append(os.path.join(subdir, file))
    
    subset = random.sample(all_images, min(n, len(all_images)))
    print(f"Running inference on a subset of {len(subset)} images...")
    for img_path in subset:
        inference(img_path, model_path)

if __name__ == "__main__":
    MODEL_PATH = "hrnet_gcp_epoch_5.pth"
    TRAIN_DIR = r"c:\Users\Sharon\Desktop\skylark\train_dataset"
    run_subset_test(TRAIN_DIR, MODEL_PATH, n=5)
