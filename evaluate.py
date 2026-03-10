import torch
import json
import os
from PIL import Image
import torchvision.transforms as T
from models.hrnet import build_hrnet_w32
from utils import get_max_location
from data_loader import GCPDataset

def evaluate_and_save(root_dir, label_file, model_path, output_json, n_samples=20):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating on {device}...")
    
    # Load model
    model = build_hrnet_w32(num_classes=4).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Load dataset
    dataset = GCPDataset(root_dir, label_file, image_size=(1024, 672), heatmap_size=(168, 256))
    
    # Prepare transformation
    transform = T.Compose([
        T.Resize((672, 1024)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    ID_TO_SHAPE = {0: "None", 1: "Cross", 2: "Square", 3: "L-Shape"}
    results = {}
    
    # Sample indices
    import random
    indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
    
    for idx in indices:
        sample = dataset.samples[idx]
        img_path = sample['path']
        rel_path = os.path.relpath(img_path, root_dir)
        actual_center = sample['center']
        actual_shape = ID_TO_SHAPE.get(sample['shape_id'], "Unknown")
        
        # Inference
        image = Image.open(img_path).convert('RGB')
        orig_w, orig_h = image.size
        input_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            heatmap, classes = model(input_tensor)
            x, y, conf = get_max_location(heatmap)
            
            # Scale back to original image size
            pred_x = x.item() * 4 * orig_w / 1024
            pred_y = y.item() * 4 * orig_h / 672
            
            pred_class_id = torch.argmax(classes, dim=1).item()
            pred_shape = ID_TO_SHAPE.get(pred_class_id, "Unknown")
        
        results[rel_path] = {
            "actual": {
                "center": actual_center,
                "shape": actual_shape
            },
            "predicted": {
                "center": [float(pred_x), float(pred_y)],
                "shape": pred_shape,
                "confidence": float(conf.item())
            },
            "error_pixels": ((actual_center[0] - pred_x)**2 + (actual_center[1] - pred_y)**2)**0.5
        }
        print(f"Processed: {os.path.basename(img_path)} - Error: {results[rel_path]['error_pixels']:.2f}px")

    with open(output_json, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {output_json}")

if __name__ == "__main__":
    ROOT_DIR = r"c:\Users\Sharon\Desktop\skylark"
    LABEL_FILE = r"c:\Users\Sharon\Desktop\skylark\gcp_marks.json"
    MODEL_PATH = "hrnet_gcp_epoch_5.pth"
    OUTPUT_JSON = "results.json"
    
    evaluate_and_save(ROOT_DIR, LABEL_FILE, MODEL_PATH, OUTPUT_JSON, n_samples=20)
