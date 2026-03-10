import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import json

class GCPDataset(Dataset):
    """
    Dataset for GCP Keypoint and Shape Classification for the Hackathon.
    """
    SHAPE_TO_ID = {
        "none": 0,
        "cross": 1,
        "square": 2,
        "l-shape": 3,
        "l-shaped": 3
    }

    def __init__(self, root_dir, label_file, image_size=(1024, 672), heatmap_size=(168, 256)):
        self.root_dir = root_dir
        self.image_size = image_size
        self.heatmap_size = heatmap_size
        self.transform = T.Compose([
            T.Resize(image_size[::-1]),  # Resize expects (H, W) or specific size
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Load labels from gcp_marks.json
        self.samples = []
        if os.path.exists(label_file):
            with open(label_file, 'r') as f:
                data = json.load(f)
            
            for rel_path, info in data.items():
                # Resolve full path. The JSON paths are relative to the root containing train_dataset
                # Example: "scout_971/.../image.JPG"
                # Root is c:\Users\Sharon\Desktop\skylark
                # We should check if the image exists in ROOT_DIR or ROOT_DIR/train_dataset
                full_path = os.path.join(self.root_dir, rel_path)
                if not os.path.exists(full_path):
                    # Try prefixing with train_dataset if not found
                    alt_path = os.path.join(self.root_dir, "train_dataset", rel_path)
                    if os.path.exists(alt_path):
                        full_path = alt_path
                    else:
                        continue # Skip missing images
                
                mark = info.get("mark", {})
                shape_str = str(info.get("verified_shape", "none")).lower()
                shape_id = self.SHAPE_TO_ID.get(shape_str, 0)
                
                self.samples.append({
                    "path": full_path,
                    "center": [mark.get("x", 0), mark.get("y", 0)],
                    "shape_id": shape_id
                })
            print(f"Loaded {len(self.samples)} valid samples from {label_file}")
        else:
            raise FileNotFoundError(f"Label file {label_file} not found.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample['path']).convert('RGB')
        orig_w, orig_h = image.size
        
        # Normalize coordinates relative to original size for heatmap generation
        # heatmap utils expect [0,1] or we scale them inside. 
        # Here we scale them to 0-1 for generate_heatmap to handle scaling to heatmap_size
        norm_center = [sample['center'][0] / orig_w, sample['center'][1] / orig_h]
        
        # Input image
        input_tensor = self.transform(image)
        
        # Heatmap for center (center is relative to 1x1 image, then scaled to heatmap_size)
        from utils import generate_heatmap
        heatmap = generate_heatmap(norm_center, (1, 1), self.heatmap_size)
        
        return input_tensor, heatmap.unsqueeze(0), torch.tensor(sample['shape_id'], dtype=torch.long)

def build_dataloader(root_dir, label_file=None, batch_size=4, shuffle=True, image_size=(1024, 672), heatmap_size=(168, 256)):
    dataset = GCPDataset(root_dir, label_file, image_size=image_size, heatmap_size=heatmap_size)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)
