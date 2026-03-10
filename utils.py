import torch
import numpy as np

def generate_heatmap(center, img_size, heatmap_size, sigma=2.0):
    """
    Generate a 2D Gaussian heatmap centered at 'center'.
    center: (x, y) coordinates in [0, 1] range or image coordinates.
    img_size: (H, W) or (W, H)
    heatmap_size: (HH, WW)
    sigma: standard deviation of Gaussian.
    """
    grid_y, grid_x = torch.meshgrid(torch.arange(heatmap_size[0]), torch.arange(heatmap_size[1]), indexing='ij')
    
    # Scale center to heatmap size
    cx = center[0] * heatmap_size[1] / img_size[1]
    cy = center[1] * heatmap_size[0] / img_size[0]
    
    heatmap = torch.exp(-((grid_x - cx)**2 + (grid_y - cy)**2) / (2 * sigma**2))
    return heatmap

def get_max_location(heatmap):
    """
    Find the peak of the heatmap to get the center coordinates.
    """
    batch_size, channels, h, w = heatmap.shape
    heatmap_flat = heatmap.view(batch_size, channels, -1)
    max_vals, max_idx = torch.max(heatmap_flat, dim=2)
    
    y = max_idx // w
    x = max_idx % w
    
    return x, y, max_vals
