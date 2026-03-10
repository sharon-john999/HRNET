# Model Architecture Selection

**Selected Model**: HRNet-W32 (High-Resolution Net)

## 2. Decision Rationale: Why HRNet?

### A. High-Resolution Representation Preservation
Traditional backbone architectures (like ResNet or VGG) rely on sequential downsampling (pooling/strided convolutions). This reduces images to very small feature maps which destroys the spatial precision needed for GCP localization. 
- **HRNet Advantage**: It maintains a high-resolution branch throughout the entire network. This ensures that the spatial information required to pinpoint a center coordinate remains intact.

### B. Parallel Multi-Scale Fusion
GCP tasks require both:
1. **Local Precision**: To find the exact pixel of the "center".
2. **Global Context**: To understand the overall structure (Shape Classification).
- **HRNet Advantage**: It starts with a high-resolution sub-stream and gradually adds low-resolution streams in parallel. Repeated multi-scale fusion across these streams ensures that the high-resolution features are "aware" of the global semantics, improving both localization and classification accuracy.

### C. Heatmap-Based Localization
Unlike direct coordinate regression , HRNet is designed to produce 2D heatmaps.
- **Decision**: Heatmaps are more robust to noise and provide a spatial probability distribution, which is the gold standard for keypoint localization tasks.

## 3. Configuration Choice: HRNet-W32
The "W32" (width 32) variant was chosen as it provides a premium balance between:
- **Accuracy**: Sufficiently deep and wide to handle real-world variations (noise, lighting, occlusion).
- **Efficiency**: Can be trained on consumer-grade GPUs (like the RTX 3050) using optimizations like Mixed Precision (AMP).

## 4. Architectural Enhancements
To meet the hackathon's dual-task requirement, we implemented a **Dual-Head** structure:
1. **Heatmap Head**: A convolution-based branch operating on the $1/4$ resolution features for precise point detection.
2. **Classification Head**: A Global Average Pooling (GAP) branch that aggregates features from all multi-resolution streams to provide a label for the marker's physical shape.




###### I havent used the test_dataset and some missing folders the train_dataset folders because I couldnt download those dataset from the drive(it was showing as zipping, but wasnt getting downloaded)