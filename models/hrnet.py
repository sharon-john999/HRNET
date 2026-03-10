import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------------------------------
# HRNet-W32 Backbone for GCP Keypoint Localization & Shape Classification
# ----------------------------------------------------------------------------------------------------------------------

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)

class HighResolutionModule(nn.Module):
    def __init__(self, num_branches, blocks, num_blocks, num_inchannels, num_channels, multi_scale_output=True):
        super(HighResolutionModule, self).__init__()
        self.num_branches = num_branches
        self.multi_scale_output = multi_scale_output
        self.branches = self._make_branches(num_branches, blocks, num_blocks, num_channels)
        self.fuse_layers = self._make_fuse_layers(num_branches, num_channels, multi_scale_output)
        self.relu = nn.ReLU(inplace=True)

    def _make_branches(self, num_branches, blocks, num_blocks, num_channels):
        branches = []
        for i in range(num_branches):
            branches.append(self._make_one_branch(i, blocks, num_blocks, num_channels))
        return nn.ModuleList(branches)

    def _make_one_branch(self, branch_index, blocks, num_blocks, num_channels, stride=1):
        layers = []
        layers.append(blocks(num_channels[branch_index], num_channels[branch_index], stride))
        for i in range(1, num_blocks[branch_index]):
            layers.append(blocks(num_channels[branch_index], num_channels[branch_index]))
        return nn.Sequential(*layers)

    def _make_fuse_layers(self, num_branches, num_channels, multi_scale_output):
        fuse_layers = []
        for i in range(num_branches if multi_scale_output else 1):
            fuse_layer = []
            for j in range(num_branches):
                if j > i:
                    fuse_layer.append(nn.Sequential(
                        nn.Conv2d(num_channels[j], num_channels[i], 1, bias=False),
                        nn.BatchNorm2d(num_channels[i]),
                        nn.Upsample(scale_factor=2**(j - i), mode='nearest')))
                elif j == i:
                    fuse_layer.append(None)
                else:
                    conv3x3s = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            conv3x3s.append(nn.Sequential(
                                nn.Conv2d(num_channels[j], num_channels[i], 3, 2, 1, bias=False),
                                nn.BatchNorm2d(num_channels[i])))
                        else:
                            conv3x3s.append(nn.Sequential(
                                nn.Conv2d(num_channels[j], num_channels[j], 3, 2, 1, bias=False),
                                nn.BatchNorm2d(num_channels[j]),
                                nn.ReLU(inplace=True)))
                    fuse_layer.append(nn.Sequential(*conv3x3s))
            fuse_layers.append(nn.ModuleList(fuse_layer))
        return nn.ModuleList(fuse_layers)

    def forward(self, x):
        if self.num_branches == 1: return [self.branches[0](x[0])]
        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])
        x_fuse = []
        for i in range(len(self.fuse_layers)):
            y = x[0] if i == 0 else self.fuse_layers[i][0](x[0])
            for j in range(1, self.num_branches):
                if i == j: y = y + x[j]
                else: y = y + self.fuse_layers[i][j](x[j])
            x_fuse.append(self.relu(y))
        return x_fuse

class HRNetW32(nn.Module):
    def __init__(self, num_classes=10):
        super(HRNetW32, self).__init__()
        # Stem
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # Stage 1
        self.layer1 = self._make_layer(Bottleneck, 64, 64, 4)
        
        # Stage 2
        self.transition1 = self._make_transition_layer([256], [32, 64])
        self.stage2 = nn.Sequential(HighResolutionModule(2, BasicBlock, [4, 4], [32, 64], [32, 64]))

        # Stage 3
        self.transition2 = self._make_transition_layer([32, 64], [32, 64, 128])
        self.stage3 = nn.Sequential(
            HighResolutionModule(3, BasicBlock, [4, 4, 4], [32, 64, 128], [32, 64, 128]),
            HighResolutionModule(3, BasicBlock, [4, 4, 4], [32, 64, 128], [32, 64, 128]),
            HighResolutionModule(3, BasicBlock, [4, 4, 4], [32, 64, 128], [32, 64, 128])
        )

        # Stage 4
        self.transition3 = self._make_transition_layer([32, 64, 128], [32, 64, 128, 256])
        self.stage4 = nn.Sequential(
            HighResolutionModule(4, BasicBlock, [4, 4, 4, 4], [32, 64, 128, 256], [32, 64, 128, 256]),
            HighResolutionModule(4, BasicBlock, [4, 4, 4, 4], [32, 64, 128, 256], [32, 64, 128, 256])
        )

        # --------------------------------------------------------------------------------------------------------------
        # Head 1: Heatmap for Center Localization (using the highest resolution branch, 1/4 size)
        # --------------------------------------------------------------------------------------------------------------
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0)
        )

        # --------------------------------------------------------------------------------------------------------------
        # Head 2: Shape Classification (Global Average Pooling on combined branches)
        # --------------------------------------------------------------------------------------------------------------
        self.class_head = nn.Sequential(
            nn.Conv2d(32 + 64 + 128 + 256, 1024, kernel_size=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1024, num_classes)
        )

    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion))
        layers = []
        layers.append(block(inplanes, planes, stride, downsample))
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(inplanes, planes))
        return nn.Sequential(*layers)

    def _make_transition_layer(self, num_channels_pre_layer, num_channels_cur_layer):
        num_branches_cur = len(num_channels_cur_layer)
        num_branches_pre = len(num_channels_pre_layer)
        transition_layers = []
        for i in range(num_branches_cur):
            if i < num_branches_pre:
                if num_channels_cur_layer[i] != num_channels_pre_layer[i]:
                    transition_layers.append(nn.Sequential(
                        nn.Conv2d(num_channels_pre_layer[i], num_channels_cur_layer[i], 3, 1, 1, bias=False),
                        nn.BatchNorm2d(num_channels_cur_layer[i]),
                        nn.ReLU(inplace=True)))
                else:
                    transition_layers.append(None)
            else:
                conv3x3s = []
                for j in range(i + 1 - num_branches_pre):
                    inchannels = num_channels_pre_layer[-1]
                    outchannels = num_channels_cur_layer[i] if j == i - num_branches_pre else inchannels
                    conv3x3s.append(nn.Sequential(
                        nn.Conv2d(inchannels, outchannels, 3, 2, 1, bias=False),
                        nn.BatchNorm2d(outchannels),
                        nn.ReLU(inplace=True)))
                transition_layers.append(nn.Sequential(*conv3x3s))
        return nn.ModuleList(transition_layers)

    def forward(self, x):
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        # Stage 1
        x = self.layer1(x)
        
        # Stage 2
        x_list = []
        for i in range(2):
            if self.transition1[i] is not None:
                x_list.append(self.transition1[i](x))
            else:
                x_list.append(x)
        y_list = self.stage2[0](x_list)

        # Stage 3
        x_list = []
        for i in range(3):
            if self.transition2[i] is not None:
                if i < 2: x_list.append(self.transition2[i](y_list[i]))
                else: x_list.append(self.transition2[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        for mod in self.stage3: y_list = mod(x_list); x_list = y_list

        # Stage 4
        x_list = []
        for i in range(4):
            if self.transition3[i] is not None:
                if i < 3: x_list.append(self.transition3[i](y_list[i]))
                else: x_list.append(self.transition3[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        for mod in self.stage4: y_list = mod(x_list); x_list = y_list

        # Final Feature Preparation (combining multi-resolution branches for classification)
        # Resize all to match the smallest resolution (1/32) and concatenate
        res_0 = y_list[0] # 1/4
        res_1 = y_list[1] # 1/8
        res_2 = y_list[2] # 1/16
        res_3 = y_list[3] # 1/32

        # 1. Heatmap Head (uses 1/4 resolution)
        heatmap = self.heatmap_head(res_0)

        # 2. Classification Head (combines all)
        # Upsample all to 1/4 and concat
        s0 = res_0.shape[-2:]
        res_1_up = F.interpolate(res_1, size=s0, mode='bilinear', align_corners=True)
        res_2_up = F.interpolate(res_2, size=s0, mode='bilinear', align_corners=True)
        res_3_up = F.interpolate(res_3, size=s0, mode='bilinear', align_corners=True)
        
        combined_features = torch.cat([res_0, res_1_up, res_2_up, res_3_up], dim=1)
        classes = self.class_head(combined_features)

        return heatmap, classes

def build_hrnet_w32(num_classes=10):
    return HRNetW32(num_classes=num_classes)

if __name__ == "__main__":
    model = build_hrnet_w32(num_classes=5)
    dummy_input = torch.randn(1, 3, 224, 224)
    hm, cls = model(dummy_input)
    print(f"Heatmap shape: {hm.shape}") # Expect (1, 1, 56, 56)
    print(f"Classes shape: {cls.shape}") # Expect (1, 5)
