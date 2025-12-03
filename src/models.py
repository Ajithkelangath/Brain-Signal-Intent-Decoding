import torch
import torch.nn as nn
import torchvision.models as models

class EEGNet(nn.Module):
    """
    EEGNet implementation for Motor Imagery classification.
    Based on Lawhern et al., 2018.
    """
    def __init__(self, nb_classes=4, Chans=22, Samples=1000, 
                 dropoutRate=0.5, kernLength=64, F1=8, D=2, F2=16, norm_rate=0.25):
        super(EEGNet, self).__init__()
        self.Chans = Chans
        self.Samples = Samples
        
        # Block 1
        self.conv1 = nn.Conv2d(1, F1, (1, kernLength), padding=(0, kernLength // 2), bias=False)
        self.batchnorm1 = nn.BatchNorm2d(F1, False)
        self.depthwiseConv = nn.Conv2d(F1, F1 * D, (Chans, 1), groups=F1, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(F1 * D, False)
        self.activation = nn.ELU()
        self.avgpool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropoutRate)
        
        # Block 2
        self.separableConv = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False)
        self.batchnorm3 = nn.BatchNorm2d(F2, False)
        self.avgpool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropoutRate)
        
        # Classification Layer
        # Calculate output size after pooling
        # Input: (1, Samples) -> Conv1 -> (F1, Samples) -> Pool1(4) -> (F1, Samples/4)
        # Depthwise -> (F1*D, Samples/4) -> Pool2(8) -> (F2, Samples/32)
        self.flatten_size = F2 * (Samples // 32)
        self.fc = nn.Linear(self.flatten_size, nb_classes)

    def forward(self, x):
        # Input shape: (Batch, Chans, Samples)
        # Reshape to (Batch, 1, Chans, Samples) for 2D Conv
        x = x.unsqueeze(1)
        
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.depthwiseConv(x)
        x = self.batchnorm2(x)
        x = self.activation(x)
        x = self.avgpool1(x)
        x = self.dropout1(x)
        
        x = self.separableConv(x)
        x = self.batchnorm3(x)
        x = self.activation(x)
        x = self.avgpool2(x)
        x = self.dropout2(x)
        
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class TransferLearningModel(nn.Module):
    """
    Transfer Learning using ResNet50.
    Input: Spectrogram images (Batch, 3, Freq, Time)
    """
    def __init__(self, nb_classes=4, freeze_base=True, dropout_rate=0.5):
        super(TransferLearningModel, self).__init__()
        
        # Load pre-trained ResNet50
        self.base_model = models.resnet50(pretrained=True)
        
        if freeze_base:
            for param in self.base_model.parameters():
                param.requires_grad = False
        
        # Replace the final fully connected layer with dropout
        num_ftrs = self.base_model.fc.in_features
        self.base_model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_ftrs, nb_classes)
        )

    def forward(self, x):
        # Input x should be (Batch, 3, H, W)
        return self.base_model(x)

if __name__ == "__main__":
    # Test EEGNet
    model = EEGNet(Chans=22, Samples=1000)
    x = torch.randn(2, 22, 1000)
    y = model(x)
    print(f"EEGNet Output shape: {y.shape}")
    
    # Test Transfer Learning
    tl_model = TransferLearningModel()
    x_spec = torch.randn(2, 3, 224, 224) # ResNet expects 224x224
    y_tl = tl_model(x_spec)
    print(f"Transfer Learning Output shape: {y_tl.shape}")
