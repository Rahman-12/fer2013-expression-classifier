from torchvision.datasets import ImageFolder
from torchvision import transforms, datasets
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
import torch
import os
import math
from torch.utils.data import WeightedRandomSampler

# Training transforms: includes augmentation (rotation, flip, color jitter) to help generalization
train_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomRotation(10),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=1, contrast=1, saturation=1, hue=0.3),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5), std=(0.5))
])

# Test transforms: no augmentation, just the minimum processing needed for the model
test_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5), std=(0.5))
])


class ferClassifier(nn.Module):
    def __init__(self):
        super(ferClassifier, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128,256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16384, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 7)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# train_dataset: used for actual training, with augmentation applied
# train_val_dataset: same images as train_dataset, but with clean transforms - used to fairly check "did the model learn these images"
# test_dataset: held-out images the model never trains on, for genuine generalization testing
train_dataset = ImageFolder(
    root=r'C:\Users\yusuf\OneDrive\Documents\projects\python _projects\Face expression recognition\train', transform=train_transforms)
train_val_dataset = ImageFolder(
    root=r'C:\Users\yusuf\OneDrive\Documents\projects\python _projects\Face expression recognition\train', transform=test_transforms)
test_dataset = ImageFolder(
    root=r'c:\Users\yusuf\OneDrive\Documents\projects\python _projects\Face expression recognition\test', transform=test_transforms)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ferClassifier().to(device)

# Build one weight per CLASS (7 values), based on how rare each class is.
# Rare classes (e.g. disgust) get a higher weight, common classes (e.g. happy) get a lower weight.
# Square root is applied to soften the gap between rare and common classes.
amount_classes = []
for item in train_dataset.classes:
    class_amount = len(os.listdir(os.path.join(
        r'C:\Users\yusuf\OneDrive\Documents\projects\python _projects\Face expression recognition\train', item)))
    class_weights = len(train_dataset) / \
        (len(train_dataset.classes) * class_amount)
    class_weights = math.sqrt(class_weights)
    amount_classes.append(class_weights)

# Expand the 7 per-class weights into one weight per IMAGE (28,709 values).
# Each image gets the weight belonging to its own class, via train_dataset.targets (the class index of every image).
# This runs once, after the class-weight loop above has finished (not nested inside it).
img_weights = []
for i in range(0, len(train_dataset)):
    num = train_dataset.targets[i]
    img_weights.append(amount_classes[num])

amount_classes = torch.tensor(amount_classes).to(device)

# Plain, unweighted loss - balancing now happens via sampling (which images get picked), not via loss penalties
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# WeightedRandomSampler: picks images with probability proportional to img_weights,
# so rare classes (like disgust) get shown far more often than their raw count would normally allow.
# replacement=True is required, since rare-class images must be reused multiple times per epoch to reach balance.
sampler = WeightedRandomSampler(
    img_weights, len(train_dataset), replacement=True)

# train_loader now uses sampler= instead of shuffle=True - the sampler IS the (weighted) shuffling logic
train_loader = DataLoader(train_dataset, batch_size=256,
                           sampler=sampler, num_workers=0)
train_val_loader = DataLoader(train_val_dataset, batch_size=16,
                               shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=16,
                          shuffle=False, num_workers=0)

# for i in train_dataset.classes:
#     h=os.listdir(os.path.join(r'C:\Users\yusuf\OneDrive\Documents\projects\python _projects\Face expression recognition\train', i))
#     print(f'{i}:{len(h)}')

num_epochs = 60

for epoch in range(num_epochs):
    acc = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        acc += loss
        loss.backward()
        optimizer.step()
    print(f'Epoch {epoch+1}/{num_epochs}, Loss: {acc/(len(train_loader)):.4f}')


torch.save(model, 'fcam_model.pt')
# Test accuracy - clean, unseen images the model never trained on (true generalization check)
model.eval()
with torch.no_grad():
    amt = 0
    my_list = []
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        _, predicted = torch.max(model(images), 1)
        my_list.extend(predicted.tolist())
        amt += torch.sum(predicted == labels)
    print((amt/7178)*100)
    print(my_list)

# Augmented training accuracy - training images, but still passed through random rotation/flip/jitter (train_loader's transform)
model.eval()
with torch.no_grad():
    amt = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        _, predicted = torch.max(model(images), 1)
        amt += torch.sum(predicted == labels)
    print((amt/28709)*100)

# Clean training accuracy - same training images, but with test_transforms (no augmentation), for a fair "did it learn these images" check
with torch.no_grad():
    amt = 0
    for images, labels in train_val_loader:
        images, labels = images.to(device), labels.to(device)
        _, predicted = torch.max(model(images), 1)
        amt += torch.sum(predicted == labels)
    print((amt/28709)*100)