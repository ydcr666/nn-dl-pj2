import argparse
import os
import time
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from torchvision.transforms import v2

class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        #self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        #out = self.gelu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        #out = self.gelu(out + identity)
        out = self.relu(out + identity)
        out = self.dropout(out)
        return out


class CIFARResNet(nn.Module):
    def __init__(self, num_classes: int = 10, dropout: float = 0.5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            #nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer1 = ResidualBlock(64, 64, stride=1)
        self.layer2 = ResidualBlock(64, 128, stride=2)
        self.layer3 = ResidualBlock(128, 256, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def save_checkpoint(path, model, optimizer, epoch, best_test_error, args):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_test_error": best_test_error,
        "args": vars(args),
    }
    torch.save(checkpoint, path)

def plot_training_curves(train_losses, test_losses, train_accs, test_accs):
    epochs = range(1, len(train_losses) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    ax_loss.plot(epochs, train_losses, label="Train Loss", marker="o", markersize=3)
    ax_loss.plot(epochs, test_losses, label="Test Loss", marker="s", markersize=3)
    ax_loss.set_ylabel("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    ax_acc.plot(epochs, train_accs, label="Train Accuracy", marker="o", markersize=3)
    ax_acc.plot(epochs, test_accs, label="Test Accuracy", marker="s", markersize=3)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.legend()
    ax_acc.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("./figures/training_curves.png", dpi=150)
    plt.close()


def load_checkpoint(path, model, optimizer=None, device=None):
    checkpoint = torch.load(path, map_location=device or get_device())
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint

parser = argparse.ArgumentParser(description="CIFARNet")
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--lr", type=float, default=0.1)
parser.add_argument("--weight-decay", type=float, default=5e-3)
parser.add_argument("--dropout", type=float, default=0.5)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=2)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=False, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=2)

model = CIFARResNet(num_classes=10, dropout=args.dropout).to(device)

criterion = nn.CrossEntropyLoss()
# criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

optimizer = optim.SGD(
    model.parameters(),
    lr=args.lr,
    momentum=0.9,
    weight_decay=args.weight_decay,
)
#optimizer = optim.Adam(
#    model.parameters(),
#    lr=0.001,
#    weight_decay=args.weight_decay
#)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

best_test_acc = 0.0
best_epoch = 0
train_losses = []
test_losses = []
train_accs = []
test_accs = []
start_time = time.time()

for epoch in range(1, args.epochs + 1):
    train_loss, train_acc = train_one_epoch(
        model, trainloader, criterion, optimizer, device
    )
    test_loss, test_acc = evaluate(
        model, testloader, criterion, device
    )
    scheduler.step()

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)

    print(
        f"Epoch [{epoch:03d}/{args.epochs}] "
        f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
        f"test_loss={test_loss:.4f} test_acc={test_acc:.2f}% "
    )

    if test_acc > best_test_acc:
        best_test_acc = test_acc
        best_epoch = epoch
        save_checkpoint("./checkpoints/cifar_resnet_best.pt", model, optimizer, epoch, best_test_acc, args)

elapsed = time.time() - start_time
print("\nTraining finished.")
print(f"Total training time: {elapsed / 60:.2f} min")
print(f"Best test accuracy: {best_test_acc:.2f}% at epoch {best_epoch}")

checkpoint = load_checkpoint("./checkpoints/cifar_resnet_best.pt", model, device=device)
_, test_acc = evaluate(model, testloader, criterion, device)

print("\nFinal evaluation on test set (best checkpoint):")
print(f"Test accuracy: {test_acc:.2f}%")
print(f"Saved at epoch: {checkpoint['epoch']}")

plot_training_curves(train_losses, test_losses, train_accs, test_accs)