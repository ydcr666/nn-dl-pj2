import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
import time
from tqdm import tqdm as tqdm
from IPython import display

from models.vgg import VGG_A, VGG_A_BatchNorm, get_number_of_parameters
# from models.vgg import VGG_A_BatchNorm # you need to implement this network
from data.loaders import get_cifar_loader

# ## Constants (parameters) initialization
device_id = [0,1,2,3]
num_workers = 4
batch_size = 128

module_path = os.path.dirname(os.getcwd())
home_path = os.path.dirname(os.path.abspath(__file__))
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')
data_root = os.path.join(home_path, '..', '..', 'data')
os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)

# Make sure you are using the right device.
device_id = device_id
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(device))


# This function is used to calculate the accuracy of model classification
def get_accuracy(model, loader):
    ## --------------------
    # Add code as needed
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total
    ## --------------------


# Set a random seed to ensure reproducible results
def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu': 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def plot_training_curves(learning_curve, train_accuracy_curve, val_accuracy_curve,
                         save_path, title='VGG-A Training Curves'):
    epochs = range(1, len(learning_curve) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, learning_curve, marker='o', markersize=3, label='Train Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_accuracy_curve, marker='o', markersize=3, label='Train Acc')
    axes[1].plot(epochs, val_accuracy_curve, marker='s', markersize=3, label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Accuracy')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved training curves to {save_path}")


def plot_comparison(result_no_bn, result_bn, save_path):
    epochs = range(1, len(result_no_bn['learning_curve']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, result_no_bn['learning_curve'], marker='o', markersize=3, label='VGG-A (No BN)')
    axes[0].plot(epochs, result_bn['learning_curve'], marker='s', markersize=3, label='VGG-A (BN)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Train Loss')
    axes[0].set_title('Training Loss Comparison')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, result_no_bn['val_acc_curve'], marker='o', markersize=3, label='VGG-A (No BN)')
    axes[1].plot(epochs, result_bn['val_acc_curve'], marker='s', markersize=3, label='VGG-A (BN)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Val Accuracy (%)')
    axes[1].set_title('Validation Accuracy Comparison')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle('VGG-A with and without Batch Normalization')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved comparison figure to {save_path}")


def _get_loaders():
    train_loader = get_cifar_loader(
        root=data_root, batch_size=batch_size, train=True,
        shuffle=True, num_workers=num_workers
    )
    val_loader = get_cifar_loader(
        root=data_root, batch_size=batch_size, train=False,
        shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader


def _run(model, model_name, epochs_n, lr, seed):
    train_loader, val_loader = _get_loaders()
    set_random_seeds(seed_value=seed, device=device)

    print(f"\n{'=' * 60}")
    print(f"Training {model_name}")
    print(f"Parameters: {get_number_of_parameters(model):,}")
    print(f"{'=' * 60}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_model_path = os.path.join(models_path, f'{model_name}_best.pt')
    curve_path = os.path.join(figures_path, f'{model_name}_training_curves.png')

    start_time = time.time()
    losses_list, grads, learning_curve, train_acc_curve, val_acc_curve = train(
        model,
        optimizer,
        criterion,
        train_loader,
        val_loader,
        epochs_n=epochs_n,
        best_model_path=best_model_path,
    )
    elapsed = time.time() - start_time

    plot_training_curves(
        learning_curve,
        train_acc_curve,
        val_acc_curve,
        curve_path,
        title=f'{model_name} Training Curves',
    )

    best_val_acc = max(val_acc_curve)
    best_epoch = val_acc_curve.index(best_val_acc) + 1
    print(f"\n{model_name} finished.")
    print(f"Total training time: {elapsed / 60:.2f} min")
    print(f"Best val accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")
    print(f"Best model saved to {best_model_path}")

    step_loss_path = os.path.join(models_path, f'{model_name}_step_losses.txt')
    np.savetxt(step_loss_path, losses_list, fmt='%.6f')
    print(f"Step losses saved to {step_loss_path}")

    return {
        'model_name': model_name,
        'losses_list': losses_list,
        'grads': grads,
        'learning_curve': learning_curve,
        'train_acc_curve': train_acc_curve,
        'val_acc_curve': val_acc_curve,
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'elapsed_min': elapsed / 60,
        'num_parameters': get_number_of_parameters(model),
    }

# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None, epochs_n=100, best_model_path=None, eval_val=True):
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []
    grads = []
    for epoch in tqdm(range(epochs_n), unit='epoch'):
        if scheduler is not None:
            scheduler.step()
        model.train()

        loss_list = []  # use this to record the loss value of each step
        grad = []  # use this to record the loss gradient of each step
        learning_curve[epoch] = 0  # maintain this to plot the training curve
        train_correct = 0
        train_total = 0

        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            # You may need to record some variable values here
            # if you want to get loss gradient, use
            # grad = model.classifier[4].weight.grad.clone()
            ## --------------------
            # Add your code
            loss_list.append(loss.item())
            learning_curve[epoch] += loss.item()
            pred = prediction.argmax(dim=1)
            train_correct += (pred == y).sum().item()
            train_total += y.size(0)
            ## --------------------


            loss.backward()
            optimizer.step()

            # if you want to get loss gradient, use
            # grad = model.classifier[4].weight.grad.clone()
            # grad.append(grad.norm().item())

        losses_list.append(loss_list)
        grads.append(grad)
        learning_curve[epoch] /= batches_n
        train_accuracy_curve[epoch] = 100.0 * train_correct / train_total
        if eval_val:
            val_accuracy_curve[epoch] = get_accuracy(model, val_loader)
        else:
            val_accuracy_curve[epoch] = np.nan

        # display.clear_output(wait=True)
        # f, axes = plt.subplots(1, 2, figsize=(15, 3))
        # axes[0].plot(learning_curve)

        # Test your model and save figure here (not required)
        # remember to use model.eval()
        ## --------------------
        # Add code as needed
        if val_accuracy_curve[epoch] > max_val_accuracy:
            max_val_accuracy = val_accuracy_curve[epoch]
            max_val_accuracy_epoch = epoch + 1
            if best_model_path is not None:
                torch.save(
                    {
                        'epoch': epoch + 1,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_accuracy': max_val_accuracy,
                    },
                    best_model_path,
                )
        print(
            f"Epoch [{epoch + 1:03d}/{epochs_n}] "
            f"train_loss={learning_curve[epoch]:.4f} "
            f"train_acc={train_accuracy_curve[epoch]:.2f}% "
            f"val_acc={val_accuracy_curve[epoch]:.2f}%"
        )
        ## --------------------

    return losses_list, grads, learning_curve, train_accuracy_curve, val_accuracy_curve

def run_2_2(epo=20, lr=0.001, seed=2020):
    # Train your model
    # feel free to modify
    loss_save_path = models_path
    grad_save_path = models_path

    result_no_bn = _run(VGG_A(), 'vgg_a_no_bn', epo, lr, seed)
    result_bn = _run(VGG_A_BatchNorm(), 'vgg_a_batchnorm', epo, lr, seed)

    comparison_path = os.path.join(figures_path, 'vgg_a_bn_comparison.png')
    plot_comparison(result_no_bn, result_bn, comparison_path)
    print("VGG-A vs VGG-A_BatchNorm")
    print(f"{'Metric':<24} {'No BN':>14} {'With BN':>14}")
    print(f"{'-' * 54}")
    print(f"{'Parameters':<24} {result_no_bn['num_parameters']:>14,} {result_bn['num_parameters']:>14,}")
    print(f"{'Best Val Acc (%)':<24} {result_no_bn['best_val_acc']:>14.2f} {result_bn['best_val_acc']:>14.2f}")
    print(f"{'Best Epoch':<24} {result_no_bn['best_epoch']:>14d} {result_bn['best_epoch']:>14d}")
    print(f"{'Training Time (min)':<24} {result_no_bn['elapsed_min']:>14.2f} {result_bn['elapsed_min']:>14.2f}")

    np.savetxt(os.path.join(loss_save_path, 'vgg_a_no_bn_loss.txt'), result_no_bn['losses_list'], fmt='%s', delimiter=' ')
    np.savetxt(os.path.join(grad_save_path, 'vgg_a_no_bn_grads.txt'), result_no_bn['grads'], fmt='%s', delimiter=' ')
    np.savetxt(os.path.join(loss_save_path, 'vgg_a_batchnorm_loss.txt'), result_bn['losses_list'], fmt='%s', delimiter=' ')
    np.savetxt(os.path.join(grad_save_path, 'vgg_a_batchnorm_grads.txt'), result_bn['grads'], fmt='%s', delimiter=' ')

    return result_no_bn, result_bn



LANDSCAPE_LRS = [1e-3, 2e-3, 1e-4, 5e-4]


def flatten_step_losses(losses_list):
    flat = []
    for epoch_losses in losses_list:
        flat.extend(epoch_losses)
    return np.array(flat, dtype=np.float64)


def compute_max_min_curves(all_step_losses):
    min_len = min(len(losses) for losses in all_step_losses)
    stacked = np.stack([losses[:min_len] for losses in all_step_losses])
    max_curve = stacked.max(axis=0)
    min_curve = stacked.min(axis=0)
    return max_curve, min_curve


def _collect_step_losses(model, lr, seed, epochs_n):
    train_loader, val_loader = _get_loaders()
    set_random_seeds(seed_value=seed, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    losses_list, _, _, _, _ = train(
        model,
        optimizer,
        criterion,
        train_loader,
        val_loader,
        epochs_n=epochs_n,
        best_model_path=None,
        eval_val=False,
    )
    return flatten_step_losses(losses_list)


def collect_landscape_losses(model_factory, tag, lrs, epochs_n, seed):
    all_step_losses = []
    print(f"\nCollecting loss landscape data for {tag}")
    for lr in lrs:
        print(f"  Training {tag} with lr={lr}")
        step_losses = _collect_step_losses(model_factory(), lr, seed, epochs_n)
        all_step_losses.append(step_losses)
        save_path = os.path.join(models_path, f'{tag}_landscape_lr_{lr:.0e}.txt')
        np.savetxt(save_path, step_losses, fmt='%.6f')
        print(f"  Saved step losses to {save_path}")
    return all_step_losses


# Use this function to plot the final loss landscape,
# fill the area between the two curves can use plt.fill_between()
def plot_loss_landscape(max_no_bn, min_no_bn, max_bn, min_bn, save_path):
    ## --------------------
    # Add your code
    steps = np.arange(len(max_no_bn))
    plt.figure(figsize=(10, 5))

    plt.fill_between(steps, min_no_bn, max_no_bn, alpha=0.35, label='VGG-A (No BN)')
    plt.fill_between(steps, min_bn, max_bn, alpha=0.35, label='VGG-A (BN)')
    plt.plot(steps, 0.5 * (max_no_bn + min_no_bn), linewidth=1.0, label='VGG-A center')
    plt.plot(steps, 0.5 * (max_bn + min_bn), linewidth=1.0, label='VGG-A (BN) center')

    plt.xlabel('Training Step')
    plt.ylabel('Training Loss')
    plt.title('Loss Landscape: Effect of Batch Normalization')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved loss landscape figure to {save_path}")
    ## --------------------


def run_2_3(epochs_n=5, seed=2020, lrs=None):
    if lrs is None:
        lrs = LANDSCAPE_LRS

    losses_no_bn = collect_landscape_losses(VGG_A, 'vgg_a_no_bn', lrs, epochs_n, seed)
    losses_bn = collect_landscape_losses(VGG_A_BatchNorm, 'vgg_a_batchnorm', lrs, epochs_n, seed)

    # Maintain two lists: max_curve and min_curve,
    # select the maximum value of loss in all models
    # on the same step, add it to max_curve, and
    # the minimum value to min_curve
    min_curve = []
    max_curve = []
    ## --------------------
    # Add your code
    max_no_bn, min_no_bn = compute_max_min_curves(losses_no_bn)
    max_bn, min_bn = compute_max_min_curves(losses_bn)
    max_curve = max_no_bn
    min_curve = min_no_bn
    ## --------------------

    landscape_path = os.path.join(figures_path, 'loss_landscape.png')
    plot_loss_landscape(max_no_bn, min_no_bn, max_bn, min_bn, landscape_path)

    band_width_no_bn = float(np.mean(max_no_bn - min_no_bn))
    band_width_bn = float(np.mean(max_bn - min_bn))
    print("\nLoss landscape summary")
    print(f"{'Metric':<32} {'No BN':>14} {'With BN':>14}")
    print(f"{'-' * 62}")
    print(f"{'Mean band width (max-min)':<32} {band_width_no_bn:>14.4f} {band_width_bn:>14.4f}")
    print(f"{'Learning rates used':<32} {str(lrs)}")

    np.save(os.path.join(models_path, 'landscape_max_no_bn.npy'), max_no_bn)
    np.save(os.path.join(models_path, 'landscape_min_no_bn.npy'), min_no_bn)
    np.save(os.path.join(models_path, 'landscape_max_bn.npy'), max_bn)
    np.save(os.path.join(models_path, 'landscape_min_bn.npy'), min_bn)

    return {
        'losses_no_bn': losses_no_bn,
        'losses_bn': losses_bn,
        'max_no_bn': max_no_bn,
        'min_no_bn': min_no_bn,
        'max_bn': max_bn,
        'min_bn': min_bn,
        'max_curve': max_curve,
        'min_curve': min_curve,
    }


# run_2_2(epo=20, lr=0.001, seed=2020)
run_2_3(epochs_n=5, seed=2020, lrs=LANDSCAPE_LRS)