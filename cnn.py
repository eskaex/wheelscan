"""CNN buatan sendiri (from scratch) untuk pembanding. Dipakai training dan aplikasi."""
import numpy as np
import torch
import torch.nn as nn


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class WheelScanCNN(nn.Module):
    """Input 3x128x128 -> 4 blok konvolusi (128->64->32->16->8) -> global avg pool -> kelas."""

    def __init__(self, n_classes=8):
        super().__init__()
        self.features = nn.Sequential(_block(3, 32), _block(32, 64), _block(64, 128), _block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def to_tensor(batch_u8, mean, std):
    """uint8 (N,128,128,3) -> float tensor (N,3,128,128) ternormalisasi."""
    x = torch.from_numpy(np.ascontiguousarray(batch_u8)).permute(0, 3, 1, 2).float() / 255.0
    m = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - m) / s


class CNNPredictor:
    """Pembungkus untuk aplikasi: load checkpoint, lalu predict_proba(rgb128)."""

    def __init__(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.classes = ckpt["classes"]
        self.mean, self.std = ckpt["mean"], ckpt["std"]
        self.model = WheelScanCNN(len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_proba(self, rgb_u8):
        x = to_tensor(rgb_u8[None], self.mean, self.std)
        return torch.softmax(self.model(x), dim=1)[0].numpy()


def export_numpy(pt_path, npz_path):
    """cnn.pt -> cnn.npz untuk aplikasi (tanpa torch). BatchNorm dilebur ke bobot konvolusi.

    Hasilnya dibaca cnn_infer.NumpyCNN, yang menghitung forward pass yang sama dengan NumPy.
    """
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    model = WheelScanCNN(len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    arrays, convs = {}, [m for m in model.features.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
    for i in range(0, len(convs), 2):
        conv, bn = convs[i], convs[i + 1]
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        arrays[f"conv{i // 2}_w"] = (conv.weight * scale.view(-1, 1, 1, 1)).detach().numpy().astype(np.float32)
        arrays[f"conv{i // 2}_b"] = (bn.bias - bn.running_mean * scale).detach().numpy().astype(np.float32)
    fc = model.head[-1]
    arrays["fc_w"] = fc.weight.detach().numpy().astype(np.float32)
    arrays["fc_b"] = fc.bias.detach().numpy().astype(np.float32)
    np.savez_compressed(npz_path, classes=np.array(ckpt["classes"]), mean=np.array(ckpt["mean"], np.float32),
                        std=np.array(ckpt["std"], np.float32), **arrays)
