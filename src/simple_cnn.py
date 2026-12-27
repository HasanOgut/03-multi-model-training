import torch
import torch.nn as nn

from data_pipeline import create_dataloaders


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        # Özellik çıkarıcı (Feature Extractor): pikselden kenar, doku ve şekil üretir
        self.features = nn.Sequential(
            # Blok 1: 3 RGB kanal -> 16 özellik haritası, sonra 224x224 -> 112x112
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Blok 2: 16 -> 32 kanal, 112x112 -> 56x56
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Blok 3: 32 -> 64 kanal, 56x56 -> 28x28
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Sınıflandırıcı (Classifier): 64 kanalın özetini 3 sınıf skoruna çevirir
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # Her 28x28 haritayı tek bir ortalamaya indirger
            nn.Flatten(),                  # (batch, 64, 1, 1) -> (batch, 64)
            nn.Linear(64, num_classes),    # (batch, 64) -> (batch, 3) ham skor (logit)
        )

    def forward(self, x: torch.Tensor, trace: bool = False) -> torch.Tensor:
        for i, layer in enumerate(self.features):
            x = layer(x)
            if trace:
                print(f"  features[{i}]   {layer.__class__.__name__:16s} -> {tuple(x.shape)}")

        for i, layer in enumerate(self.classifier):
            x = layer(x)
            if trace:
                print(f"  classifier[{i}] {layer.__class__.__name__:16s} -> {tuple(x.shape)}")
        return x


def main() -> None:
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Çalışılan cihaz:", device)

    loaders, class_names = create_dataloaders()
    images, labels = next(iter(loaders["train"]))
    images, labels = images.to(device), labels.to(device)

    model = SimpleCNN(num_classes=len(class_names)).to(device)

    print("\n1) Öğrenilebilir parametre dağılımı:")
    total_params = 0
    for name, param in model.named_parameters():
        count = param.numel()
        total_params += count
        print(f"  {name:24s} shape={str(tuple(param.shape)):18s} | {count:>7,} parametre")
    print(f"  TOPLAM: {total_params:,} parametre")

    print("\n2) Tek forward geçişinde katman katman tensor şekilleri:")
    print(f"  Giriş batch                        -> {tuple(images.shape)}")
    logits = model(images, trace=True)

    print("\n3) İlk görselin ham skorları (logits) ve Softmax olasılıkları:")
    probs = torch.softmax(logits[0].detach(), dim=0)
    for cls_name, logit, prob in zip(class_names, logits[0].detach(), probs):
        print(f"  {cls_name:8s} | logit: {logit.item():+.4f} | olasılık: %{prob.item() * 100:.1f}")
    print(f"  Gerçek etiket: {class_names[labels[0].item()]} (ID: {labels[0].item()})")

    # CrossEntropyLoss kendi içinde LogSoftmax uygular; bu yüzden doğrudan ham logits verilir.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    before_w = model.features[0].weight.detach().clone()

    optimizer.zero_grad()          # Önceki adımdan kalan gradyanları sıfırla
    loss = criterion(logits, labels)
    loss.backward()                # Backpropagation: her parametrenin hataya etkisini hesapla
    grad_norm = model.features[0].weight.grad.norm().item()
    optimizer.step()               # Gradient descent: ağırlıkları hatayı azaltacak yönde güncelle

    after_w = model.features[0].weight.detach()
    weight_delta = (after_w - before_w).abs().mean().item()

    with torch.no_grad():
        new_loss = criterion(model(images), labels).item()

    print("\n4) Tek eğitim adımının kanıtı (Forward -> Loss -> Backward -> Step):")
    print(
        f"  İlk loss (CrossEntropy)     : {loss.item():.4f}  "
        f"(rastgele 3 sınıf ~ln(3)={torch.log(torch.tensor(3.0)).item():.4f})"
    )
    print(f"  İlk Conv2d gradyan normu    : {grad_norm:.6f}")
    print(f"  İlk Conv2d ağırlık değişimi : {weight_delta:.8f}")
    print(f"  Aynı batch yeni loss        : {new_loss:.4f} (fark: {new_loss - loss.item():+.4f})")

    if torch.cuda.is_available():
        mem_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        print(f"  Aktif GPU bellek kullanımı  : {mem_mb:.1f} MB / 4096 MB")


if __name__ == "__main__":
    main()
