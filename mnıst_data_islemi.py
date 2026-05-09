import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import pytorch_lightning as pl

#--RESİM VERİSİ İŞLEMEDE ŞABLON OLARAK KULLAN....
class MNISTDataModule(pl.LightningDataModule):
    def __init__(self, veri_yolu: str = "./data", batch_size: int = 64):
        super().__init__()
        self.veri_yolu = veri_yolu
        self.batch_size = batch_size

        # 1. ÖN İŞLEME: Görüntüleri Tensor'e çevir ve normalize et
        # MNIST resimleri 0-255 arası değerlerdir, ToTensor() bunu 0-1 arasına çeker.
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  # MNIST için standart ortalama ve sapma
        ])

    def prepare_data(self):
        # Sadece bir kez çalışır: Veriyi indirir.
        # (Askeri lojistik gibi; mühimmat bir kez depoya indirilir)
        datasets.MNIST(self.veri_yolu, train=True, download=True)
        datasets.MNIST(self.veri_yolu, train=False, download=True)

    def setup(self, stage=None):
        # Veriyi bölümlere ayırır (Train, Val, Test)
        if stage == "fit" or stage is None:
            mnist_full = datasets.MNIST(self.veri_yolu, train=True, transform=self.transform)
            # 60.000 resmi; 55.000 Eğitim, 5.000 Doğrulama (Val) olarak bölelim
            self.mnist_train, self.mnist_val = random_split(mnist_full, [55000, 5000])

        if stage == "test" or stage is None:
            self.mnist_test = datasets.MNIST(self.veri_yolu, train=False, transform=self.transform)

    def train_dataloader(self):
        return DataLoader(self.mnist_train, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.mnist_val, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.mnist_test, batch_size=self.batch_size)


"""
!!!!               UYARI       !!!!!!

Sadece projenin türüne göre şu 3 noktada küçük değişiklikler yapman gerekecek:
1. transforms (Görüntü Boyutlandırma)

Her resim seti farklı boyuttadır. Kendi resimlerini kullanırken hepsini aynı boyuta getirmek için Resize eklemelisin:
self.transform = transforms.Compose([
    transforms.Resize((64, 64)), # Tüm resimleri 64x64 yapar
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) # Genel bir normalizasyon
])

2. datasets (Veri Kaynağı)

MNIST için hazır bir fonksiyon kullandık. A
ncak kendi bilgisayarındaki klasörlerden (örneğin: kediler/, kopekler/) veri okuyacaksan tek yapman gereken 
datasets.MNIST yerine datasets.ImageFolder kullanmaktır:

# Kendi klasör yapın için setup içinde:
self.train_dataset = datasets.ImageFolder(root="veriler/egitim", transform=self.transform)

3. Modeldeki "Giriş Katmanı" (Giriş Boyutu)

MNIST'te resimler siyah-beyazdı (tek kanal). Eğer renkli (RGB) resimlerle çalışacaksan giriş boyutun şu şekilde değişir:

    MNIST: 28×28×1=784

    Renkli 64x64 Resim: 64×64×3=12.288
    

Yarın öbür gün binlerce yüksek çözünürlüklü fotoğrafla çalışmaya başladığında, 
bu şablonun içindeki DataLoader kısmına num_workers=4 gibi küçük bir parametre ekleyerek 
bilgisayarındaki tüm işlemci çekirdeklerini aynı anda çalıştırabilirsin.

"""