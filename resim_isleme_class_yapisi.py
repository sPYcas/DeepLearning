import torch
from torchvision import transforms
from PIL import Image
import numpy as np

"""
Neden Bu Yapı Önemli? Bu yapı dışarıdan gelen resimleri işlemek için taslak yapı olarak kullan....

1-Boyut Uyumu: MNIST modeli her zaman 28×28 piksel ve tek kanal (grayscale) veri bekler. 
Bu sınıf, önüne ne gelirse gelsin (renkli resim, büyük resim vb.) onu modele uygun hale getirir.

2-Normalizasyon: Modeli eğitirken kullandığın 0.1307 ve 0.3081 değerlerini tahmin aşamasında da kullanmazsan, 
modelin kafası karışır ve yanlış sonuç verir. Bu sınıf bu değerleri sabit tutar.

3-Modülerlik: Yarın bir gün MNIST yerine daha büyük görsellerle (örneğin 64×64) çalışmak istersen sadece 
transforms.Resize kısmını değiştirmen yeterli olur.

"""

class MNISTPreprocessor:
    def __init__(self):
        # MNIST için standart normalizasyon değerleri
        # Ortalama: 0.1307, Standart Sapma: 0.3081
        self.transform = transforms.Compose([
            # Gelen resim ne olursa olsun (1 veya 3 kanal), onu 3 kanallı RGB'ye çevirir
            transforms.Grayscale(num_output_channels=1),
            #transforms.Lambda(lambda x: x.convert('RGB')),# gelen resmi 3 kanala çeviri
            #Dış dünya verisi için Invert ve Pad işlemleri hayat kurtarır.
            transforms.RandomInvert(p=1) , # renkleri ters çevirir. beyaz zemini siyah yapar.
            transforms.Pad(padding=10, fill=0),
            transforms.Resize((28, 28)),  # mnist  resim projeleri için standart boyut,genel resim için 224x224
            transforms.ToTensor(),
            #transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # RGB standartları
            #transforms.Normalize((0.1307,), (0.3081,)),# mnıst standartı


        ])

    def resim_isleme(self, image_path_or_array):
        """
        Dışarıdan gelen bir görseli (dosya yolu veya numpy array)
        modelin anlayacağı Tensor formatına sokar.
        """
        # 1. Veriyi PIL Image formatına çevir
        if isinstance(image_path_or_array, str):
            img = Image.open(image_path_or_array)
        else:
            # Eğer veri numpy array (OpenCV vb.) ise
            img = Image.fromarray(image_path_or_array.astype('uint8'))

        # 2. Transform işlemlerini uygula
        # Çıktı boyutu: [1, 28, 28] (Channel, Height, Width)
        img_tensor = self.transform(img)

        # 3. Batch boyutu ekle
        # Model [Batch, Channel, Height, Width] bekler.
        # Çıktı boyutu: [1, 1, 28, 28]
        img_tensor = img_tensor.unsqueeze(0)

        return img_tensor

    def resim_ciktisi(self, model_output):
        """Model çıktısını (logits) alır ve tahmin edilen rakamı döner."""
        probabilities = torch.nn.functional.softmax(model_output, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)

        return {
            "rakam": prediction.item(),
            "eminlik_orani": f"%{confidence.item() * 100:.2f}"
        }



"""
# 1. Sınıfı ve Modeli Hazırla
resim_isleme_1 = MNISTPreprocessor()
model = MyMNISTModel() # Kendi model sınıfın

model.eval()

# 2. Herhangi bir resmi hazırla
# Resmin boyutu ne olursa olsun class içindeki Resize(28,28) onu düzeltecek
input_tensor = resim_isleme_1.resim_isleme("rakam_yedi.png")

# 3. Tahmin Yap
with torch.no_grad():
    output = model(input_tensor)
    rakam = resim_isleme_1.resim_ciktisi(output)

print(f"Resimdeki rakam muhtemelen: {rakam}")
"""
from model import Mnistclassifier
from pathlib import Path
resim_1=MNISTPreprocessor()
model=Mnistclassifier(giris_boyutu=784,cikis_boyutu=10,gizli_boyutu=128)

# 3. KAYDETTİĞİN AĞIRLIKLARI YÜKLE
MODEL_PATH = Path("Models")
MODEL_NAME = "mnist_classifier_model.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME
# Ağırlıkları dosya yolundan oku ve modele yükle

model.load_state_dict(torch.load(MODEL_SAVE_PATH))
# 4. TAHMİN MODUNA GEÇ

model.eval()
# 5. RESMİ İŞLE VE TAHMİN ET

input_tensor=resim_1.resim_isleme("deneme.jpg")

with torch.no_grad():
    output = model(input_tensor)
    rakam = resim_1.resim_ciktisi(output)

import matplotlib.pyplot as plt
# input_tensor: [1, 1, 28, 28] boyutunda
plt.imshow(input_tensor[0][0], cmap='gray')
plt.title(f"Modelin Gördüğü Resim - Tahmin: {rakam}")
plt.show()

print(f"Resimdeki rakam muhtemelen: {rakam}")
