
import torch
from torch import nn
import torchvision
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt


images=torch.rand(size=(64,3,64,64))# [batch_size, color_channels, height, width]
print(images[0])
print("images batch shape :",images.shape)
print("singel images shape :",images[0].shape)

"""
in_channels (int) - Giriş görüntüsündeki kanal sayısı.
out_channels (int) - Konvolüsyon tarafından üretilen kanal sayısı.sınıf sayısı
kernel_size (int veya tuple) - Evrişim çekirdeğinin/filtresinin boyutu.
stride (int veya tuple, isteğe bağlı) - Evrişim çekirdeğinin bir seferde attığı adımın büyüklüğü. Varsayılan: 1.
padding (int, tuple, str) - Giriş alanının dört tarafına da eklenen padding. Varsayılan: 0.
"""

torch.manual_seed(42)

conv_layer=nn.Conv2d(in_channels=3,
                     out_channels=10,
                     kernel_size=3,
                     stride=1,
                     padding=0)

print("Conv katmanı boyutu :",conv_layer(images[0]).shape)# çıktı boyutu [10,30,30] olması gerekir.

# -------------- CNN BOYUT İNCELEMESİ ----------------
print("---------------- CNN BOYUT İNCELEMESİ -------------")
"""
PARAMETRELER İLE DEĞİŞTİREREK SON KATMAN ÇIKTI BOYUTUNA GÖRE LİNEAR KATMAN GİRİŞ BOYUTU HESAPLANIR.
"""
x=torch.randn(size=(1,3,64,64))
# 1. katamna blogğu
con1=nn.Conv2d(in_channels=3,
                     out_channels=10,
                     kernel_size=3,
                     stride=1,
                     padding=1)
con2=nn.Conv2d(in_channels=10,
                     out_channels=10,
                     kernel_size=3,
                     stride=1,
                     padding=1)

poll=nn.MaxPool2d(kernel_size=2,stride=2)

x=con1(x)
print("con1 katmanı boyutu :",x.shape)

x=con2(x)
print("con2 katmanı boyutu :",x.shape)

x=poll(x)
print("poll katmanı boyutu :",x.shape)
print("------------ 2. cnn katmanı ---------")
#2. katman bloğu
con3=nn.Conv2d(in_channels=10,
                     out_channels=10,
                     kernel_size=3,
                     stride=1,
                     padding=1)
con4=nn.Conv2d(in_channels=10,
                     out_channels=10,
                     kernel_size=3,
                     stride=1,
                     padding=1)

poll2=nn.MaxPool2d(kernel_size=2,stride=2)

x=con3(x)
print("con3 katmanı boyutu :",x.shape)

x=con4(x)
print("con4 katmanı boyutu :",x.shape)

x=poll2(x)
print("poll2 katmanı boyutu :",x.shape)# SON KATMAN ÇIKTISI BİZE LİNEAR KATMANIN GİRİŞ BOYUTUNU VERİR.
# SON KATMANIN ÇIKTI BOYUTU =([1, 10, 8, 8]) -> LİNEAR GİRİŞ BOYUTU = 10*5*5