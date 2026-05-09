import torch
from torch import nn
from matplotlib import pyplot as plt
from torchmetrics.functional.classification import accuracy
from torchvision import datasets
from torchvision import transforms
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy

"""
CIFAR10 dataset’i 50.000 eğitim görüntüsünden oluşur. Her görüntü: 3 kanal (R, G, B) ve boyut 32×32.
 . mean (RGB): [0.491, 0.482, 0.446] → CIFAR10 görüntülerinin kırmızı, yeşil ve mavi kanallarının ortalaması. 
 • std (RGB): [0.247, 0.243, 0.261] → Aynı kanalların standart sapması.

"""

# --------------- VERİYİ İNDİRME İNCELEME -----------------

"""# Resimleri PyTorch'un anlayacağı hale getiriyoruz yani tensoörlere dönüştürüyoruz...
transform = transforms.Compose([
    transforms.Resize((32, 32)), # CIFAR boyutu 32x32'dir
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.491, 0.482, 0.446],
                         std=[0.247, 0.243, 0.261])])



train_data=datasets.CIFAR10(root="DATA",#-- verinin indirilecek klasörü
                            train=True,#-- train datası true
                            transform=transforms,#--Görüntüler PIL formatında geliyor,Torch tensörlerine dönüştürmek istiyoruz.
# transfor parametresi gelen görüntüler üzerinde işlemler yapmamızı sağlar.
# renkli resimleri siyah-beyaz yapma,boyt ekleme,kesme vb işlemleri bunun sayesidne yapıyoruz.
                            download=True,
                            target_transform=None)#Gerektiğinde etiketleri de dönüştürebilirsiniz.

# TEST DATASI
test_data=datasets.CIFAR10(root="DATA",
                           train=False,# test datası için fasle
                           download=True,
                           transform=transforms)"""

#------------ KLASÖRDEN RESİMLERİ HAZIRLAMA MANUEL -------------

# Resimleri PyTorch'un anlayacağı hale getiriyoruz yani tensörlere dönüştürüyoruz...
train_transform = transforms.Compose([
    transforms.Resize((32, 32)), # CIFAR boyutu 32x32'dir
    # resimleri ezberlemeye karşı değiştriyoruz
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0,translate=(0.1,0.1)),
    transforms.ColorJitter(brightness=0.2,contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.491, 0.482, 0.446],std=[0.247, 0.243, 0.261])])
test_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.491, 0.482, 0.446], std=[0.247, 0.243, 0.261])
])
# Veri setini klasörden oku
# 'yol/buraya' kısmına resimlerin olduğu ana klasörü yaz

train_data=datasets.ImageFolder(root="DATA/train",transform=train_transform)
train_loader=DataLoader(train_data,batch_size=64,shuffle=True)# eğitim için hazırlıyoruz.

test_data=datasets.ImageFolder(root="DATA/test",transform=test_transform)
test_loader=DataLoader(test_data,batch_size=64,shuffle=False)# test için hazırlıyoruz

print("train class :",train_data.classes)
print("test class :",test_data.classes)
classes=train_data.classes
# klasör verileri kontrol edelim...

data_iter = iter(train_loader)
img,label=next(data_iter)

print(type(img))

print(img.shape)

print(img[0].max())

print(label[0].max())

print(train_loader.dataset[0][0].shape)
print(test_loader.dataset[0][0].shape)

print("train data loader len :",len(train_loader.dataset))
print("test data loader len :",len(test_loader.dataset))


print(train_loader.dataset[1])

image,label=train_loader.dataset[8000]
print(image.shape)

image=image.permute(1, 2, 0)
print(image.shape)

plt.imshow(image)
plt.title(train_data.classes[label])
#plt.show()

# ---------------- FLATTEN İŞLEMİ -------------------------------
"""
Flatten işlemi düzleştirme yapar modele görüntüleri vermeden ünce görüntüler düzleştirilir.
RGB(3) reimlerde yükseklik ve genişlik çarpılır. Ör[ (3,32,32) --> 32x32=1024 -->(3,1024) yapılır.
"""
# çalışma mantığı
flaten=nn.Flatten()
firs_data=train_loader.dataset[0][0]
flatten_data=flaten(firs_data)

print("Normal boyut :",firs_data.shape)
print("Flatten boyut :",flatten_data.shape)
print("Flatten type :",type(flatten_data))

#---------------LİNEAR MODEL ---------------------

"""class CİFAR10MODEL(nn.Module):
    def __init__(self,giris_boyutu: int,gizli_boyutu: int,cikis_boyutu: int):
        #giris_boyutu 3*32*32 = 3072 olacak
        super().__init__()
        self.katmanlar=nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=giris_boyutu,out_features=gizli_boyutu),
            nn.ReLU(),
            nn.Linear(in_features=gizli_boyutu,out_features=cikis_boyutu),

        )
    def forward(self,x):
        return self.katmanlar(x)


torch.manual_seed(42)
if __name__=="__main__":
    model=CİFAR10MODEL(giris_boyutu=3072,
                       gizli_boyutu=32,
                       cikis_boyutu=10
                       )

    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

    acc_func=MulticlassAccuracy(num_classes=10)




    epoch=10

    for epoch in range(epoch):

        #EĞİTİM

        train_loss=0
        for batch, (x,y) in enumerate(train_loader):
            model.train()
            y_pred=model(x)

            loss=loss_function(y_pred,y)
            train_loss=train_loss+loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch%500==0:
                print("Batch Number :",batch,"Sample Number :",(len(train_loader.dataset)))

        train_loss/=len(train_loader)
        test_loss=0
        test_acc=0
        # MODEL TEST BÖLÜMÜ
        model.eval()
        with torch.no_grad():
            for (x,y) in test_loader:
                x_pred=model(x)

                test_loss=test_loss+loss_function(x_pred,y)

                test_acc=test_acc+acc_func(x_pred,y)

            test_loss/=len(test_loader)
            test_acc/=len(test_loader)
        print("train loss :",train_loss,"test loss :",test_loss,"test acc :",test_acc)"""


# MODEL TEST FONSİYONU YAZALIM...
"""
yukarıdaki son bölümü fonksiyonlaştıracağız.
"""

def model_test_fonksiyon(model:nn.Module,data_loader:torch.utils.data.DataLoader,loss_function:torch.nn.Module,acc_function:torch.nn.Module):
    acc_function.reset()
    loss,acc=0,0
    model.eval()
    with torch.inference_mode():
        for x, y in data_loader:
            x_pred = model(x)

            loss+=loss_function(x_pred,y).item()# .item() kullanımı şart

            acc=acc_function(x_pred,y)
        # DİKKAT: Fonksiyonun içindeki parametreyi (data_loader) kullanıyoruz
        loss /= len(data_loader)
        acc =acc_function.compute().item()

    return (f"\nModel name : {model.__class__.__name__} | Test loss: {loss:.5f}, Test acc: %{acc*100:.2f}\n")

#test_model=model_test_fonksiyon(model=model,data_loader=test_loader,loss_function=loss_function,acc_function=acc_func)
#print(test_model)


#------- CNN MODEL OLUŞTURMA -------
"""
    kernel_size,stride,padding değerleri bu veri setine özel değerlerdir.
    Boyut hesaplamaları için CNNdeepVide.py dosyasını incele
"""
class CİFAR10CNNMODEL(nn.Module):
    def __init__(self,giris_boyutu:int,gizli_boyut:int,cikis_boyutu:int):
        super().__init__()
        self.katmanlar=nn.Sequential(
            nn.Conv2d(in_channels=giris_boyutu,out_channels=gizli_boyut, kernel_size=3,stride=1, padding=1),
            nn.BatchNorm2d(num_features=gizli_boyut),
            nn.ReLU(),
            nn.Conv2d(in_channels=gizli_boyut,out_channels=gizli_boyut, kernel_size=3,stride=1,padding=1),
            nn.BatchNorm2d(num_features=gizli_boyut),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.katmanlar2 = nn.Sequential(
            nn.Conv2d(in_channels=gizli_boyut,out_channels=gizli_boyut*2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=gizli_boyut*2),
            nn.ReLU(),
            nn.Conv2d(in_channels=gizli_boyut*2, out_channels=gizli_boyut*2,kernel_size=3,stride=1,padding=1),
            nn.BatchNorm2d(num_features=gizli_boyut*2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=gizli_boyut*2*8*8,# GİRDİ BOYUTU CNN SON KATAMNIN ÇIKTI BOYUTU İLE AYNI OLMALIDIR.
                            out_features=256
                      ),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=256, out_features=cikis_boyutu)
            )
    def forward(self,x):
        return self.classifier(self.katmanlar2(self.katmanlar(x)))



model=CİFAR10CNNMODEL(giris_boyutu=3,
                      gizli_boyut=32,
                      cikis_boyutu=len(train_data.classes))

loss_function=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)
acc_func=MulticlassAccuracy(num_classes=len(train_data.classes))

epochs = 10
# BU EĞİTİM DÖNĞÜSÜ DOĞRU ÇALIŞIYOR.....
for epoch in range(epochs):

    # EĞİTİM

    train_loss = 0
    train_acc = 0
    for batch, (x, y) in enumerate(train_loader):
        model.train()
        # 2. Forward pass
        y_pred = model(x)
        # 3. Loss hesapla
        loss = loss_function(y_pred, y)
        train_loss += loss.item()# .item() kullanımı şart!
        # 4. Accuracy hesapla (Eğitim sırasında da görelim)
        train_acc+=acc_func(y_pred, y).item()
        # 5. Optimizer adımları
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # Her 500 batch'te bir durum raporu
        if batch % 500 == 0:
            print(f"Batch: {batch} | Anlık Kayıp: {loss.item():.4f}")
    # Epoch sonu ortalamaları
    train_loss /= len(train_loader)
    train_acc /= len(train_loader)
    print(f"--- Epoch: {epoch} | Ortalama Kayıp: {train_loss:.4f} | Ortalama Başarı: %{train_acc * 100:.2f} ---")

# MANUEL TEST KONTROLÜ
model.eval()
toplam_dogru = 0
toplam_resim = 0

with torch.inference_mode():
    # Test loader'dan sadece İLK batch'i alalım
    x, y = next(iter(test_loader))

    # Tahmin yap
    cikti = model(x)
    tahminler = torch.argmax(cikti, dim=1)

    # Manuel başarı hesapla
    toplam_dogru += (tahminler == y).sum().item()
    toplam_resim += y.size(0)

print(f"Sadece 1 Batch için manuel başarı: %{100 * toplam_dogru / toplam_resim}")




test_model=model_test_fonksiyon(model=model,data_loader=test_loader,loss_function=loss_function,acc_function=acc_func)
print(test_model)