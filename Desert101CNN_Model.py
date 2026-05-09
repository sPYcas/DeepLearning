import torch
from pyparsing import results
from torch import nn
from torchvision import datasets
from torchvision import transforms
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy





# Resimleri pytorch için hazırlayalım
train_transforms=transforms.Compose([transforms.Resize(size=(64,64)),# resimleri 64x64 boyutuna ayarlıyoruz
                               transforms.RandomHorizontalFlip(p=0.4),#rastgele çeviriyoruz
                               transforms.TrivialAugmentWide(),# veri arttıtma yapıyoruz.
                               transforms.ToTensor(),
                               ])
test_transforms=transforms.Compose([transforms.Resize(size=(64,64)),transforms.ToTensor(),])

train_data=datasets.ImageFolder(root="DATA/desert101/train",transform=train_transforms)
test_data=datasets.ImageFolder(root="DATA/desert101/test",transform=test_transforms)

train_loader=DataLoader(train_data,batch_size=64,shuffle=True)
test_loader=DataLoader(test_data,batch_size=64,shuffle=False)

print(train_data.classes)
print(test_data.classes)

print(train_loader.dataset[0][0].shape)
print(test_loader.dataset[0][0].shape)

# -------------------- CNN MODEL OLUŞTURUYORUZ -------------------------
class DESERT101CNNMODEL(nn.Module):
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
            nn.Conv2d(in_channels=gizli_boyut,out_channels=gizli_boyut, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=gizli_boyut),
            nn.ReLU(),
            nn.Conv2d(in_channels=gizli_boyut, out_channels=gizli_boyut,kernel_size=3,stride=1,padding=1),
            nn.BatchNorm2d(num_features=gizli_boyut),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=gizli_boyut*16*16,# GİRDİ BOYUTU CNN SON KATAMNIN ÇIKTI BOYUTU İLE AYNI OLMALIDIR.
                            out_features=256
                      ),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=256, out_features=cikis_boyutu)
            )
    def forward(self,x):
        return self.classifier(self.katmanlar2(self.katmanlar(x)))


model=DESERT101CNNMODEL(giris_boyutu=3,gizli_boyut=32,cikis_boyutu=len(train_data.classes))

from torchinfo import summary
print(summary(model,(1,3,64,64)))# modelin özetini çıkartıyoruz.

# ------ TRAİN STEP FONKSİYONU YAZALIM -------

def train_step(model:torch.nn.Module,DataLoader:torch.utils.data.DataLoader,optimizer:torch.optim.Optimizer,loss_fn:torch.nn.Module,acc_fn:torch.nn.Module):
    model.train()
    train_loss,train_acc=0,0

    for batch,(x,y) in enumerate( DataLoader):
        #tahmin yap
        y_pred=model(x)
        # tahmin kayıplarını hesapla
        loss=loss_fn(y_pred,y)
        train_loss+=loss.item()
        #tahmin doğruluğunu hesapla
        train_acc=acc_fn(y_pred,y)
        # geri yayılım uygula
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch%500==0:
            print(f'BATCH:{batch}, | ANLIK KAYIP:{loss.item()}, | ANLIK DOĞRULUK:{train_acc}')
    train_loss/=len(DataLoader)
    train_acc=acc_fn.compute().item()
    return train_loss,train_acc

#------------------ TEST FONKSİYONU YAZALIM --------------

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
    #print(f"\nModel name : {model.__class__.__name__} | Test loss: {loss:.5f}, Test acc: %{acc*100:.2f}\n")
    return loss,acc


# ------------- EĞİTİM DÖNGÜSÜ FONKSİYONU ------------
# yukarıdaki fonksiyonları bunun içerisinde kullanacağız.

def train(model:nn.Module,
          train_data_loader:torch.utils.data.DataLoader,# eğitim verisi
          test_data_loader:torch.utils.data.DataLoader,# test verisi
          loss_function:torch.nn.Module,
          acc_function:torch.nn.Module,
          optimizer:torch.optim.Optimizer,
          epochs:int=10
          ):

       # verileri listelere alacağız...
    result={"train_loss":[],"train_acc":[],"test_loss":[],"test_acc":[]}

    # eğitim döngüsü

    for epoch in range(epochs):
           train_loss,train_acc=train_step(model=model,
                                           DataLoader=train_data_loader,
                                           optimizer=optimizer,
                                           loss_fn=loss_function,
                                           acc_fn=acc_function)
           test_loss,test_acc=model_test_fonksiyon(model=model,
                                                   data_loader=test_data_loader,
                                                   loss_function=loss_function,
                                                   acc_function=acc_function)

           print(f'EPOCH : {epoch+1} | TRAİN_LOSS : %{train_loss:.4f} | TRAİN_ACC : %{train_acc*100:.4f} | TEST_LOSS : %{test_loss:.4f} | TEST_ACC : %{test_acc*100:.4f}')

           result["train_loss"].append(train_loss.item() if isinstance(train_loss,torch.Tensor) else train_loss)
           result["train_acc"].append(train_acc.item() if isinstance(train_acc,torch.Tensor) else train_acc)
           result["test_loss"].append(test_loss.item() if isinstance(test_loss,torch.Tensor) else test_loss)
           result["test_acc"].append(test_acc.item() if isinstance(test_acc,torch.Tensor) else test_acc)

    return result


loss_function=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)
acc_function=MulticlassAccuracy(num_classes=len(train_data.classes))

EPOCHS=10

train_1=train(model=model,
      train_data_loader=train_loader,
      test_data_loader=test_loader,
      loss_function=loss_function,
      acc_function=acc_function,
      optimizer=optimizer,
      epochs=EPOCHS)

# GRAFİK ÇİZELİM
import matplotlib.pyplot as plt
def plot_loss_curves(results):
    loss = results["train_loss"]
    test_loss = results["test_loss"]
    accuracy = results["train_acc"]
    test_accuracy = results["test_acc"]

    epochs = range(len(results['train_loss']))


    plt.figure(figsize=(15, 7))

    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, label='train_loss')
    plt.plot(epochs, test_loss, label='test_loss')
    plt.title('Loss')
    plt.xlabel('Epochs')
    plt.legend()

    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracy, label='train_accuracy')
    plt.plot(epochs, test_accuracy, label='test_accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epochs')
    plt.legend()
    #plt.show()

plot_loss_curves(results=train_1)