import torch

import pytorch_lightning as pl # bu kütüphane model döngülerini otomatik yapıyor...

from torchmetrics.classification import MulticlassAccuracy
from mnıst_data_islemi import MNISTDataModule




class Mnistclassifier(pl.LightningModule):
    def __init__(self,giris_boyutu:int,cikis_boyutu:int,gizli_boyutu:int):
        super().__init__()
        # KATMANLAR: Donanımı burada kuruyoruz
        self.katmanlar=torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(giris_boyutu,gizli_boyutu),#4x16
            torch.nn.ReLU(),  # Negatifleri eler, modele esneklik katar
            torch.nn.Linear(gizli_boyutu,gizli_boyutu),#16x16
            torch.nn.ReLU() , # Negatifleri eler, modele esneklik katar
            torch.nn.Linear(gizli_boyutu,cikis_boyutu),#16x3
            # sonda AKTİVASYON olmaz...!!!
        )
        # Hata ölçer (Kayıp fonksiyonu)
        self.loss_fn=torch.nn.CrossEntropyLoss()
        # sınıflandırma doğruluk metrici kullanalım
        self.val_acc=MulticlassAccuracy(10)# 3 sınıf var elimizde... veri setinde
        self.test_acc=MulticlassAccuracy(10)
        self.train_acc=MulticlassAccuracy(10)
    def forward(self,x):
        # AKIŞ: Veri modelden nasıl geçecek?
        # x'in boyutu: (Batch, 1, 28, 28)
        # Bunu (Batch, 784) yapmamız lazım
        x = x.view(x.size(0), -1)
        return self.katmanlar(x)

    def training_step(self,batch,batch_idx):
        # EĞİTİM ADIMI: Lightning for döngüsünü burada yönetir
        x,y=batch
        tahminler=self.forward(x)# forward(x) çağrılır
        loss=self.loss_fn(tahminler,y)# ilk tahminleri loss fonksiyonu ile kayıp yani hatasını ölçüyoruz
        # Doğruluk oranını (Accuracy) hesaplayalım
        acc=self.train_acc(tahminler,y)
        # Grafik için eğitimi günlüğe kaydet
        self.log("train_loss",loss,prog_bar=True)
        self.log("train_accuracy",acc,prog_bar=True)
        return loss
    def validation_step(self,batch,batch_idx):
        # TEST ADIMI: Model öğrenmiş mi diye kontrol ediyoruz
        x,y=batch

        tahminler=self.forward(x)
        loss =self.loss_fn(tahminler,y)

        # Doğruluk oranını (Accuracy) hesaplayalım

        acc=self.val_acc(tahminler,y)

        # Hem kaybı hem de başarıyı kaydet
        self.log("val_loss",loss,prog_bar=True)
        self.log("val_accuracy",acc,prog_bar=True)
        return loss
    def test_step(self,batch,batch_idx):
        # TEST ADIMI: model değerlerini test ediyoruz...
        x,y=batch
        tahminler=self.forward(x)
        loss=self.loss_fn(tahminler,y)
        # Doğruluk oranını (Accuracy) hesaplayalım
        acc=self.test_acc(tahminler,y)

        # Hem kaybı hem de başarıyı kaydet
        self.log("test_loss",loss,prog_bar=True)
        self.log("test_accuracy",acc,prog_bar=True)
        return loss

    def configure_optimizers(self):
       # OPTIMIZER: Hangi algoritma ile ağırlıkları güncelleyelim?
       return torch.optim.Adam(self.parameters(),lr=0.001)

from pytorch_lightning.loggers import CSVLogger
# Grafik çizmek için
# 1. Kayıtçıyı (Logger) tanımla
logger = CSVLogger("logs", name="mnist_denemesi")
if __name__=="__main__":
    #-----KULLANIMI------
    data_module=MNISTDataModule(batch_size=64)

    model=Mnistclassifier(giris_boyutu=784,cikis_boyutu=10,gizli_boyutu=128)
    trainer=pl.Trainer(max_epochs=100,logger=logger)
    trainer.fit(model=model,datamodule=data_module)

    trainer.test(model=model,datamodule=data_module)


    from pathlib import Path
    MODEL_PATH=Path("Models")
    MODEL_PATH.mkdir(parents=True,exist_ok=True)
    MODEL_NAME="mnist_classifier_model.pth"
    MODEL_SAVE_PATH=MODEL_PATH/MODEL_NAME

    torch.save(model.state_dict(),MODEL_SAVE_PATH)
