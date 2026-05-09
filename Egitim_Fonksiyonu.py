import torch


def train_step(model: torch.nn.Module,
               train_data: torch.Tensor,
               train_labels: torch.Tensor,
               test_data: torch.Tensor,
               test_labels: torch.Tensor,
               loss_fn: torch.nn.Module,
               optimizer: torch.optim.Optimizer,
               epochs: int = 100):
    for epoch in range(epochs):
        ### EĞİTİM (Training)
        model.train()
        y_pred = model(train_data)
        loss = loss_fn(y_pred, train_labels)
        ### GERİ YAYILIM ALGORİTMASI
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        ### TEST (Evaluation)
        model.eval()
        with torch.inference_mode():
            test_pred = model(test_data)
            test_loss = loss_fn(test_pred, test_labels)

        # İlerleme durumunu yazdır
        if epoch % 10 == 0:
            print(f"Epoch: {epoch} | Train Loss: {loss:.4f} | Test Loss: {test_loss:.4f} ")



# Fonksiyonu çalıştırıyoruz
"""train_step(model=model_1,
           train_data=x_train,
           train_labels=y_train,
           test_data=x_test,
           test_labels=y_test,
           loss_fn=loss_function,
           optimizer=optimizer,
           epochs=120)"""