from dataset import train_loader
from model import CVAE_MLP, CVAE_CNN

import lightning as L

# model = CVAE_MLP() 
model = CVAE_CNN()

# epoch 설정
trainer = L.Trainer(max_epochs=10, accelerator="auto")
trainer.fit(model, train_dataloaders=train_loader)
# trainer.save_checkpoint("./cvae_mlp.ckpt")
trainer.save_checkpoint("./cvae_cnn.ckpt")

print("Completed.")