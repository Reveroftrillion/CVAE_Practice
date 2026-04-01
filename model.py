import sys
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as td    # torch distribution 임포트

import lightning as L

class CVAE_MLP(L.LightningModule):
    def __init__(self, n_dim=2, lr=1e-3):
        super().__init__()
        self.n_dim = n_dim
        self.cond_dim = 10
        self.lr = lr

        # 인코더 부분 정리
        self.encoder_linear_layer_1 = nn.Linear(784 + self.cond_dim, 512) # 최초 입력 크기 = 28 * 28 + cond_dim
        self.encoder_linear_layer_2 = nn.Linear(512, 256)
        self.encoder_mean_layer = nn.Linear(256, self.n_dim)
        self.encoder_log_variance_layer = nn.Linear(256, self.n_dim)

        # 디코더 부분 정리
        self.decoder_linear_layer_1 = nn.Linear(self.n_dim + self.cond_dim, 256)
        self.decoder_linear_layer_2 = nn.Linear(256, 512)
        self.decoder_output_layer = nn.Linear(512, 784)

    
    def encoder(self, x, c):
        x_flattened  = x.view(x.shape[0], -1)   # 이미지 1차원으로 펼치기       
        c = F.one_hot(c, num_classes=10)        # 라벨을 One Hot Vector로 변환
        
        # 이미지와 조건 라벨 결합하기.
        image_and_condition_combined = torch.cat([x_flattened, c], dim=1)
        
        # 히든 레이어 통과
        hidden_state_1 = F.relu(self.encoder_linear_layer_1(image_and_condition_combined))
        hidden_state_2 = F.relu(self.encoder_linear_layer_2(hidden_state_1))

        # 평균과 분산 추출해서 return
        latent_mean = self.encoder_mean_layer(hidden_state_2)
        latent_log_variance = self.encoder_log_variance_layer(hidden_state_2)
        
        return latent_mean, latent_log_variance

    def decoder(self, z, c):
        c = F.one_hot(c, num_classes=10)        # 라벨을 One Hot Vector로 변환
        zc = torch.cat([z,c], dim=1)            # 조건 라벨과 잠재 벡터 결합
        
        # 히든 레이어 통과
        hidden_state_1 = F.relu(self.decoder_linear_layer_1(zc))
        hidden_state_2 = F.relu(self.decoder_linear_layer_2(hidden_state_1))
        
        # 시그모이드 통과시키고, 이미지로 재구성
        x_pred = torch.sigmoid(self.decoder_output_layer(hidden_state_2))
        x_pred = x_pred.view(-1, 1, 28, 28)
        
        return x_pred
    

    # Auto Encoder 구조 고치기
    def training_step(self, batch, batch_idx):
        x, c = batch

        x_pred, latent_mean, latent_log_variance = self(x, c)

        # 최종 Loss = 복원 loss + KLD loss
        recon_loss = F.mse_loss(x_pred, x, reduction='sum') / x.shape[0]
        kld_loss = -0.5 * torch.sum(1 + latent_log_variance - latent_mean.pow(2) - latent_log_variance.exp()) / x.shape[0]
        loss = recon_loss + kld_loss

        self.log("Train Loss = ", loss, prog_bar=True)        
        return loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer
    
    def forward(self, x, c):
        # 평균과 분산을 인코더로 추출
        latent_mean, latent_log_variance = self.encoder(x, c)
        
        # Latent Vector Sampling
        std = torch.exp(0.5 * latent_log_variance)
        eps = torch.randn_like(std)
        z = latent_mean + eps * std
        
        # 디코더 -> 이미지 복원
        x_pred = self.decoder(z, c)
        
        return x_pred, latent_mean, latent_log_variance
    

class CVAE_CNN(L.LightningModule):
    def __init__(self, n_dim=2, lr=1e-3):
        super().__init__()
        self.n_dim = n_dim
        self.cond_dim = 10
        self.lr = lr

        # 인코더 = 이미지 채널 1개 + 조건 채널 10개
        self.enc_conv1 = nn.Conv2d(1 + self.cond_dim, 32, kernel_size=3, stride=2, padding=1)
        self.enc_conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        
        # 28 * 28 이 절반 2번 -> 7 * 7
        # 64채널 * (7 * 7) = 3136
        self.encoder_mean_layer = nn.Linear(3136, self.n_dim)
        self.encoder_log_variance_layer = nn.Linear(3136, self.n_dim)

        # 디코더 부분
        self.decoder_linear = nn.Linear(self.n_dim + self.cond_dim, 3136)
        
        self.dec_conv1 = nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.dec_conv2 = nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1)

    def encoder(self, x, c):
        c = F.one_hot(c, num_classes=self.cond_dim).view(-1, self.cond_dim, 1, 1)
        c = c.expand(-1, self.cond_dim, x.size(2), x.size(3))
        
        # 원본 이미지와 조건 채널 결합
        xc = torch.cat([x, c], dim=1)
        
        hidden_state_1 = F.relu(self.enc_conv1(xc))
        hidden_state_2 = F.relu(self.enc_conv2(hidden_state_1))
        
        # 1차원 펼치기
        hidden_flat = hidden_state_2.view(hidden_state_2.size(0), -1)
        
        latent_mean = self.encoder_mean_layer(hidden_flat)
        latent_log_variance = self.encoder_log_variance_layer(hidden_flat)
        
        return latent_mean, latent_log_variance

    def decoder(self, z, c):
        c = F.one_hot(c, num_classes=self.cond_dim)
        zc = torch.cat([z, c], dim=1)
        
        hidden_flat = F.relu(self.decoder_linear(zc))
        
        # 7 * 7의 64채널 3차원 텐서
        hidden_state_1 = hidden_flat.view(-1, 64, 7, 7)
        
        hidden_state_2 = F.relu(self.dec_conv1(hidden_state_1))
        
        # 시그모이드 거쳐서 이미지 복원
        x_pred = torch.sigmoid(self.dec_conv2(hidden_state_2))
        
        return x_pred

    def training_step(self, batch, batch_idx):
        x, c = batch
        x_pred, latent_mean, latent_log_variance = self(x, c)

        recon_loss = F.mse_loss(x_pred, x, reduction='sum') / x.shape[0]
        kld_loss = -0.5 * torch.sum(1 + latent_log_variance - latent_mean.pow(2) - latent_log_variance.exp()) / x.shape[0]
        loss = recon_loss + kld_loss

        self.log("Train Loss = ", loss, prog_bar=True)        
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

    def forward(self, x, c):
        latent_mean, latent_log_variance = self.encoder(x, c)
        
        std = torch.exp(0.5 * latent_log_variance)
        eps = torch.randn_like(std)
        z = latent_mean + eps * std
        
        x_pred = self.decoder(z, c)
        
        return x_pred, latent_mean, latent_log_variance
    
