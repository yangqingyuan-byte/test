import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import tqdm

from models.utils.dataset import ReconstructDataset
from models.utils.torch_utility import get_gpu, EarlyStoppingTorch
from models.IGN_DAGMM import *


class DAGMMModel(nn.Module):
	def __init__(self, feats, hidden, latent, window):
		super(DAGMMModel, self).__init__()

		self.n_feats = feats
		self.n_hidden = hidden
		self.n_latent = latent
		self.n_window = window
		self.n = self.n_feats * self.n_window
		self.n_gmm = self.n_feats * self.n_window
		self.encoder = nn.Sequential(
			nn.Linear(self.n, self.n_hidden), nn.Tanh(),
			nn.Linear(self.n_hidden, self.n_hidden), nn.Tanh(),
			nn.Linear(self.n_hidden, self.n_latent)
		)
		self.decoder = nn.Sequential(
			nn.Linear(self.n_latent, self.n_hidden), nn.Tanh(),
			nn.Linear(self.n_hidden, self.n_hidden), nn.Tanh(),
			nn.Linear(self.n_hidden, self.n), nn.Sigmoid(),
		)
		self.estimate = nn.Sequential(
			nn.Linear(self.n_latent+2, self.n_hidden), nn.Tanh(), nn.Dropout(0.5),
			nn.Linear(self.n_hidden, self.n_gmm), nn.Softmax(dim=1),
		)

	def compute_reconstruction(self, x, x_hat):
		relative_euclidean_distance = (x-x_hat).norm(2, dim=1) / x.norm(2, dim=1)
		cosine_similarity = F.cosine_similarity(x, x_hat, dim=1)
		return relative_euclidean_distance, cosine_similarity

	def forward(self, x):
		x = x.reshape(x.shape[0], -1)

		# Encode-Decoder
		z_c = self.encoder(x)
		x_hat = self.decoder(z_c)

		# Compute Reconstruction
		rec_1, rec_2 = self.compute_reconstruction(x, x_hat)
		z = torch.cat([z_c, rec_1.unsqueeze(-1), rec_2.unsqueeze(-1)], dim=1)

		# Estimate
		gamma = self.estimate(z)
		return z_c, x_hat.reshape(x_hat.shape[0], self.n_window, self.n_feats), z, gamma.reshape(x_hat.shape[0], self.n_window, self.n_feats)


class DAGMM(nn.Module):
	def __init__(self, lr=0.001,
				 feature=55,
				 hidden=16,
				 latent=8,
				 window=50,
				 patience=3,
				 num_epoch=100,
				 validation_size=0.2,
				 batch_size=128,
				 idem_weight=0.1,
				 tight_weight=0.1,
				 alpha=1.1,
				 device=None):
		super().__init__()

		self.lr = lr
		self.n_feats = feature
		self.n_hidden = hidden
		self.n_latent = latent
		self.n_window = window
		self.patience = patience
		self.num_epoch = num_epoch
		self.criterion = nn.MSELoss(reduction='none')
		self.batch_size = batch_size
		self.validation_size = validation_size
		self.idem_weight = idem_weight
		self.tight_weight = tight_weight
		self.alpha = alpha
		self.device = device

		self.cuda = True
		# self.device = get_gpu(self.cuda)

		self.model = DAGMMModel(feats=self.n_feats, hidden=self.n_hidden, latent=self.n_latent, window=self.n_window).to(self.device)
		self.model_copy = DAGMMModel(feats=self.n_feats, hidden=self.n_hidden, latent=self.n_latent, window=self.n_window).requires_grad_(False).to(self.device)
		self.ign = IdempotentLoss(
			idem_weight=self.idem_weight,
			tight_weight=self.tight_weight,
			loss_tight_clamp_ratio=self.alpha,
			model=self.model_copy
		)

		self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
		self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 5, 0.9)
		self.early_stopping = EarlyStoppingTorch(None, patience=self.patience)

	def fit(self, data):

		tsTrain = data[:int((1 - self.validation_size) * len(data))]
		tsValid = data[int((1 - self.validation_size) * len(data)):]

		train_loader = DataLoader(
			dataset=ReconstructDataset(tsTrain, window_size=self.n_window),
			batch_size=self.batch_size,
			shuffle=True
		)

		valid_loader = DataLoader(
			dataset=ReconstructDataset(tsValid, window_size=self.n_window),
			batch_size=self.batch_size,
			shuffle=False
		)

		for epoch in range(0, self.num_epoch):
			# Train
			self.model.train(mode=True)
			loop = tqdm.tqdm(enumerate(train_loader), total=len(train_loader), leave=True)

			for i, (input_data, _) in loop:
				input = input_data.float().to(self.device)
				z_c, x_hat, z, gamma = self.model(input)

				# IGN part
				idem_and_tight_loss = self.ign(input_data=input, output_data=x_hat, training_model=self.model)

				rec_loss = self.criterion(x_hat, input)
				gamma_loss = self.criterion(gamma, input)

				loss = torch.mean(rec_loss) + torch.mean(gamma_loss) + idem_and_tight_loss
				self.optimizer.zero_grad()
				loss.backward()
				self.optimizer.step()
				self.scheduler.step()

			# Validation
			self.model.eval()
			avg_loss_val = 0
			loop = tqdm.tqdm(enumerate(valid_loader), total=len(valid_loader), leave=True)
			with torch.no_grad():
				for i, (input_data, _) in loop:
					input = input_data.float().to(self.device)
					z_c, x_hat, z, gamma = self.model(input)

					# IGN part
					idem_and_tight_loss = self.ign(input_data=input, output_data=x_hat, training_model=self.model)

					rec_loss = self.criterion(x_hat, input)
					gamma_loss = self.criterion(gamma, input)

					loss = torch.mean(rec_loss) + torch.mean(gamma_loss) + idem_and_tight_loss
					avg_loss_val += loss.cpu().item()
					loop.set_description(f"Validation Epoch [{epoch + 1}/{self.num_epoch}]")
					loop.set_postfix(loss=loss.item(), avg_loss_val=avg_loss_val / (epoch + 1))

			avg_loss = avg_loss_val / len(valid_loader)
			self.early_stopping(avg_loss, self.model)
			if self.early_stopping.early_stop:
				print("Early stopping")
				break

	def decision_function(self, data):
		test_loader = DataLoader(
			dataset=ReconstructDataset(data, window_size=self.n_window),
			batch_size=self.batch_size,
			shuffle=False
		)

		self.model.eval()
		scores = []
		loop = tqdm.tqdm(enumerate(test_loader), total=len(test_loader), leave=True)

		with torch.no_grad():
			for i, (input_data, _) in loop:
				input = input_data.float().to(self.device)
				z_c, x_hat, z, gamma = self.model(input)
				rec_loss = self.criterion(x_hat.view(-1, self.n_feats*self.n_window), input.view(-1, self.n_feats*self.n_window))
				loss = torch.mean(rec_loss, axis=-1)
				scores.append(loss.cpu())

		scores = torch.cat(scores, dim=0)
		scores = scores.numpy()

		self.__anomaly_score = scores

		if self.__anomaly_score.shape[0] < len(data):
			self.__anomaly_score = np.array([self.__anomaly_score[0]] * math.ceil((self.win_size - 1) / 2) +
											list(self.__anomaly_score) + [self.__anomaly_score[-1]] * (
														(self.win_size - 1) // 2))

		return self.__anomaly_score
