import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import tqdm

from models.utils.dataset import ReconstructDataset
from models.utils.torch_utility import get_gpu, EarlyStoppingTorch
from models.IGN_Ordinary import *


class CAE_MModel(nn.Module):
	def __init__(self, feats, window):
		super(CAE_MModel, self).__init__()

		self.n_feats = feats
		self.n_window = window
		self.encoder = nn.Sequential(
			nn.Conv2d(1, 8, (3, 3), 1, 1), nn.Sigmoid(),
			nn.Conv2d(8, 16, (3, 3), 1, 1), nn.Sigmoid(),
			nn.Conv2d(16, 32, (3, 3), 1, 1), nn.Sigmoid(),
		)
		self.decoder = nn.Sequential(
			nn.ConvTranspose2d(32, 4, (3, 3), 1, 1), nn.Sigmoid(),
			nn.ConvTranspose2d(4, 4, (3, 3), 1, 1), nn.Sigmoid(),
			nn.ConvTranspose2d(4, 1, (3, 3), 1, 1), nn.Sigmoid(),
		)

	def forward(self, g):
		# Encode
		z = g.view(-1, 1, self.n_window, self.n_feats)
		z = self.encoder(z)

		# Decode
		x = self.decoder(z)
		return x.squeeze()


class CAE_M(nn.Module):
	def __init__(self,
				 lr=0.001,
                 feature=55,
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

		self.model = CAE_MModel(feats=self.n_feats, window=self.n_window).to(self.device)
		self.model_copy = CAE_MModel(feats=self.n_feats, window=self.n_window).requires_grad_(False).to(self.device)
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
				output = self.model(input)

				# IGN part
				idem_and_tight_loss = self.ign(input_data=input, output_data=output, training_model=self.model)

				rec_loss = self.criterion(output, input)
				loss = torch.mean(rec_loss) + idem_and_tight_loss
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
					output = self.model(input)

					# IGN part
					idem_and_tight_loss = self.ign(input_data=input, output_data=output, training_model=self.model)

					rec_loss = self.criterion(output, input)
					loss = torch.mean(rec_loss) + idem_and_tight_loss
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
				output = self.model(input)
				rec_loss = self.criterion(output.view(-1, self.n_feats * self.n_window),
										  input.view(-1, self.n_feats * self.n_window))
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
