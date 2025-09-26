import math
import numpy as np
from copy import deepcopy
from time import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error
from torch.nn import MSELoss, BCELoss
from torch.optim import Adam, lr_scheduler
from torch.utils.data import DataLoader
import tqdm

from models.utils.dataset import ReconstructDataset
from models.utils.torch_utility import get_gpu, EarlyStoppingTorch
from models.IGN_FGANomaly import *


params = {
    'batch_size': 256,
    'stride': 1,
    'window_size': 120,
    'z_dim': 10,
    'hidden_dim': 50,
    'rnn_hidden_dim': 50,
    'num_layers': 1,
    'bidirectional': True,
    'cell': 'lstm',
    'lr': 3e-4,
    'if_scheduler': True,
    'scheduler_step_size': 5,
    'scheduler_gamma': 0.5,
    'epoch': 100,
    'early_stop': True,
    'early_stop_tol': 10,
    'weighted_loss': False,
    'strategy': 'linear',
    'adv_rate': 0.01,
    'dis_ar_iter': 1
}


class AdaWeightedLoss(nn.Module):
    def __init__(self, strategy='linear'):
        super(AdaWeightedLoss, self).__init__()
        self.strategy = strategy

    def forward(self, input, target, global_step):
        """
        The reconstruction error will be calculated between x and x', where
        x is a vector of x_dim.

        args:
            input: original values, [bsz,seq,x_dim]
            target: reconstructed values
            global_step: training global step
            strategy: how fast the coefficient w2 shrink to 1.0
        return:
        """
        bsz, seq, x_dim = target.size()

        with torch.no_grad():
            # errors: [bsz,seq]
            # w1: [bsz,seq]
            errors = torch.sqrt(torch.sum((input - target) ** 2, dim=-1))
            error_mean = torch.mean(errors, dim=-1)[:, None]
            error_std = torch.std(errors, dim=-1)[:, None] + 1e-6
            z_score = (errors - error_mean) / error_std
            neg_z_score = -z_score
            w1 = torch.softmax(neg_z_score, dim=-1)

            # exp_z_score: [bsz,seq] -> [bsz,1,seq] -> [bsz,seq,seq] -> [bsz,seq]
            exp_z_score = torch.exp(neg_z_score)
            exp_z_score = exp_z_score[:, None, :].repeat(1, seq, 1)
            step_coeff = torch.ones(size=(seq, seq), dtype=target.dtype, device=target.device)

            for i in range(seq):
                if self.strategy == 'log':
                    step_coeff[i][i] *= np.log(global_step + np.e - 1)
                elif self.strategy == 'linear':
                    step_coeff[i][i] *= global_step
                elif self.strategy == 'nlog':
                    step_coeff[i][i] *= global_step * np.log(global_step + np.e - 1)
                elif self.strategy == 'quadratic':
                    step_coeff[i][i] *= (global_step ** 2)
                else:
                    raise KeyError('Decay function must be one of [\'log\',\'linear\',\'nlog\',\'quadratic\']')

            exp_z_score = exp_z_score * step_coeff
            w2 = torch.sum(exp_z_score, dim=-1) / exp_z_score[:, torch.arange(0, seq), torch.arange(0, seq)]
            w = w1 * w2
            # normalization
            w = (w / torch.sum(w, dim=-1)[:, None])[:, :, None]

        error_matrix = (target - input) ** 2
        return torch.sum(error_matrix * w) / (bsz * x_dim)


class RNNEncoder(nn.Module):
    """
    An implementation of Encoder based on Recurrent neural networks.
    """
    def __init__(self, inp_dim, z_dim, hidden_dim, rnn_hidden_dim, num_layers, bidirectional=False, cell='lstm'):
        """
        args:
            inp_dim: dimension of input value
            z_dim: dimension of latent code
            hidden_dim: dimension of fully connection layers
            rnn_hidden_dim: dimension of rnn cell hidden states
            num_layers: number of layers of rnn cell
            bidirectional: whether use BiRNN cell
            cell: one of ['lstm', 'gru', 'rnn']
        """
        super(RNNEncoder, self).__init__()

        self.inp_dim = inp_dim
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.linear1 = nn.Linear(inp_dim, hidden_dim)
        if bidirectional:
            self.linear2 = nn.Linear(self.rnn_hidden_dim * 2, z_dim)
        else:
            self.linear2 = nn.Linear(self.rnn_hidden_dim, z_dim)

        if cell == 'lstm':
            self.rnn = nn.LSTM(hidden_dim,
                               rnn_hidden_dim,
                               num_layers=num_layers,
                               bidirectional=bidirectional)
        elif cell == 'gru':
            self.rnn = nn.GRU(hidden_dim,
                              rnn_hidden_dim,
                              num_layers=num_layers,
                              bidirectional=bidirectional)
        else:
            self.rnn = nn.RNN(hidden_dim,
                              rnn_hidden_dim,
                              num_layers=num_layers,
                              bidirectional=bidirectional)

    def forward(self, inp):
        # inp shape: [bsz, seq_len, inp_dim]
        self.rnn.flatten_parameters()
        inp = inp.permute(1, 0, 2)
        rnn_inp = torch.tanh(self.linear1(inp))
        rnn_out, _ = self.rnn(rnn_inp)
        z = self.linear2(rnn_out).permute(1, 0, 2)
        return z


class RNNDecoder(nn.Module):
    """
    An implementation of Decoder based on Recurrent neural networks.
    """
    def __init__(self, inp_dim, z_dim, hidden_dim, rnn_hidden_dim, num_layers, bidirectional=False, cell='lstm'):
        """
        args:
            Reference argument annotations of RNNEncoder.
        """
        super(RNNDecoder, self).__init__()

        self.inp_dim = inp_dim
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.linear1 = nn.Linear(z_dim, hidden_dim)
        if bidirectional:
            self.linear2 = nn.Linear(self.rnn_hidden_dim * 2, inp_dim)
        else:
            self.linear2 = nn.Linear(self.rnn_hidden_dim, inp_dim)

        if cell == 'lstm':
            self.rnn = nn.LSTM(hidden_dim,
                               rnn_hidden_dim,
                               num_layers=num_layers,
                               bidirectional=bidirectional)
        elif cell == 'gru':
            self.rnn = nn.GRU(hidden_dim,
                              rnn_hidden_dim,
                              num_layers=num_layers,
                              bidirectional=bidirectional)
        else:
            self.rnn = nn.RNN(hidden_dim,
                              rnn_hidden_dim,
                              num_layers=num_layers,
                              bidirectional=bidirectional)

    def forward(self, z):
        # z shape: [bsz, seq_len, z_dim]
        self.rnn.flatten_parameters()
        z = z.permute(1, 0, 2)
        rnn_inp = torch.tanh(self.linear1(z))
        rnn_out, _ = self.rnn(rnn_inp)
        re_x = self.linear2(rnn_out).permute(1, 0, 2)
        return re_x


class RNNAutoEncoder(nn.Module):
    def __init__(self, inp_dim, z_dim, hidden_dim, rnn_hidden_dim, num_layers, bidirectional=False, cell='lstm'):

        super(RNNAutoEncoder, self).__init__()

        self.encoder = RNNEncoder(inp_dim, z_dim, hidden_dim, rnn_hidden_dim,
                                  num_layers, bidirectional=bidirectional, cell=cell)
        self.decoder = RNNDecoder(inp_dim, z_dim, hidden_dim, rnn_hidden_dim,
                                  num_layers, bidirectional=bidirectional, cell=cell)

    def forward(self, inp):
        # inp shape: [bsz, seq_len, inp_dim]
        z = self.encoder(inp)
        re_inp = self.decoder(z)
        return re_inp, z


class MLPDiscriminator(nn.Module):
    def __init__(self, inp_dim, hidden_dim):
        super(MLPDiscriminator, self).__init__()

        self.dis = nn.Sequential(
            nn.Linear(inp_dim, hidden_dim),
            nn.Tanh(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),

            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, inp):
        seq, df = inp.shape
        c = self.dis(inp)
        return c.view(seq)


class FGANomaly(nn.Module):
    def __init__(self,
                 lr=3e-4,
                 feature=55,
                 window=120,
                 patience=3,
                 num_epoch=100,
                 validation_size=0.2,
                 batch_size=128,
                 idem_weight=0.1,
                 tight_weight=0.1,
                 alpha=1.1,
                 device=None):
        super().__init__()

        self.params = params

        self.lr = self.params['lr']
        self.epoch = self.params['epoch']
        self.window_size = self.params['window_size']
        self.early_stop = self.params['early_stop']
        self.early_stop_tol = self.params['early_stop_tol']
        self.if_scheduler = self.params['if_scheduler']

        self.adv_rate = self.params['adv_rate']
        self.dis_ar_iter = self.params['dis_ar_iter']

        self.weighted_loss = self.params['weighted_loss']
        self.strategy = self.params['strategy']

        self.n_feats = feature
        self.n_window = window
        self.patience = patience
        self.num_epoch = num_epoch
        self.mse = MSELoss()
        self.bce = BCELoss()
        self.ada_mse = AdaWeightedLoss(self.strategy)
        self.batch_size = batch_size
        self.validation_size = validation_size
        self.idem_weight = idem_weight
        self.tight_weight = tight_weight
        self.alpha = alpha
        self.device = device
        self.cuda = True
        # self.device = get_gpu(self.cuda)

        self.ae = RNNAutoEncoder(inp_dim=self.n_feats, z_dim=params['z_dim'], hidden_dim=50, rnn_hidden_dim=50,
                                 num_layers=params['num_layers'], bidirectional=params['bidirectional'], cell='lstm').to(self.device)
        self.ae_copy = RNNAutoEncoder(inp_dim=self.n_feats, z_dim=params['z_dim'], hidden_dim=50, rnn_hidden_dim=50,
                                      num_layers=params['num_layers'], bidirectional=params['bidirectional'],
                                      cell='lstm').requires_grad_(False).to(self.device)
        self.ign = IdempotentLoss(
            idem_weight=self.idem_weight,
            tight_weight=self.tight_weight,
            loss_tight_clamp_ratio=self.alpha,
            model=self.ae_copy,
            weighted_loss=None
        )
        self.dis_ar = MLPDiscriminator(inp_dim=self.n_feats, hidden_dim=50).to(self.device)

        self.ae_optimizer = Adam(params=self.ae.parameters(), lr=self.lr)
        self.ae_scheduler = lr_scheduler.StepLR(optimizer=self.ae_optimizer, step_size=5, gamma=0.5)
        self.ar_optimizer = Adam(params=self.dis_ar.parameters(), lr=self.lr)
        self.ar_scheduler = lr_scheduler.StepLR(optimizer=self.ar_optimizer, step_size=5, gamma=0.5)

        self.early_stopping = EarlyStoppingTorch(None, patience=self.patience)

        self.cur_step = 0
        self.cur_epoch = 0
        self.best_ae = None
        self.best_dis_ar = None
        self.best_val_loss = np.inf
        self.val_loss = None
        self.early_stop_count = 0
        self.re_loss = None
        self.adv_dis_loss = None
        self.time_per_epoch = None

    def fit(self, data):

        tsTrain = data[:int((1 - self.validation_size) * len(data))]
        tsValid = data[int((1 - self.validation_size) * len(data)):]

        for epoch in range(0, self.num_epoch):
            self.cur_epoch += 1
            # Train
            self.train_epoch(tsTrain)
            # Validation
            self.validate(tsValid)

            if self.val_loss < self.best_val_loss and self.best_val_loss - self.val_loss >= 1e-4:
                self.best_val_loss = self.val_loss
                self.best_ae = deepcopy(self.ae)
                self.best_dis_ar = deepcopy(self.dis_ar)
                self.early_stop_count = 0
            elif self.early_stop:
                self.early_stop_count += 1
                if self.early_stop_count > self.early_stop_tol:
                    print('*' * 20 + 'Early stop' + '*' * 20)
                    return
            else:
                pass

            print('[Epoch %d/%d] current training loss is %.5f, val loss is %.5f, adv loss is %.5f'
                  % (epoch + 1, self.epoch, self.re_loss, self.val_loss, self.adv_dis_loss))

    def train_epoch(self, tsTrain):
        train_loader = DataLoader(
            dataset=ReconstructDataset(tsTrain, window_size=self.n_window),
            batch_size=self.batch_size,
            shuffle=True
        )
        loop = tqdm.tqdm(enumerate(train_loader), total=len(train_loader), leave=True)
        for i, (input_data, _) in loop:
            self.cur_step += 1
            x = input_data.float().to(self.device)

            for _ in range(self.dis_ar_iter):
                self.dis_ar_train(x)
            self.ae_train(x)

        if self.if_scheduler:
            self.ar_scheduler.step()
            self.ae_scheduler.step()

    def dis_ar_train(self, x):
        self.ar_optimizer.zero_grad()

        re_x, z = self.ae(x)
        soft_label, hard_label = self.value_to_label(x, re_x)

        actual_normal = x[torch.where(hard_label == 0)]
        re_normal = re_x[torch.where(hard_label == 0)]
        actual_target = torch.ones(size=(actual_normal.shape[0],), dtype=torch.float, device=self.device)
        re_target = torch.zeros(size=(actual_normal.shape[0],), dtype=torch.float, device=self.device)

        re_logits = self.dis_ar(re_normal)
        actual_logits = self.dis_ar(actual_normal)

        re_dis_loss = self.bce(input=re_logits, target=re_target)
        actual_dis_loss = self.bce(input=actual_logits, target=actual_target)

        dis_loss = re_dis_loss + actual_dis_loss
        dis_loss.backward()
        self.ar_optimizer.step()

    def ae_train(self, x):
        bsz, seq, fd = x.shape
        self.ae_optimizer.zero_grad()

        re_x, z = self.ae(x)

        # IGN part
        idem_and_tight_loss = self.ign(input_data=x, output_data=re_x, training_model=self.ae, cur_step = self.cur_step)

        # reconstruction loss
        if self.weighted_loss:
            self.re_loss = self.ada_mse(re_x, x, self.cur_step)
        else:
            self.re_loss = self.mse(re_x, x)

        # adversarial loss
        ar_inp = re_x.contiguous().view(bsz * seq, fd)
        actual_target = torch.ones(size=(ar_inp.shape[0],), dtype=torch.float, device=self.device)
        re_logits = self.dis_ar(ar_inp)
        self.adv_dis_loss = self.bce(input=re_logits, target=actual_target)

        loss = self.re_loss + self.adv_dis_loss * self.adv_rate + idem_and_tight_loss
        loss.backward()
        self.ae_optimizer.step()

    def validate(self, tsValid):
        self.ae.eval()
        valid_loader = DataLoader(
            dataset=ReconstructDataset(tsValid, window_size=self.n_window),
            batch_size=self.batch_size,
            shuffle=False
        )
        gt_values, re_values = self.value_reconstruction_val(valid_loader)

        # IGN part
        idem_and_tight_loss = self.ign(input_data=torch.tensor(gt_values).float().to(self.device),
                                       output_data=torch.tensor(re_values).float().to(self.device),
                                       training_model=self.ae, cur_step=self.cur_step)

        self.val_loss = mean_squared_error(y_true=gt_values.reshape(gt_values.shape[0], -1),
                                           y_pred=re_values.reshape(re_values.shape[0], -1)) + idem_and_tight_loss.item()
        self.ae.train()

    def value_reconstruction_val(self, valid_loader, val=True):
        loop = tqdm.tqdm(enumerate(valid_loader), total=len(valid_loader), leave=True)
        gt_values = []
        reconstructed_values = []
        with torch.no_grad():
            for i, (input_data, _) in loop:
                raw_values = input_data.float().to(self.device)
                if val:
                    reconstructed_value_, z = self.ae(raw_values)
                else:
                    reconstructed_value_, z = self.best_ae(raw_values)

                reconstructed_value_ = reconstructed_value_.detach().cpu().tolist()
                reconstructed_values.extend(reconstructed_value_)
                gt_value_ = raw_values.detach().cpu().tolist()
                gt_values.extend(gt_value_)
        return np.array(gt_values), np.array(reconstructed_values)

    def value_to_label(self, values, re_values):
        with torch.no_grad():
            errors = torch.sqrt(torch.sum((values - re_values) ** 2, dim=-1))
            error_mean = torch.mean(errors, dim=-1)[:, None]
            error_std = torch.std(errors, dim=-1)[:, None] + 1e-6
            z_score = (errors - error_mean) / error_std
            z_score = z_score * (1 - 1 / self.cur_epoch)

            soft_label = torch.sigmoid(z_score)
            rand = torch.rand_like(soft_label)
            hard_label = (soft_label > rand).float()
            return soft_label, hard_label

    def decision_function(self, data):
        test_loader = DataLoader(
            dataset=ReconstructDataset(data, window_size=self.n_window),
            batch_size=self.batch_size,
            shuffle=False
        )

        self.best_ae.eval()
        scores = []
        gt_values, re_values = self.value_reconstruction_val(test_loader, val=False)
        for v1, v2 in zip(gt_values, re_values):
            scores.append(np.sqrt(np.sum((v1 - v2) ** 2)))

        scores = np.asarray(scores)

        self.__anomaly_score = scores

        if self.__anomaly_score.shape[0] < len(data):
            self.__anomaly_score = np.array([self.__anomaly_score[0]] * math.ceil((self.win_size - 1) / 2) +
                                            list(self.__anomaly_score) + [self.__anomaly_score[-1]] * (
                                                    (self.win_size - 1) // 2))

        return self.__anomaly_score
