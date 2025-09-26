import torch
import torch.nn as nn
import torch.nn.functional as F

class IdempotentLoss(nn.Module):

    def __init__(self, model, idem_weight, tight_weight, loss_tight_clamp_ratio):
        super().__init__()
        self.training_model_copy = model
        self.idem_weight = idem_weight
        self.tight_weight = tight_weight
        self.loss_tight_clamp_ratio = loss_tight_clamp_ratio

    def forward(self, input_data, output_data, training_model):
        """
        This function is used to calculate idempotence loss and tightness loss (Ordinary Version)
        :param input_data: input to the model (batch_size, window_size, feature)
        :param output_data: reconstructed output from the model
        :param training_model: model in training
        :return: weighted loss
        """

        # Get the number of samples in the current batch
        cur_input_time_series = input_data[0]
        cur_input_hidden = input_data[1]
        window_size = cur_input_time_series.shape[1]
        feature_size = cur_input_time_series.shape[2]

        cur_batch_size = cur_input_time_series.shape[0]

        # Reconstruction loss (This loss will be ignored here and calculated in the training loops)
        loss_rec = F.mse_loss(cur_input_time_series, output_data, reduction='none').reshape(cur_batch_size, -1).mean(dim=-1)

        # (batch_size, window_size, feature) ---> (batch_size, feature, window_size)
        idem_data = cur_input_time_series.permute(0, 2, 1)
        self.training_model_copy.load_state_dict(training_model.state_dict())
        freq_means_and_stds = torch.stack(self.get_freq_means_and_stds(idem_data)).unsqueeze(0)
        num_dims = len(freq_means_and_stds.shape) - 1
        freq_means_and_stds = freq_means_and_stds.repeat(idem_data.shape[0], *(1,) * num_dims).unbind(dim=1)
        z = self.get_noise(*freq_means_and_stds)
        # (batch_size, feature, window_size) ---> (batch_size, window_size, feature)
        z = z.permute(0, 2, 1)
        fz, _, _, _, fh = training_model(z, cur_input_hidden)
        f_z = fz.detach()
        f_h = fh.detach()
        ff_z, _, _, _, ff_h = training_model(f_z, f_h)
        f_fz, _, _, _, f_fh = self.training_model_copy(fz, fh)

        # Idempotent loss
        loss_idem = F.l1_loss(f_fz, fz, reduction='mean')

        # Tightness loss
        loss_tight = -F.l1_loss(ff_z, f_z, reduction='none').reshape(cur_batch_size, -1).mean(dim=-1)
        loss_tight_clamp = self.loss_tight_clamp_ratio * loss_rec
        loss_tight = F.tanh(loss_tight / loss_tight_clamp) * loss_tight_clamp
        loss_rec = loss_rec.mean()
        loss_tight = loss_tight.mean()

        # Get total loss 'without' reconstruction loss
        loss = self.idem_weight * loss_idem + self.tight_weight * loss_tight
        return loss

    def get_freq_means_and_stds(self, x):
        freq = torch.fft.fft(x, dim=-1)
        real_mean = freq.real.mean(dim=0)
        real_std = freq.real.std(dim=0)
        imag_mean = freq.imag.mean(dim=0)
        imag_std = freq.imag.std(dim=0)
        return real_mean, real_std, imag_mean, imag_std

    def get_noise(self, real_mean, real_std, imag_mean, imag_std):
        freq_real = torch.normal(real_mean, real_std)
        freq_imag = torch.normal(imag_mean, imag_std)
        freq = freq_real + 1j * freq_imag
        noise = torch.fft.ifft(freq, dim=-1)
        return noise.real


if __name__ == '__main__':
    batch_size = 16
    length = 32
    feature = 64
    a = torch.randn(batch_size, length, feature)
    b = torch.randn(batch_size, length, feature)
    IGN = IdempotentLoss(
        model=None,
        rec_weight=1.0,
        idem_weight=1.0,
        tight_weight=1.0,
        loss_tight_clamp_ratio=1.5
    )
    IGN(input_data=a, output_data=b, training_model=None)
