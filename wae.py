import torch
from torch import nn
from torch.nn import functional as F



class WAE(nn.Module):

    def __init__(self,
                 in_channels: int = 1,
                 latent_dim: int = 12,
                 hidden_dims: list = None,
                 z_var: float = 2.,
                 reg_weight: float = 100.,
                 mmd_kernel: str = 'rbf',
                 **kwargs) -> None:
        super().__init__()

        self.latent_dim = latent_dim
        self.z_var = z_var
        self.reg_weight = reg_weight 
        self.mmd_kernel = mmd_kernel

        if hidden_dims is None:
            hidden_dims = [128, 256, 512, 1024]   # réglages de [26] sur MNIST
        self.hidden_dims = list(hidden_dims)      # copie : on ne modifie jamais la liste reçue

        ###### Encodeur ######
        # 28 -> 14 -> 7 -> 4 -> 2 (convolution 3x3, pas 2, padding 1)
        modules = []
        for h_dim in self.hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels=h_dim,
                              kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(h_dim),
                    nn.ReLU())
            )
            in_channels = h_dim

        self.encoder = nn.Sequential(*modules)

        #Latent dimension a dim 12 parce que dans VAE il y a 2 tete de 8 dim
        self.z_hat = nn.Linear(self.hidden_dims[-1] * 4, latent_dim)

        ###### Décodeur ######
        # 2 -> 4 -> 7 -> 14 -> 28 : le output_padding vaut 0 à la 2e couche pour tomber sur 7 (et non 8)
        self.decoder_input = nn.Linear(latent_dim, self.hidden_dims[-1] * 4)

        hidden_dims_dec = self.hidden_dims[::-1]   # [1024, 512, 256, 128]
        sorties_padding = [1, 0, 1]

        modules = []
        for i in range(len(hidden_dims_dec) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(hidden_dims_dec[i],
                                       hidden_dims_dec[i + 1],
                                       kernel_size=3,
                                       stride=2,
                                       padding=1,
                                       output_padding=sorties_padding[i]),
                    nn.BatchNorm2d(hidden_dims_dec[i + 1]),
                    nn.ReLU())
            )

        self.decoder = nn.Sequential(*modules)

        # dernière montée 14 -> 28, puis une convolution vers 1 canal et la sigmoïde
        self.final_layer = nn.Sequential(
                            nn.ConvTranspose2d(hidden_dims_dec[-1],
                                               hidden_dims_dec[-1],
                                               kernel_size=3,
                                               stride=2,
                                               padding=1,
                                               output_padding=1),
                            nn.BatchNorm2d(hidden_dims_dec[-1]),
                            nn.ReLU(),
                            nn.Conv2d(hidden_dims_dec[-1], out_channels=1,
                                      kernel_size=3, padding=1),
                            nn.Sigmoid())

    def encode(self, input):
        """
        Encode l'entrée et renvoie les paramètres de la loi gaussienne Q(z | x).
        :param input: (Tensor) [N x C x H x W]
        :return: (list) [mu, log_var], chacun de taille [N x latent_dim]
        """
        result = self.encoder(input)
        result = torch.flatten(result, start_dim=1)

        z_hat = self.z_hat(result)
        return z_hat


    def decode(self, z):
        result = self.decoder_input(z)
        result = result.view(-1, self.hidden_dims[-1], 2, 2)
        result = self.decoder(result)
        result = self.final_layer(result)
        return result

    def forward(self, input, **kwargs):
        z_hat = self.encode(input)
        return [self.decode(z_hat), input, z_hat]

    def compute_rbf(self, x1, x2, eps = 1e-7):
        z_dim = x2.size(-1)
        sigma = 2. * z_dim * self.z_var
        result = torch.exp(-((x1 - x2).pow(2).mean(-1) / sigma))
        return result

    def compute_inv_mult_quad(self, x1, x2, eps = 1e-7):
        z_dim = x2.size(-1)
        C = 2 * z_dim * self.z_var
        kernel = C / (eps + C + (x1 - x2).pow(2).sum(dim = -1))
        result = kernel.sum() - kernel.diag().sum()
        return result

        
    def compute_mmd(self, z, reg_weight, compute_kernel):
        # Sample from prior (Gaussian) distribution
        prior_z = torch.randn_like(z)

        prior_z__kernel = compute_kernel(prior_z, prior_z)
        z__kernel = compute_kernel(z, z)
        priorz_z__kernel = compute_kernel(prior_z, z)

        mmd = reg_weight * prior_z__kernel.mean() + \
            reg_weight * z__kernel.mean() - \
            2 * reg_weight * priorz_z__kernel.mean()
        return mmd

    def mmd_loss(self, *args, **kwargs) -> dict:

        input = args[1]
        recons = args[0]
        latent = args[2]
        batch_size = input.size(0)
        bias_corr = batch_size *  (batch_size - 1)
        weight = self.reg_weight / bias_corr

        recons_loss =F.mse_loss(input, recons, reduction='sum') / batch_size

        if self.mmd_kernel == 'rbf':
            mmd_loss = self.compute_mmd(latent, weight, self.compute_rbf)
        elif self.mmd_kernel == 'imq':
            mmd_loss = self.compute_mmd(latent, weight, self.compute_inv_mult_quad)
        else:
            raise ValueError("Invalid MMD kernel")

        loss = recons_loss + mmd_loss
        return {'loss': loss, 'Reconstruction_Loss':recons_loss, 'MMD': mmd_loss}


    def sample(self, num_samples: int, current_device, **kwargs):
        """
        Tire z ~ N(0, I) (la loi a priori) et renvoie les images décodées.
        :param num_samples: (Int) nombre d'échantillons
        :param current_device: device du modèle
        :return: (Tensor) [num_samples x 1 x 28 x 28]
        """
        z = torch.randn(num_samples, self.latent_dim)
        z = z.to(current_device)

        samples = self.decode(z)
        return samples

    def generate(self, x, **kwargs):
        """
        Renvoie la reconstruction d'une image x (avec le bruit de l'encodeur).
        :param x: (Tensor) [B x C x H x W]
        :return: (Tensor) [B x C x H x W]
        """
        return self.forward(x)[0]