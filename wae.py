import torch
from torch import nn
from torch.nn import functional as F



class WAE(nn.Module):

    def __init__(self,
                 in_channels: int = 1,
                 latent_dim: int = 8,
                 hidden_dims: list = None,
                 z_var: float = 1.,
                 reg_weight: float = 10.,
                 mmd_kernel: str = 'imq',
                 **kwargs) -> None:
        super().__init__()

        self.latent_dim = latent_dim      # d_z = 8 comme le VAE (poly, point 3.1) : z est le code, pas (mu, log_var)
        self.z_var = z_var                # variance sigma_z^2 de la loi a priori N(0, sigma_z^2 I)
        self.reg_weight = reg_weight      # lambda (10 dans [26] sur MNIST)
        self.mmd_kernel = mmd_kernel      # 'imq' (poly) ou 'rbf'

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

        # encodeur déterministe : une seule tête dense qui donne directement le code z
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
        Encode l'entrée et renvoie le code déterministe z = E(x).
        :param input: (Tensor) [N x C x H x W]
        :return: (Tensor) [N x latent_dim]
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

    ###### Noyaux ######
    # x1 : [N x 1 x D], x2 : [1 x M x D] (diffusion) -> on renvoie la matrice [N x M] des k(x1_i, x2_j)
    # La diagonale n'est PAS retirée ici : c'est compute_mmd qui s'en charge.

    def compute_rbf(self, x1, x2, eps = 1e-7):
        z_dim = x2.size(-1)
        C = 2. * z_dim * self.z_var
        dist2 = (x1 - x2).pow(2).sum(dim=-1)       # somme (et non moyenne) sur les coordonnées
        result = torch.exp(-dist2 / C)
        return result

    def compute_inv_mult_quad(self, x1, x2, eps = 1e-7):
        z_dim = x2.size(-1)
        C = 2. * z_dim * self.z_var
        dist2 = (x1 - x2).pow(2).sum(dim=-1)
        result = C / (eps + C + dist2)
        return result


    def compute_mmd(self, z, compute_kernel):
        """
        Estimateur sans biais (U-statistique, formule (4) du poly) de MMD^2(P_Z, Q_Z), non pondéré.
        """
        n = z.size(0)

        # échantillon de la loi a priori N(0, z_var I)
        prior_z = torch.randn_like(z) * (self.z_var ** 0.5)

        # [N x 1 x D] et [1 x N x D] : le noyau est calculé sur TOUTES les paires (i, j)
        prior_z__kernel = compute_kernel(prior_z.unsqueeze(1), prior_z.unsqueeze(0))
        z__kernel = compute_kernel(z.unsqueeze(1), z.unsqueeze(0))
        priorz_z__kernel = compute_kernel(prior_z.unsqueeze(1), z.unsqueeze(0))

        # on retire la diagonale des deux premiers termes (pas du terme croisé)
        terme_prior = (prior_z__kernel.sum() - prior_z__kernel.diag().sum()) / (n * (n - 1))
        terme_z = (z__kernel.sum() - z__kernel.diag().sum()) / (n * (n - 1))
        terme_croise = priorz_z__kernel.mean()

        mmd = terme_prior + terme_z - 2 * terme_croise
        return mmd

    def mmd_loss(self, *args, **kwargs) -> dict:

        input = args[1]
        recons = args[0]
        latent = args[2]
        batch_size = input.size(0)

        # c(x, y) = ||x - y||^2 sommé sur les pixels, moyenné sur le lot
        recons_loss = F.mse_loss(input, recons, reduction='sum') / batch_size

        if self.mmd_kernel == 'rbf':
            mmd2 = self.compute_mmd(latent, self.compute_rbf)
        elif self.mmd_kernel == 'imq':
            mmd2 = self.compute_mmd(latent, self.compute_inv_mult_quad)
        else:
            raise ValueError("Invalid MMD kernel")

        mmd_loss = self.reg_weight * mmd2          # lambda * MMD^2

        loss = recons_loss + mmd_loss
        return {'loss': loss, 'Reconstruction_Loss':recons_loss, 'MMD': mmd_loss, 'MMD2': mmd2}


    def sample(self, num_samples: int, current_device, **kwargs):
        """
        Tire z ~ N(0, z_var I) (la loi a priori) et renvoie les images décodées.
        :param num_samples: (Int) nombre d'échantillons
        :param current_device: device du modèle
        :return: (Tensor) [num_samples x 1 x 28 x 28]
        """
        z = torch.randn(num_samples, self.latent_dim) * (self.z_var ** 0.5)
        z = z.to(current_device)

        samples = self.decode(z)
        return samples

    def generate(self, x, **kwargs):
        """
        Renvoie la reconstruction d'une image x (encodeur déterministe).
        :param x: (Tensor) [B x C x H x W]
        :return: (Tensor) [B x C x H x W]
        """
        return self.forward(x)[0]
