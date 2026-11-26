import torch
from torch import nn
from torch.nn import functional as F


###### VAE convolutif pour MNIST (28 x 28, 1 canal) ######
# Même architecture que WAE_MMD (fichier wae_mmd.py) : seuls la perte et
# l'aléa de l'encodeur changent (poly wae_etudiant, section 7).
# Décodeur de Bernoulli : sortie sigmoïde dans (0,1), reconstruction = entropie croisée binaire.

class VAE(nn.Module):

    def __init__(self,
                 in_channels: int = 1,
                 latent_dim: int = 8,
                 hidden_dims: list = None,
                 beta: float = 1.,
                 **kwargs) -> None:
        super(VAE, self).__init__()

        self.latent_dim = latent_dim
        self.beta = beta   # poids du terme KL (beta = 1 : VAE classique)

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

        # deux têtes denses au-dessus de la base convolutive : moyenne et log-variance
        self.fc_mu = nn.Linear(self.hidden_dims[-1] * 4, latent_dim)
        self.fc_log_var = nn.Linear(self.hidden_dims[-1] * 4, latent_dim)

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

        mu = self.fc_mu(result)
        log_var = self.fc_log_var(result)
        return [mu, log_var]

    def reparameterize(self, mu, log_var):
        """
        Astuce de reparamétrisation : z = mu + sigma * eps, eps ~ N(0, I).
        :param mu: (Tensor) moyenne [N x latent_dim]
        :param log_var: (Tensor) log-variance [N x latent_dim]
        :return: (Tensor) [N x latent_dim]
        """
        std = torch.exp(0.5 * log_var)   # log_var = log(sigma^2), donc ceci vaut sigma
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        result = self.decoder_input(z)
        result = result.view(-1, self.hidden_dims[-1], 2, 2)
        result = self.decoder(result)
        result = self.final_layer(result)
        return result

    def forward(self, input, **kwargs):
        mu, log_var = self.encode(input)
        z = self.reparameterize(mu, log_var)
        return [self.decode(z), input, mu, log_var]

    def loss_function(self, *args, **kwargs) -> dict:
        recons = args[0]
        input = args[1]
        mu = args[2]
        log_var = args[3]

        batch_size = input.size(0)

        # entropie croisée binaire, sommée sur les pixels puis moyennée sur le lot
        recons_loss = F.binary_cross_entropy(recons, input, reduction='sum') / batch_size

        # KL( N(mu, sigma^2) || N(0, I) ) en forme close, sommée sur les coordonnées
        kld_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / batch_size

        loss = recons_loss + self.beta * kld_loss
        return {'loss': loss, 'Reconstruction_Loss': recons_loss, 'KLD': kld_loss}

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
