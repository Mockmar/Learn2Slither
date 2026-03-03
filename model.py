import torch
import torch.nn as nn
import os


class Model(nn.Module):
    def __init__(self, input_size=24, output_size=4):
        super(Model, self).__init__()

        self.backbone = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(256, 128),
            nn.ReLU(),
        )

        self.value_head = nn.Linear(128, 1)  # V(s)
        self.advantage_head = nn.Linear(128, output_size)  # A(s,a)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.fill_(0.01)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
            single_sample = True
        else:
            single_sample = False
        features = self.backbone(x)
        value = self.value_head(features)
        advantage = self.advantage_head(features)
        # Q(s,a) = V(s) + [A(s,a) - mean(A(s,a's))]
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        if single_sample:
            q_values = q_values.squeeze(0)
        return q_values

    def save_model(self, filepath='model.pth'):
        """Sauvegarde le modèle"""
        torch.save(self.state_dict(), filepath)
        print(f"Modèle sauvegardé dans {filepath}")

    def load_model(self, filepath='model.pth'):
        """Charge le modèle depuis un fichier"""
        if os.path.exists(filepath):
            self.load_state_dict(torch.load(filepath))
            print(f"Modèle chargé depuis {filepath}")
            return True
        else:
            print(f"Fichier {filepath} non trouvé")
            return False

    @staticmethod
    def load_from_file(filepath='model.pth'):
        """Méthode statique pour charger un modèle depuis un fichier"""
        model = Model()
        if model.load_model(filepath):
            return model
        return None
