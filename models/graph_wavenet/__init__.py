from .gwnet import GWNET


class PaperGraphWaveNet(GWNET):
    def forward(self, batch, _laplacian=None):
        return super().forward(batch)
