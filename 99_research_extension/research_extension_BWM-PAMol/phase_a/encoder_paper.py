"""PAMol 768-dim cross-fusion, using a trainable HGNN and staged TAPE inputs."""
import torch
from torch import nn

from encoder import HGNN


class MCFPaper(nn.Module):
    DIM = 768

    def __init__(self):
        super().__init__()
        d = self.DIM
        self.protein_structure = nn.Linear(d, d)
        self.protein_seq = nn.Linear(d, d)
        # Preserve the official state layout. These two branches are not used in forward.
        self.add_drug = nn.Sequential(nn.Linear(d, d))
        self.cross_add_drug = nn.Sequential(nn.Linear(d, d))
        self.multi_drug = nn.Sequential(nn.Linear(d, d))
        self.activate = nn.ReLU()
        self.conv1 = nn.Sequential(nn.Conv2d(1, 8, 5), nn.BatchNorm2d(8), nn.MaxPool2d(2), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(8, 8, 5), nn.BatchNorm2d(8), nn.MaxPool2d(2), nn.ReLU())
        self.fc1 = nn.Sequential(nn.Linear(189 * 189 * 8, d), nn.BatchNorm1d(d), nn.ReLU(True))
        self.fc2_global = nn.Sequential(nn.Linear(d * d + d, d), nn.ReLU(True))
        self.fc2_global_reverse = nn.Sequential(nn.Linear(d * d + d, d), nn.ReLU(True))
        self.fc2_cross = nn.Sequential(nn.Linear(d * 5, d), nn.ReLU(True))

    def _cross(self, matrix, global_head):
        # L109–130: local and global; the two directions share conv1/conv2/fc1 only.
        local = self.fc1(self.conv2(self.conv1(matrix.unsqueeze(1))).flatten(1))
        return global_head(torch.cat((local, matrix.flatten(1)), dim=1))

    def forward(self, structure_batch, seq_batch):
        structure = self.protein_structure(structure_batch)
        seq = self.protein_seq(seq_batch)
        cross_pre = self._cross(seq.unsqueeze(2) * structure.unsqueeze(1), self.fc2_global)
        cross_reverse = self._cross(structure.unsqueeze(2) * seq.unsqueeze(1), self.fc2_global_reverse)
        out3 = self.activate(self.multi_drug(structure * seq))
        return self.fc2_cross(torch.cat((structure_batch, seq_batch, cross_pre, cross_reverse, out3), dim=1))


class PaperEncoder(nn.Module):
    def __init__(self, state=None):
        super().__init__()
        self.hgnn, self.mcf = HGNN(), MCFPaper()
        if state is not None:
            self.hgnn.load_state_dict(state['hgnn'], strict=True)
            self.mcf.load_state_dict(state['mcf'], strict=True)

    def forward(self, x, g, mask, tape):
        return self.mcf(self.hgnn(x, g, mask), tape)

    def export(self):
        return {'hgnn': self.hgnn.state_dict(), 'mcf': self.mcf.state_dict()}


def shape_test():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    encoder = PaperEncoder().cpu()
    x = torch.randn(2, 4, 34, device='cpu')
    g = torch.eye(4, device='cpu').repeat(2, 1, 1)
    mask = torch.ones(2, 4, dtype=torch.bool, device='cpu')
    tape = torch.randn(2, 768, device='cpu')
    with torch.no_grad():  # Run in train mode to exercise the B=2 batch norms.
        fp = encoder(x, g, mask, tape)
    assert fp.shape == (2, 768) and torch.isfinite(fp).all(), 'invalid PaperEncoder output'
    hgnn = sum(p.numel() for p in encoder.hgnn.parameters())
    mcf = sum(p.numel() for p in encoder.mcf.parameters())
    print(f'PASS: Fp={tuple(fp.shape)}, HGNN={hgnn:,}, MCF={mcf:,}, total={hgnn+mcf:,} parameters')


if __name__ == '__main__':
    shape_test()
