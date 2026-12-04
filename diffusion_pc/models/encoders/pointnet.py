import torch
import torch.nn.functional as F
from torch import nn


class PointNetEncoder(nn.Module):
    def __init__(self, zdim, input_dim=3, dense_widths=None, conv_widths=None):
        super().__init__()
        self.zdim = zdim
        dense_widths = (256, 128) if dense_widths is None else tuple(dense_widths)
        if len(dense_widths) != 2 or min(dense_widths) < 1:
            raise ValueError('PointNet requires two positive dense widths')
        conv_widths = (128, 128, 256, 512) if conv_widths is None else tuple(conv_widths)
        if len(conv_widths) != 4 or min(conv_widths) < 1:
            raise ValueError('PointNet requires four positive convolution widths')
        first, second = dense_widths
        c1, c2, c3, c4 = conv_widths
        self.conv1 = nn.Conv1d(input_dim, c1, 1)
        self.conv2 = nn.Conv1d(c1, c2, 1)
        self.conv3 = nn.Conv1d(c2, c3, 1)
        self.conv4 = nn.Conv1d(c3, c4, 1)
        self.bn1 = nn.BatchNorm1d(c1)
        self.bn2 = nn.BatchNorm1d(c2)
        self.bn3 = nn.BatchNorm1d(c3)
        self.bn4 = nn.BatchNorm1d(c4)


        self.fc1_m = nn.Linear(c4, first)
        self.fc2_m = nn.Linear(first, second)
        self.fc3_m = nn.Linear(second, zdim)
        self.fc_bn1_m = nn.BatchNorm1d(first)
        self.fc_bn2_m = nn.BatchNorm1d(second)


        self.fc1_v = nn.Linear(c4, first)
        self.fc2_v = nn.Linear(first, second)
        self.fc3_v = nn.Linear(second, zdim)
        self.fc_bn1_v = nn.BatchNorm1d(first)
        self.fc_bn2_v = nn.BatchNorm1d(second)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.bn4(self.conv4(x))
        x = torch.max(x, 2, keepdim=True)[0].squeeze(2)

        m = F.relu(self.fc_bn1_m(self.fc1_m(x)))
        m = F.relu(self.fc_bn2_m(self.fc2_m(m)))
        m = self.fc3_m(m)
        v = F.relu(self.fc_bn1_v(self.fc1_v(x)))
        v = F.relu(self.fc_bn2_v(self.fc2_v(v)))
        v = self.fc3_v(v)


        return m, v
