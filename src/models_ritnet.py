"""
RITnet-inspired compact DenseNet-U-Net (Chaudhary et al., arXiv:1910.00694).
Dense connections give an extremely small, parameter-efficient segmenter
(~0.25-1M params, trained from scratch). Reimplemented faithfully for the
binary sand boil task as an efficiency baseline in the architecture ablation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DownBlock(nn.Module):
    def __init__(self, cin, cout, down=True, prob=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv21 = nn.Conv2d(cin + cout, cout, 1)
        self.conv22 = nn.Conv2d(cout, cout, 3, padding=1)
        self.conv31 = nn.Conv2d(cin + 2 * cout, cout, 1)
        self.conv32 = nn.Conv2d(cout, cout, 3, padding=1)
        self.pool = nn.AvgPool2d(2) if down else None
        self.relu = nn.LeakyReLU(inplace=True)
        self.bn = nn.BatchNorm2d(cout)
        self.do = nn.Dropout2d(prob) if prob > 0 else nn.Identity()

    def forward(self, x):
        if self.pool is not None:
            x = self.pool(x)
        x1 = self.relu(self.do(self.conv1(x)))
        x21 = torch.cat([x, x1], 1)
        x22 = self.relu(self.do(self.conv22(self.conv21(x21))))
        x31 = torch.cat([x21, x22], 1)
        out = self.relu(self.do(self.conv32(self.conv31(x31))))
        return self.bn(out)


class UpBlock(nn.Module):
    def __init__(self, cskip, cin, cout, prob=0.0):
        super().__init__()
        self.conv11 = nn.Conv2d(cskip + cin, cout, 1)
        self.conv12 = nn.Conv2d(cout, cout, 3, padding=1)
        self.conv21 = nn.Conv2d(cskip + cin + cout, cout, 1)
        self.conv22 = nn.Conv2d(cout, cout, 3, padding=1)
        self.relu = nn.LeakyReLU(inplace=True)
        self.do = nn.Dropout2d(prob) if prob > 0 else nn.Identity()

    def forward(self, skip, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = torch.cat([x, skip], 1)
        x1 = self.relu(self.do(self.conv12(self.conv11(x))))
        x21 = torch.cat([x, x1], 1)
        return self.relu(self.do(self.conv22(self.conv21(x21))))


class RITnet(nn.Module):
    def __init__(self, in_ch=3, classes=1, c=32, prob=0.0):
        super().__init__()
        self.d1 = DownBlock(in_ch, c, down=False, prob=prob)
        self.d2 = DownBlock(c, c, prob=prob)
        self.d3 = DownBlock(c, c, prob=prob)
        self.d4 = DownBlock(c, c, prob=prob)
        self.d5 = DownBlock(c, c, prob=prob)
        self.u1 = UpBlock(c, c, c, prob=prob)
        self.u2 = UpBlock(c, c, c, prob=prob)
        self.u3 = UpBlock(c, c, c, prob=prob)
        self.u4 = UpBlock(c, c, c, prob=prob)
        self.head = nn.Conv2d(c, classes, 1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        x4 = self.d4(x3)
        x5 = self.d5(x4)
        y = self.u1(x4, x5)
        y = self.u2(x3, y)
        y = self.u3(x2, y)
        y = self.u4(x1, y)
        return self.head(y)
