import torch
import torch.nn as nn

# NOTE: every Conv2d is bias=False. MPCB's MultParConvBN(A, U, G, H) takes the
# conv WEIGHT and the BatchNorm's (G, H) only -- it never sees conv.bias, so a
# bias=True conv silently evaluates G*conv(x)+H where torch computes
# G*(conv(x)+b)+H. That shows up as a constant per-channel offset (measured:
# 0.176 on channel 1) and rms ~5e-2. poly/models/Lenet.py sets bias=False for
# the same reason. A conv followed by BatchNorm has a redundant bias anyway.
__all__ = ['LeNet5', 'lenet5', 'LeNet5Sq', 'lenet5sq', 'LeNet5Sq8', 'lenet5sq8', 'LeNet5SqFull', 'lenet5sqfull']

use_cuda = torch.cuda.is_available()


class LeNet5(nn.Module):
    """LeNet-5 in the layer-naming convention the MPCB benchmarks expect.

    Convolutions are SAME-padded (padding = (k-1)//2), because MPCB's packing
    infers the output extent from the pooling stride alone -- see InferShapes.
    32x32 -> conv -> 32x32 -> pool -> 16x16 -> conv -> 16x16 -> pool -> 8x8,
    so the flattened feature vector is 16*8*8 rather than the textbook 16*5*5.
    """

    def __init__(self):
        super(LeNet5, self).__init__()
        self.Conv2d_1 = nn.Conv2d(kernel_size=5, in_channels=1, out_channels=6, padding=2, bias=False)
        self.bn_1 = nn.BatchNorm2d(6)
        self.avgpool_1 = nn.AvgPool2d((2, 2), stride=2)

        self.Conv2d_2 = nn.Conv2d(kernel_size=5, in_channels=6, out_channels=16, padding=2, bias=False)
        self.bn_2 = nn.BatchNorm2d(16)
        self.avgpool_2 = nn.AvgPool2d((2, 2), stride=2)

        self.fc_1 = nn.Linear(16 * 8 * 8, 120)
        self.fc_2 = nn.Linear(120, 84)
        self.fc_3 = nn.Linear(84, 10)
        self.mish = nn.SiLU()

        if use_cuda:
            self.Conv2d_1 = self.Conv2d_1.cuda()
            self.bn_1 = self.bn_1.cuda()
            self.avgpool_1 = self.avgpool_1.cuda()
            self.Conv2d_2 = self.Conv2d_2.cuda()
            self.bn_2 = self.bn_2.cuda()
            self.avgpool_2 = self.avgpool_2.cuda()
            self.fc_1 = self.fc_1.cuda()
            self.fc_2 = self.fc_2.cuda()
            self.fc_3 = self.fc_3.cuda()
            self.mish = self.mish.cuda()

    def forward(self, x):
        x = self.Conv2d_1(x)
        x = self.bn_1(x)
        x = self.mish(x)
        x = self.avgpool_1(x)

        x = self.Conv2d_2(x)
        x = self.bn_2(x)
        x = self.mish(x)
        x = self.avgpool_2(x)

        x = x.view(-1, 16 * 8 * 8)
        x = self.mish(self.fc_1(x))
        x = self.mish(self.fc_2(x))
        x = self.fc_3(x)
        return x


def lenet5():
    return LeNet5()


class LeNet5Sq(nn.Module):
    """LeNet-5 conv trunk with a single linear classifier.

    Two differences from LeNet5 above, both forced by the level budget rather
    than by accuracy:
      * x^2 activations instead of SiLU. Func.HE_SiLU is a degree-16 BSGS
        polynomial and costs 8 levels; x*x costs 1.
      * one 1024->10 classifier instead of 1024->120->84->10. Each extra FC is
        2 levels plus its activation.
    Depth: conv(2) + sq(1) + pool(1) + conv(2) + sq(1) + pool(1) + fc(2) = 10.
    """

    def __init__(self):
        super(LeNet5Sq, self).__init__()
        self.Conv2d_1 = nn.Conv2d(kernel_size=5, in_channels=1, out_channels=6, padding=2, bias=False)
        self.bn_1 = nn.BatchNorm2d(6)
        self.avgpool_1 = nn.AvgPool2d((2, 2), stride=2)

        self.Conv2d_2 = nn.Conv2d(kernel_size=5, in_channels=6, out_channels=16, padding=2, bias=False)
        self.bn_2 = nn.BatchNorm2d(16)
        self.avgpool_2 = nn.AvgPool2d((2, 2), stride=2)

        # 16 channels at 8x8; ko = 4 after two stride-2 pools and 16 % (ko*ko) == 0,
        # so MPCB.Reshape's to*ko*ko*ho*wo lands exactly on 1024.
        self.fc_1 = nn.Linear(16 * 8 * 8, 10)

    def forward(self, x):
        x = self.avgpool_1(torch.square(self.bn_1(self.Conv2d_1(x))))
        x = self.avgpool_2(torch.square(self.bn_2(self.Conv2d_2(x))))
        return self.fc_1(x.view(-1, 16 * 8 * 8))


class LeNet5Sq8(nn.Module):
    """One conv block and a classifier -- the deepest LeNet that fits 8 limbs.

    out_channels is 8, not LeNet's 6: the classifier reads the packed tensor,
    and MPCB.Reshape needs co divisible by ko*ko (= 4 after one stride-2 pool).
    Depth: conv(2) + sq(1) + pool(1) + fc(2) = 6.
    """

    def __init__(self):
        super(LeNet5Sq8, self).__init__()
        self.Conv2d_1 = nn.Conv2d(kernel_size=5, in_channels=1, out_channels=8, padding=2, bias=False)
        self.bn_1 = nn.BatchNorm2d(8)
        self.avgpool_1 = nn.AvgPool2d((2, 2), stride=2)
        self.fc_1 = nn.Linear(8 * 16 * 16, 10)

    def forward(self, x):
        x = self.avgpool_1(torch.square(self.bn_1(self.Conv2d_1(x))))
        return self.fc_1(x.view(-1, 8 * 16 * 16))


def lenet5sq():
    return LeNet5Sq()


def lenet5sq8():
    return LeNet5Sq8()


class LeNet5SqFull(nn.Module):
    """The complete LeNet-5 layer sequence, square activations.

    C1 S2 C3 S4 C5 F6 OUTPUT, all seven learnable stages present -- C5 and F6
    as the 120- and 84-unit fully connected layers. Only the activation departs
    from LeCun. Kept to measure what the full classifier head costs; see
    LeNet5Sq for the version that fits N=2^14.
    """

    def __init__(self):
        super(LeNet5SqFull, self).__init__()
        self.Conv2d_1 = nn.Conv2d(kernel_size=5, in_channels=1, out_channels=6, padding=2, bias=False)
        self.bn_1 = nn.BatchNorm2d(6)
        self.avgpool_1 = nn.AvgPool2d((2, 2), stride=2)

        self.Conv2d_2 = nn.Conv2d(kernel_size=5, in_channels=6, out_channels=16, padding=2, bias=False)
        self.bn_2 = nn.BatchNorm2d(16)
        self.avgpool_2 = nn.AvgPool2d((2, 2), stride=2)

        self.fc_1 = nn.Linear(16 * 8 * 8, 120)   # C5
        self.fc_2 = nn.Linear(120, 84)           # F6
        self.fc_3 = nn.Linear(84, 10)            # OUTPUT

    def forward(self, x):
        x = self.avgpool_1(torch.square(self.bn_1(self.Conv2d_1(x))))
        x = self.avgpool_2(torch.square(self.bn_2(self.Conv2d_2(x))))
        x = x.view(-1, 16 * 8 * 8)
        x = torch.square(self.fc_1(x))
        x = torch.square(self.fc_2(x))
        return self.fc_3(x)


def lenet5sqfull():
    return LeNet5SqFull()
