import torch
import torch.nn as nn
import torch.nn.utils as utils


class GeneratorBlock(nn.Module):
    """Conv → BN → LeakyReLU (encoder block)"""
    def __init__(self, in_c, out_c, bn=True):
        super().__init__()
        layers = [nn.Conv2d(in_c, out_c, 4, stride=2, padding=1, bias=not bn)]
        if bn:
            layers.append(nn.BatchNorm2d(out_c))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    """ConvTranspose → BN → ReLU (decoder block)"""
    def __init__(self, in_c, out_c, dropout=False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_c, out_c, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Generator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        nf = cfg.ngf
        ic = cfg.in_channels    # 9

        # Encoder
        self.e1 = GeneratorBlock(ic,   nf,    bn=False)
        self.e2 = GeneratorBlock(nf,   nf*2)
        self.e3 = GeneratorBlock(nf*2, nf*4)
        self.e4 = GeneratorBlock(nf*4, nf*8)
        self.e5 = GeneratorBlock(nf*8, nf*8)
        self.e6 = GeneratorBlock(nf*8, nf*8)
        self.e7 = GeneratorBlock(nf*8, nf*8)

        # Decoder
        self.d1 = DecoderBlock(nf*8,        nf*8, dropout=True)
        self.d2 = DecoderBlock(nf*8 + nf*8, nf*8, dropout=True)
        self.d3 = DecoderBlock(nf*8 + nf*8, nf*8, dropout=True)
        self.d4 = DecoderBlock(nf*8 + nf*8, nf*4)
        self.d5 = DecoderBlock(nf*4 + nf*4, nf*2)
        self.d6 = DecoderBlock(nf*2 + nf*2, nf)

        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(nf + nf, cfg.out_channels, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, person, cloth, dense_pose):
        x = torch.cat([person, cloth, dense_pose], dim=1)

        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        e6 = self.e6(e5)
        e7 = self.e7(e6)

        d1 = self.d1(e7)
        d2 = self.d2(torch.cat([d1, e6], dim=1))
        d3 = self.d3(torch.cat([d2, e5], dim=1))
        d4 = self.d4(torch.cat([d3, e4], dim=1))
        d5 = self.d5(torch.cat([d4, e3], dim=1))
        d6 = self.d6(torch.cat([d5, e2], dim=1))

        return self.final(torch.cat([d6, e1], dim=1))


class Discriminator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        nf = cfg.ndf
        ic = cfg.in_channels + cfg.out_channels   # 9 + 3 = 12

        dropout_p = getattr(cfg, "dropout", 0.3)

        self.net = nn.Sequential(
            utils.spectral_norm(nn.Conv2d(ic,    nf,   4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            utils.spectral_norm(nn.Conv2d(nf,    nf*2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_p),

            utils.spectral_norm(nn.Conv2d(nf*2,  nf*4, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_p),

            utils.spectral_norm(nn.Conv2d(nf*4,  nf*8, 4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_p),

            utils.spectral_norm(nn.Conv2d(nf*8,  1,    4, stride=1, padding=1)),
        )

    def forward(self, person, cloth, dense_pose, image):
        x = torch.cat([person, cloth, dense_pose, image], dim=1)
        return self.net(x)


def weights_init(m):
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
