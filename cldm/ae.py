import os

import einops
import torch
import torch.nn as nn
from torch.nn import functional as thf
import pytorch_lightning as pl
from contextlib import contextmanager
from ldm.util import instantiate_from_config
from ldm.modules.ema import LitEma
from ldm.modules.distributions.distributions import (
    DiagonalGaussianDistribution,
)
from ldm.modules.diffusionmodules.model import Encoder
from kornia import color
from tools.secret_generator import (
    post_process,
    generate_random_char_tensor,
)


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self


class View(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        return x.view(*self.shape)


class SecretEncoder3(nn.Module):
    def __init__(self, ddconfig, embed_dim) -> None:
        super().__init__()
        self.encoder = Encoder(**ddconfig)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        return h

    def forward(self, x, c):
        # x: [B, C, H, W], c: [B, secret_len]
        c = self.encode(c)
        return c, None

    def copy_encoder_weight(self, ae_model):
        # misses, ignores = self.load_state_dict(ae_state_dict, strict=False)
        self.encoder.load_state_dict(ae_model.encoder.state_dict())
        self.quant_conv.load_state_dict(ae_model.quant_conv.state_dict())


class RepeatSecret(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x, c):
        # x: [B, 1, H, W]
        c = c.repeat(1, 3, 1, 1)
        return c, None


class VectorControlAE(pl.LightningModule):
    def __init__(
        self,
        first_stage_key,
        first_stage_config,
        control_key,
        control_config,
        decoder_config,
        loss_config,
        noise_config="__none__",
        use_ema=False,
        secret_warmup=False,
        scale_factor=1.0,
        ckpt_path="__none__",
    ):
        super().__init__()
        self.scale_factor = scale_factor
        self.control_key = control_key
        self.first_stage_key = first_stage_key
        self.ae = instantiate_from_config(first_stage_config)
        self.control = instantiate_from_config(control_config)
        self.decoder = instantiate_from_config(decoder_config)
        if noise_config != "__none__":
            print("Using noise")
            self.noise = instantiate_from_config(noise_config)
        # freeze first stage
        self.ae.eval()
        self.ae.train = disabled_train
        for p in self.ae.parameters():
            p.requires_grad = False
        self.loss_layer = instantiate_from_config(loss_config)
        # early training phase
        # self.fixed_input = True
        self.fixed_x = None
        self.fixed_img = None
        self.fixed_input_recon = None
        self.register_buffer("fixed_input", torch.tensor(True))
        # secret warmup
        self.secret_warmup = secret_warmup
        self.secret_baselen = 2

        self.use_ema = use_ema
        if self.use_ema:
            print("Using EMA")
            self.control_ema = LitEma(self.control)
            self.decoder_ema = LitEma(self.decoder)
            print(
                f"Keeping EMAs of {len(list(self.control_ema.buffers()) + list(self.decoder_ema.buffers()))}."
            )
        if ckpt_path != "__none__":
            self.init_from_ckpt(ckpt_path, ignore_keys=[])

    def get_warmup_secret(self, old_secret):
        # old_secret: [B, secret_len]
        # new_secret: [B, secret_len]
        if self.secret_warmup:
            bsz = old_secret.shape[0]
            nrepeats = self.secret_len // self.secret_baselen
            new_secret = (
                torch.zeros((bsz, self.secret_baselen), dtype=torch.float)
                .random_(0, 2)
                .repeat_interleave(nrepeats, dim=1)
            )
            return new_secret.to(old_secret.device)
        else:
            return old_secret

    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.control_ema.store(self.control.parameters())
            self.decoder_ema.store(self.decoder.parameters())
            self.control_ema.copy_to(self.control)
            self.decoder_ema.copy_to(self.decoder)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.control_ema.restore(self.control.parameters())
                self.decoder_ema.restore(self.decoder.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.control_ema(self.control)
            self.decoder_ema(self.decoder)

    def compute_loss(self, pred, target):
        # return thf.mse_loss(pred, target, reduction="none").mean(dim=(1, 2, 3))
        lpips_loss = self.lpips_loss(pred, target).mean(dim=[1, 2, 3])
        pred_yuv = color.rgb_to_yuv((pred + 1) / 2)
        target_yuv = color.rgb_to_yuv((target + 1) / 2)
        yuv_loss = torch.mean((pred_yuv - target_yuv) ** 2, dim=[2, 3])
        yuv_loss = 1.5 * torch.mm(yuv_loss, self.yuv_scales).squeeze(1)
        return lpips_loss + yuv_loss

    def forward(self, x, image, c):
        if self.control.__class__.__name__ == "SecretEncoder6":
            eps, posterior = self.control(x, c)
        else:
            eps, posterior = self.control(image, c)
        return x + eps, posterior

    @torch.no_grad()
    def get_input(self, batch, return_first_stage=False, bs=None):
        image = batch[self.first_stage_key]
        # control = batch[self.control_key]

        control = []
        for b in range(image.shape[0]):
            new_vec, new_str = generate_random_char_tensor()
            try:
                assert post_process(new_vec.unsqueeze(0))[1][0] == new_str
            except AssertionError:
                print(post_process(new_vec.unsqueeze(0))[1])
                print(new_str)
                exit(1)
            control.append(new_vec)
        control = torch.stack(control).cuda()
        if bs is not None:
            image = image[:bs]
            control = control[:bs]
        else:
            bs = image.shape[0]
        image = einops.rearrange(image, "b h w c -> b c h w").contiguous()
        # control[0] = einops.rearrange(control[0], "b h w c -> b c h w").contiguous()
        x = self.encode_first_stage(image).detach()
        image_rec = self.decode_first_stage(x).detach()
        if self.fixed_input:
            if self.fixed_x is None:  # first iteration
                print("[TRAINING] Warmup - using fixed input image for now!")
                self.fixed_x = x.detach().clone()[:bs]
                self.fixed_img = image.detach().clone()[:bs]
                self.fixed_input_recon = image_rec.detach().clone()[:bs]
            x, image, image_rec = self.fixed_x, self.fixed_img, self.fixed_input_recon
        out = [x, control]
        if return_first_stage:
            out.extend([image, image_rec])
        return out

    def decode_first_stage(self, z):
        z = 1.0 / self.scale_factor * z
        image_rec = self.ae.decode(z)
        return image_rec

    def encode_first_stage(self, image):
        encoder_posterior = self.ae.encode(image)
        if isinstance(encoder_posterior, DiagonalGaussianDistribution):
            z = encoder_posterior.sample()
        elif isinstance(encoder_posterior, torch.Tensor):
            z = encoder_posterior
        else:
            raise NotImplementedError(
                f"encoder_posterior of type '{type(encoder_posterior)}' not yet implemented"
            )
        return self.scale_factor * z

    def shared_step(self, batch):
        x, c, img, _ = self.get_input(batch, return_first_stage=True)
        # import pdb; pdb.set_trace()
        # print(c[0].shape)
        x, posterior = self(x, img, c)
        image_rec = self.decode_first_stage(x)
        # resize
        if img.shape[-1] > 256:
            img = thf.interpolate(
                img, size=(256, 256), mode="bilinear", align_corners=False
            ).detach()
            image_rec = thf.interpolate(
                image_rec, size=(256, 256), mode="bilinear", align_corners=False
            )
        if hasattr(self, "noise") and self.noise.is_activated():
            image_rec_noised = self.noise(image_rec, self.global_step, p=0.9)
        else:
            image_rec_noised = image_rec
        pred = self.decoder(image_rec_noised)
        pred, pred_chars = post_process(pred)
        loss, loss_dict = self.loss_layer(img, image_rec, self.global_step, c, pred)
        loss_value = loss_dict["secret_loss"].item()

        if loss_value < 1.0 and not self.fixed_input:
            self.loss_layer.activate_ramp(self.global_step)

        # if loss_value < 0.5 and not self.fixed_input:
        #     if hasattr(self, 'noise') and (not self.noise.is_activated()):
        #         self.noise.activate(self.global_step)

        if loss_value < 1.2 and self.fixed_input:
            print(
                f"[TRAINING] Low loss ({loss_value}) achieved, switch to full image dataset training."
            )
            self.fixed_input = ~self.fixed_input

        return loss, loss_dict

    def training_step(self, batch, batch_idx):
        loss, loss_dict = self.shared_step(batch)
        loss_dict = {f"train/{key}": val for key, val in loss_dict.items()}
        self.log_dict(
            loss_dict, prog_bar=True, logger=True, on_step=True, on_epoch=True
        )
        self.log(
            "global_step",
            self.global_step,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=False,
        )
        # if self.use_scheduler:
        #     lr = self.optimizers().param_groups[0]['lr']
        #     self.log('lr_abs', lr, prog_bar=True, logger=True, on_step=True, on_epoch=False)
        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        _, loss_dict_no_ema = self.shared_step(batch)
        loss_dict_no_ema = {
            f"val/{key}": val
            for key, val in loss_dict_no_ema.items()
            if key != "img_lw"
        }
        with self.ema_scope():
            _, loss_dict_ema = self.shared_step(batch)
            loss_dict_ema = {
                "val/" + key + "_ema": loss_dict_ema[key] for key in loss_dict_ema
            }
        self.log_dict(
            loss_dict_no_ema, prog_bar=False, logger=True, on_step=False, on_epoch=True
        )
        self.log_dict(
            loss_dict_ema, prog_bar=False, logger=True, on_step=False, on_epoch=True
        )

    @torch.no_grad()
    def log_images(self, batch, fixed_input=False, **kwargs):
        log = dict()
        x, c, img, img_recon = self.get_input(batch, return_first_stage=True)
        if fixed_input and self.fixed_img is not None:
            x, img, img_recon = self.fixed_x, self.fixed_img, self.fixed_input_recon
        x, _ = self(x, img, c)
        image_out = self.decode_first_stage(x)
        pred = self.decoder(image_out)
        pred, pred_chars = post_process(pred)
        _, secret_recon = post_process(c)
        if hasattr(self, "noise") and self.noise.is_activated():
            img_noise = self.noise(image_out, self.global_step, p=1.0)
            log["noised"] = img_noise
        log["input"] = img
        log["output"] = image_out
        log["recon"] = img_recon
        path = self.logger.save_dir + "/image_log/train/"
        if not os.path.exists(path):
            os.makedirs(path)
        # 将汉字以UTF-8格式保存到txt文件中
        with open(
            os.path.join(path, f"pred_chars_{self.global_step}.txt"),
            "w",
            encoding="utf-8",
        ) as f:
            for string in pred_chars:
                f.write(string + "\n")
        with open(
            os.path.join(path, f"secret_recon_{self.global_step}.txt"),
            "w",
            encoding="utf-8",
        ) as f:
            for string in secret_recon:
                f.write(string + "\n")
        return log

    def configure_optimizers(self):
        lr = self.learning_rate
        params = list(self.control.parameters()) + list(self.decoder.parameters())
        optimizer = torch.optim.AdamW(params, lr=lr)
        return optimizer
