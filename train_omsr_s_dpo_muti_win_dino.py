#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import os
# 核心：设置NCCL通信超时为300秒（默认30秒）
# os.environ["NCCL_TIMEOUT"] = "300"
# 启用阻塞等待，确保所有进程同步（避免异步通信丢失）
os.environ["NCCL_BLOCKING_WAIT"] = "1"
# 禁用NCCL的P2P模式（部分GPU集群P2P会导致通信卡住）
os.environ["NCCL_P2P_DISABLE"] = "1"
# 打印NCCL调试信息（可选，便于定位问题）
os.environ["NCCL_DEBUG"] = "INFO"
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"
from PIL import Image
from torchvision import transforms
import sys
import argparse
import logging
import math
import os
from pathlib import Path
from omegaconf import OmegaConf
import torch
import transformers
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import (
 ProjectConfiguration,
 set_seed,
)
from tqdm.auto import tqdm
from torchvision.utils import save_image
import diffusers
from transformers import AutoTokenizer, CLIPTextModel
from diffusers import (
 AutoencoderKL, DDPMScheduler, UNet2DConditionModel
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
 free_memory,
)
from diffusers.utils.torch_utils import is_compiled_module
import torch.nn.functional as F
import warnings
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from RealESRGAN.rrdbnet_arch import RRDBNet
from dataset.DPO_dataset import DPODataset
from utils.DPOLoss import DPOLoss_dino,DPOLoss_dino1
from diffusers.utils.import_utils import is_xformers_available
from peft import LoraConfig, PeftModel
import copy
import random


#
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# seed setting
import numpy as np
def seed_worker(worker_id):
 worker_seed = torch.initial_seed() % 2**32
 np.random.seed(worker_seed)
 random.seed(worker_seed)

def set_worker_seed(seed, rank=0):
 fixed_seed = seed + rank
 torch.manual_seed(fixed_seed)
 torch.cuda.manual_seed(fixed_seed)
 torch.cuda.manual_seed_all(fixed_seed)
 np.random.seed(fixed_seed)
 random.seed(fixed_seed)

# ---------- 新增：导入 wandb ----------
try:
 import wandb
 WANDB_AVAILABLE = True
except ImportError:
 WANDB_AVAILABLE = False
 print("Warning: wandb not installed. Please install with `pip install wandb` to use logging.")
# -------------------------------------

warnings.filterwarnings("ignore")

logger = get_logger(__name__)

class SimpleSafeEMA:
 """仅main process维护EMA，避免分布式同步问题"""
 def __init__(self, model, decay=0.999, accelerator=None):
 self.model = model
 self.decay = decay
 self.accelerator = accelerator
 self.shadow = {}
 self.backup = {}
 self.num_updates = 0

 # 只在main process初始化EMA
 if accelerator is None or accelerator.is_main_process:
 self.register()

 def register(self):
 for name, param in self.model.named_parameters():
 if param.requires_grad:
 self.shadow[name] = param.data.clone().cpu() # 存CPU节省显存

 def update(self):
 """所有rank执行，但只在main process更新EMA"""
 self.num_updates += 1

 if self.accelerator is None or self.accelerator.is_main_process:
 with torch.no_grad():
 for name, param in self.model.named_parameters():
 if param.requires_grad and name in self.shadow:
 # 从GPU取回CPU更新
 param_cpu = param.data.cpu()
 self.shadow[name].mul_(self.decay).add_(
 param_cpu, alpha=1 - self.decay
 )

 def apply_shadow(self):
 """只在main process应用，其他rank保持不变"""
 if self.accelerator is None or self.accelerator.is_main_process:
 self.backup = {}
 for name, param in self.model.named_parameters():
 if param.requires_grad and name in self.shadow:
 self.backup[name] = param.data.clone()
 param.data.copy_(self.shadow[name].to(param.device))

 # 关键：同步确保所有rank一致


 def restore(self):
 """恢复参数"""
 if self.accelerator is None or self.accelerator.is_main_process:
 for name, param in self.model.named_parameters():
 if param.requires_grad and name in self.backup:
 param.data.copy_(self.backup[name])
 self.backup.clear()
def call_with_temp_seed(func, *args, temp_seed=42, **kwargs):

 cpu_rng_state = torch.random.get_rng_state()
 cuda_rng_state = None
 if torch.cuda.is_available():
 cuda_rng_state = torch.cuda.random.get_rng_state_all()


 torch.manual_seed(temp_seed)
 if torch.cuda.is_available():
 torch.cuda.manual_seed(temp_seed)
 torch.cuda.manual_seed_all(temp_seed)

 result = func(*args, **kwargs)


 torch.random.set_rng_state(cpu_rng_state)
 if cuda_rng_state is not None:
 torch.cuda.random.set_rng_state_all(cuda_rng_state)

 return result
class EMA:
 """指数移动平均（Exponential Moving Average）"""
 def __init__(self, model, decay=0.999, use_num_updates=False):
 self.model = model
 self.decay = decay
 self.use_num_updates = use_num_updates
 self.num_updates = 0
 self.shadow = {}
 self.backup = {}
 self.register()

 def register(self):
 """初始化影子参数（深拷贝当前可训练参数）"""
 for name, param in self.model.named_parameters():
 if param.requires_grad:
 self.shadow[name] = param.data.clone()

 def update(self):
 """更新影子参数：shadow = decay * shadow + (1 - decay) * param"""
 if self.use_num_updates:
 decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
 else:
 decay = self.decay
 self.num_updates += 1
 with torch.no_grad():
 for name, param in self.model.named_parameters():
 if param.requires_grad:
 new_shadow = decay * self.shadow[name] + (1 - decay) * param.data
 self.shadow[name] = new_shadow.clone()

 def apply_shadow(self):
 """将模型参数替换为影子参数（用于推理或验证）"""
 self.backup.clear()
 for name, param in self.model.named_parameters():
 if param.requires_grad:
 self.backup[name] = param.data.clone()
 param.data = self.shadow[name]


 def restore(self):
 """恢复模型参数为备份值（apply_shadow 的反操作）"""
 for name, param in self.model.named_parameters():
 if param.requires_grad:
 param.data = self.backup[name]
 self.backup = {}

 def state_dict(self):
 """返回 EMA 状态（影子参数和更新次数）"""
 return {
 'num_updates': self.num_updates,
 'shadow': {k: v.cpu() for k, v in self.shadow.items()} # 保存到 CPU 方便存储
 }

 def load_state_dict(self, state_dict):
 """加载 EMA 状态"""
 self.num_updates = state_dict['num_updates']
 self.shadow = {k: v.to(self.model.device) for k, v in state_dict['shadow'].items()}
def encode_images(pixels: torch.Tensor, vae: torch.nn.Module):
 pixel_latents = vae.encode(pixels.to(vae.dtype)).latent_dist.sample()
 pixel_latents = pixel_latents* vae.config.scaling_factor
 return pixel_latents

def set_vae_encoder_lora(vae_encoder, rank):
 target_modules = [
 "conv1",
 "conv2",
 "conv_in",
 "conv_shortcut",
 "conv",
 "conv_out",
 "to_k",
 "to_q",
 "to_v",
 "to_out.0",
 ]

 vae_encoder_lora_config = LoraConfig(
 r=rank,
 lora_alpha=rank,
 target_modules=target_modules,
 init_lora_weights="gaussian",
 )
 vae_encoder = PeftModel(
 model=vae_encoder,
 peft_config=vae_encoder_lora_config,
 adapter_name="vae_encoder_lora_adapter",
 )
 vae_encoder.print_trainable_parameters()
 return vae_encoder

def set_unet_lora(unet, rank):
 target_modules = [
 "conv1",
 "conv2",
 "conv_in",
 "conv_shortcut",
 "conv",
 "conv_out",
 "to_k",
 "to_q",
 "to_v",
 "to_out.0",
 ]

 # now we will add new LoRA weights to the attention layers
 unet_lora_config = LoraConfig(
 r=rank,
 lora_alpha=rank,
 target_modules=target_modules,
 init_lora_weights="gaussian",
 )
 unet = PeftModel(
 model=unet,
 peft_config=unet_lora_config,
 adapter_name="unet_lora_adapter",
 )
 unet.print_trainable_parameters()
 return unet

def parse_args():
 parser = argparse.ArgumentParser(description="Simple example of a training script.")
 parser.add_argument(
 "--config",
 type=str,
 default="./configs/omgsr_s_512.yml",
 help="path to config",
 )
 args = parser.parse_args()

 return args.config

import torch.nn.functional as F

# def process_by_dinov2(x):

# if x.dim() == 3:
# x = x.unsqueeze(0) # [C, H, W] -> [1, C, H, W]
# x_resized = F.interpolate(x, size=(518, 518), mode='bilinear', align_corners=False)

# x_scaled = (x_resized + 1) / 2.0

# mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
# std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)

# x_normalized = (x_scaled - mean) / std

# return x_normalized

def process_by_dinov2(x):
 device = x.device
 if x.dim() == 3:
 x = x.unsqueeze(0)

 x_cpu = x.cpu().contiguous()
 x_resized_cpu = F.interpolate(
 x_cpu,
 size=(518, 518),
 mode='bilinear',
 align_corners=False,
 antialias=False
 )

 x_resized = x_resized_cpu.to(device)

 x_scaled = (x_resized + 1) / 2.0
 mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
 std = torch.tensor([0.229, 0.224, 0.224], device=device).view(1, 3, 1, 1)
 x_normalized = (x_scaled - mean) / std
 return x_normalized
def main():
 args = OmegaConf.load(parse_args())
 logging_dir = Path(args.output_dir, args.logging_dir)

 accelerator_project_config = ProjectConfiguration(
 project_dir=args.output_dir, logging_dir=logging_dir
 )
 accelerator = Accelerator(
 gradient_accumulation_steps=args.gradient_accumulation_steps,
 mixed_precision=args.mixed_precision,
 project_config=accelerator_project_config,
 )
 logger.info(f"Using mixed_precision: {args.mixed_precision}")

 # Disable AMP for MPS.
 if torch.backends.mps.is_available():
 accelerator.native_amp = False

 # Make one log on every process with the configuration for debugging.
 logging.basicConfig(
 format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
 datefmt="%m/%d/%Y %H:%M:%S",
 level=logging.INFO,
 )
 logger.info(accelerator.state, main_process_only=False)
 if accelerator.is_local_main_process:
 transformers.utils.logging.set_verbosity_warning()
 diffusers.utils.logging.set_verbosity_info()
 else:
 transformers.utils.logging.set_verbosity_error()
 diffusers.utils.logging.set_verbosity_error()

 # If passed along, set the training seed now.
 # if args.seed is not None:
 set_seed(args.seed)

 # Handle the repository creation
 if accelerator.is_main_process:
 if args.output_dir is not None:
 os.makedirs(args.output_dir, exist_ok=True)
 OmegaConf.save(args, os.path.join(args.output_dir, "cfg.yml"))

 # ---------- 新增：初始化 wandb（仅主进程） ----------
 if accelerator.is_main_process and WANDB_AVAILABLE:
 # 从配置中读取 wandb 参数，如果没有则使用默认值或跳过
 wandb_project = getattr(args, 'wandb_project', 'OMGSR')
 wandb_run_name = getattr(args, 'wandb_run_name', None)
 wandb_enabled = getattr(args, 'wandb_enabled', True)
 if wandb_enabled:
 wandb.init(
 project=wandb_project,
 name=wandb_run_name,
 config=OmegaConf.to_container(args, resolve=True),
 dir=args.output_dir # 日志保存在输出目录下
 )
 logger.info(f"wandb initialized: project={wandb_project}, run={wandb_run_name}")
 # ------------------------------------------------

 if not args.fixed_prompt_path:
 logger.info(f"Current prompt: {args.fixed_prompt}")
 tokenizer = AutoTokenizer.from_pretrained(args.sd_path, subfolder="tokenizer")
 text_encoder = CLIPTextModel.from_pretrained(args.sd_path, subfolder="text_encoder").to(accelerator.device)
 text_encoder.requires_grad_(False)
 text_encoder.eval()

 def encode_prompt(prompt_batch):
 """Encode text prompts into embeddings."""
 with torch.no_grad():
 prompt_embeds = [
 text_encoder(
 tokenizer(
 caption,
 max_length=tokenizer.model_max_length,
 padding="max_length",
 truncation=True,
 return_tensors="pt",
 ).input_ids.to(text_encoder.device)
 )[0]
 for caption in prompt_batch
 ]
 return torch.concat(prompt_embeds, dim=0)

 prompt_embeds = encode_prompt([args.fixed_prompt] * args.train_batch_size)
 del tokenizer
 del text_encoder
 free_memory()
 else:
 prompt_embeds = torch.load(args.fixed_prompt_path, map_location=accelerator.device)

 # mid-timestep
 mid_timestep = args.mid_timestep
 noise_scheduler = DDPMScheduler.from_pretrained(args.sd_path, subfolder="scheduler")
 sqrt_alphas_cumprod_t = math.sqrt(
 noise_scheduler.alphas_cumprod[mid_timestep]
 )
 sqrt_one_minus_alphas_cumprod_t = math.sqrt(
 1 - noise_scheduler.alphas_cumprod[mid_timestep]
 )
 sqrt_alphas_cumprod_t_100 = math.sqrt(
 noise_scheduler.alphas_cumprod[100]
 )
 sqrt_one_minus_alphas_cumprod_t_100 = math.sqrt(
 1 - noise_scheduler.alphas_cumprod[100]
 )
 sqrt_alphas_cumprod_t_1 = math.sqrt(
 noise_scheduler.alphas_cumprod[101]
 )
 sqrt_one_minus_alphas_cumprod_t_1 = math.sqrt(
 1 - noise_scheduler.alphas_cumprod[101]
 )
 # for one step denoise
 alpha_t = noise_scheduler.alphas[101] # α_t
 alpha_cumprod_t = noise_scheduler.alphas_cumprod[101] # ᾱ_t

 sqrt_alpha_t = math.sqrt(alpha_t) # √α_t
 coeff = (1 - alpha_t) / math.sqrt(1 - alpha_cumprod_t) # (1-α_t) / √(1-ᾱ_t)
 logger.info(f"Current {args.model} mid-timestep = {mid_timestep}")
 # fixed vae
 fixed_vae = AutoencoderKL.from_pretrained(args.sd_path, subfolder="vae")
 fixed_vae.requires_grad_(False)
 fixed_vae.eval()

 # lora_vae
 lora_vae = copy.deepcopy(fixed_vae)
 lora_vae.requires_grad_(False)
 del lora_vae.decoder
 free_memory()
 # lora_vae.encoder = set_vae_encoder_lora(lora_vae.encoder, args.vae_lora_rank)
 lora_vae.encoder = PeftModel.from_pretrained(
 lora_vae.encoder, '/home/ryfeng/OMGSR/adapters/omgsr-s-512-adapter/vae_encoder_lora_adapter',
 is_trainable=True)
 # fixed_vae.encoder = PeftModel.from_pretrained(
 # fixed_vae.encoder, '/home/ryfeng/OMGSR/adapters/omgsr-s-512-adapter/vae_encoder_lora_adapter',
 # is_trainable=False)
 lora_vae.train()

 # unet
 unet = UNet2DConditionModel.from_pretrained(args.sd_path, subfolder="unet")
 unet.requires_grad_(False)
 # unet = set_unet_lora(unet, args.unet_lora_rank)
 unet = PeftModel.from_pretrained(
 unet, "/home/ryfeng/OMGSR/adapters/omgsr-s-512-adapter/unet_lora_adapter",
 is_trainable=True
 )
 unet.train()
 fixed_unet = UNet2DConditionModel.from_pretrained(args.sd_path, subfolder="unet")
 fixed_unet.requires_grad_(False)
 # unet = set_unet_lora(unet, args.unet_lora_rank)
 # fixed_unet = PeftModel.from_pretrained(
 # fixed_unet, "/home/ryfeng/OMGSR/adapters/omgsr-s-512-adapter/unet_lora_adapter",
 # is_trainable=False
 # )
 fixed_unet.eval()
 if args.dino_type == 'dinov2' and args.reg:
 dino = torch.hub.load('/home/ryfeng/OMGSR/dino_cache/facebookresearch_dinov2_main', 'dinov2_vitb14_reg', source = 'local')
 dino.requires_grad_(False)
 dino.eval()
 print('=================================================')
 print('use dinov2 reg as the feature extrator')
 print('=================================================')
 elif args.dino_type == 'dinov2' and not arg.reg:
 dino = torch.hub.load('/home/ryfeng/.cache/torch/hub/facebookresearch_dinov2_main', 'dinov2_vitb14', source = 'local')
 dino.requires_grad_(False)
 dino.eval()
 print('=================================================')
 print('use dinov2 as the feature extrator')
 print('=================================================')
 elif args.dino_type == 'dinov3':
 from dinov3_gan.dinov3_convnext_disc import DINOv3ConvNeXt
 dino = DINOv3ConvNeXt(dinov3_convnext_size=args.dinov3_convnext_size)
 print('=================================================')
 print('use dinov3 as the feature extrator')
 print('=================================================')
 # xformers
 if args.enable_xformers_memory_efficient_attention:
 if is_xformers_available():
 unet.enable_xformers_memory_efficient_attention()
 else:
 raise ValueError(
 "xformers is not available, please install it by running `pip install xformers`"
 )

 # DINOv3-ConvNeXt DISTS Loss
 from dinov3_gan.dinov3_convnext_dists import DINOv3ConvNeXtDISTS
 net_dv3d = DINOv3ConvNeXtDISTS(dinov3_convnext_size=args.dinov3_convnext_size)

 # DINOv3-ConvNeXt
 fixed_vae.to(device=accelerator.device)
 lora_vae.to(device=accelerator.device)
 fixed_unet.to(device=accelerator.device)
 unet.to(device=accelerator.device)
 net_dv3d.to(device=accelerator.device)
 dino.to(device=accelerator.device)
 if args.gradient_checkpointing:
 lora_vae.enable_gradient_checkpointing()
 unet.enable_gradient_checkpointing()
 # DPOLoss Setting
 DPOLoss_ = DPOLoss_dino(loss_weight = args.lambda_DPO, beta1 = args.beta1, beta2 = args.beta2, fidelity = args.fidelity ,weight = args.weight, use_mask = args.use_mask,adapt_weight = args.adapt_weight)
 DPOLoss_.to(device=accelerator.device)
 def unwrap_model(model):
 model = accelerator.unwrap_model(model)
 model = model._orig_mod if is_compiled_module(model) else model
 return model

 # Enable TF32 for faster training on Ampere GPUs,
 # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
 if args.allow_tf32 and torch.cuda.is_available():
 torch.backends.cuda.matmul.allow_tf32 = True

 logger.info(
 f"Total vae_encoder training parameters: {sum([p.numel() for p in lora_vae.parameters() if p.requires_grad]) / 1000000} M"
 )
 logger.info(
 f"Total unet training parameters: {sum([p.numel() for p in unet.parameters() if p.requires_grad]) / 1000000} M"
 )
 # logger.info(
 # f"Total disc training parameters: {sum([p.numel() for p in net_disc.parameters() if p.requires_grad]) / 1000000} M"
 # )
 if args.adapt_weight:
 sr_opt = list(filter(lambda p: p.requires_grad, lora_vae.parameters())) + list(filter(lambda p: p.requires_grad, unet.parameters())) + list(DPOLoss_.parameters())
 else:
 sr_opt = list(filter(lambda p: p.requires_grad, lora_vae.parameters())) + list(filter(lambda p: p.requires_grad, unet.parameters()))
 # disc_opt = list(filter(lambda p: p.requires_grad, net_disc.parameters()))

 if args.use_8bit_adam:
 try:
 import bitsandbytes as bnb
 except ImportError:
 raise ImportError(
 "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
 )

 optimizer_class = bnb.optim.AdamW8bit
 else:
 optimizer_class = torch.optim.AdamW

 optimizer_sr = optimizer_class(
 sr_opt,
 lr=args.learning_rate,
 betas=(args.adam_beta1, args.adam_beta2),
 weight_decay=args.adam_weight_decay,
 eps=args.adam_epsilon,
 )

 # optimizer_disc = optimizer_class(
 # disc_opt,
 # lr=args.learning_rate,
 # betas=(args.adam_beta1, args.adam_beta2),
 # weight_decay=args.adam_weight_decay,
 # eps=args.adam_epsilon,
 # )

 train_dataset = DPODataset(args.dataset_txt_or_dir_paths)
 set_worker_seed(args.seed, accelerator.process_index)

 from torch.utils.data.distributed import DistributedSampler


 g = torch.Generator()
 g.manual_seed(args.seed)
 train_dataloader = torch.utils.data.DataLoader(
 train_dataset,
 batch_size=args.train_batch_size,
 shuffle=True,
 num_workers=args.dataloader_num_workers,
 worker_init_fn=seed_worker,
 generator=g,
 )

 # Scheduler and math around the number of training steps.
 overrode_max_train_steps = False
 num_update_steps_per_epoch = math.ceil(
 len(train_dataloader) / args.gradient_accumulation_steps
 )
 if args.max_train_steps is None:
 args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
 overrode_max_train_steps = True
 # from utils.MultiStepLR_With_Warmup import WarmupMultiStepLR
 # lr_scheduler_sr = WarmupMultiStepLR(optimizer_sr, args.lr_warmup_steps * accelerator.num_processes, [10000 * 4], gamma=0.1, last_epoch=-1)
 lr_scheduler_sr = get_scheduler(
 args.lr_scheduler,
 optimizer=optimizer_sr,
 num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
 num_training_steps=args.max_train_steps * accelerator.num_processes,
 num_cycles=args.lr_num_cycles,
 power=args.lr_power,
 )



 (
 lora_vae,
 unet,
 # net_disc,
 optimizer_sr,
 # optimizer_disc,
 train_dataloader,
 lr_scheduler_sr
 ) = accelerator.prepare(
 lora_vae,
 unet,
 # net_disc,
 optimizer_sr,
 # optimizer_disc,
 train_dataloader,
 lr_scheduler_sr
 )
 if accelerator.is_main_process:
 raw_unet = accelerator.unwrap_model(lora_vae)
 # 如果是编译过的模型，还需要进一步处理（你的 unwrap_model 函数已处理）
 if hasattr(raw_unet.encoder, 'peft_config'):
 print(f"vae encoder LoRA dropout: {raw_unet.encoder.peft_config['default'].lora_dropout}")
 else:
 print("Warning: unwrapped model does not have peft_config")
 if accelerator.is_main_process:
 unet_ema = EMA(unwrap_model(unet), decay=args.ema_decay)
 vae_encoder_ema = EMA(unwrap_model(lora_vae).encoder, decay=args.ema_decay)
 logger.info("EMA initialized for UNet and VAE encoder.")
 # accelerator.wait_for_everyone()
 # unet_ema = EMA(unwrap_model(unet), decay=args.ema_decay)
 # vae_encoder_ema = EMA(unwrap_model(lora_vae), decay=args.ema_decay) # lora_vae 的 encoder 部分包含可训练参数
 # We need to recalculate our total training steps as the size of the training dataloader may have changed.
 num_update_steps_per_epoch = math.ceil(
 len(train_dataloader) / args.gradient_accumulation_steps
 )
 if overrode_max_train_steps:
 args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
 # Afterwards we recalculate our number of training epochs
 args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

 # Train!
 total_batch_size = (
 args.train_batch_size
 * accelerator.num_processes
 * args.gradient_accumulation_steps
 )

 logger.info(f"***** Start training {args.model} *****")
 logger.info(f" Num examples = {len(train_dataset)}")
 logger.info(f" Num batches each epoch = {len(train_dataloader)}")
 logger.info(f" Num Epochs = {args.num_train_epochs}")
 logger.info(f" Instantaneous batch size per device = {args.train_batch_size}")
 logger.info(
 f" Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
 )
 logger.info(f" Gradient Accumulation steps = {args.gradient_accumulation_steps}")
 logger.info(f" Total optimization steps = {args.max_train_steps}")
 global_step = 0
 first_epoch = 0

 # Potentially load in the weights and states from a previous save
 if args.resume_from_checkpoint:
 if args.resume_from_checkpoint != "latest":
 path = os.path.basename(args.resume_from_checkpoint)
 else:
 # Get the mos recent checkpoint
 dirs = os.listdir(args.output_dir)
 dirs = [d for d in dirs if d.startswith("checkpoint")]
 dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
 path = dirs[-1] if len(dirs) > 0 else None

 if path is None:
 accelerator.print(
 f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
 )
 args.resume_from_checkpoint = None
 initial_global_step = 0
 else:
 # accelerator.print(f"Resuming from checkpoint {path}")
 # accelerator.load_state(os.path.join(args.output_dir, path))
 # global_step = int(path.split("-")[1])

 # initial_global_step = global_step
 # first_epoch = global_step // num_update_steps_per_epoch
 # TODO
 pass

 else:
 initial_global_step = 0

 progress_bar = tqdm(
 range(0, args.max_train_steps),
 initial=initial_global_step,
 desc="Steps",
 # Only show the progress bar once on each machine.
 disable=not accelerator.is_local_main_process,
 )

 def one_mid_timestep_pred(lq_latent):
 model_pred = unet(lq_latent, mid_timestep, encoder_hidden_states=prompt_embeds).sample
 denoised_latent = (lq_latent - sqrt_one_minus_alphas_cumprod_t * model_pred) / sqrt_alphas_cumprod_t
 pred_img = (fixed_vae.decode(denoised_latent / fixed_vae.config.scaling_factor).sample).clamp(-1, 1)
 return pred_img, denoised_latent
 for epoch in range(first_epoch, args.num_train_epochs):
 for step, batch in enumerate(train_dataloader):

 if global_step < 20: # 只记录前20个batch
 batch_indices = batch['idx'].cpu().tolist() # 假设 batch 中有 idx
 with open(f"order_rank{accelerator.process_index}_3.txt", "a") as f:
 f.write(f"Step {global_step}: {batch_indices}\n")
 with accelerator.accumulate(*[lora_vae, unet]):
 # Prepare data
 batch = {k:v.to(accelerator.device) for k,v in batch.items()}
 lq_img, hq_img = batch['lq'], batch['gt']
 # print(lq_img.shape)
 # print(hq_img.shape)
 hq_latent = encode_images(hq_img, fixed_vae)
 noise = torch.randn_like(hq_latent)
 if global_step == 0 or global_step == 20:
 torch.save(noise, f"/home/ryfeng/OMGSR/zw/debug_noise_rank{accelerator.process_index}_step{global_step}_1.pt")
 # print(unwarp(unet).peft_config['default'].lora_dropout)
 # print(unwarp(lora_vae).encoder.peft_config['default'].lora_dropout)
 pretrained_noisy_latent = sqrt_alphas_cumprod_t * hq_latent + sqrt_one_minus_alphas_cumprod_t * noise
 lq_latent = encode_images(lq_img, unwrap_model(lora_vae))

 # LRR Loss: Latent Representation Refinement Loss
 loss_LRR = F.mse_loss(pretrained_noisy_latent, lq_latent, reduction="mean") * args.lambda_LRR

 # Onestep prediction at mid-timestep
 pred_img, denoised_latent = one_mid_timestep_pred(lq_latent)

 # DINOv3-ConvNext DISTS Loss
 loss_Dv3D = net_dv3d(pred_img, hq_img) * args.lambda_Dv3D

 # L1 Loss
 loss_L1 = F.l1_loss(pred_img, hq_img, reduction="mean") * args.lambda_L1

 # DPO Loss (SDDPO)
 batch['pred'] = pred_img
 for k, img in batch.items():
 if k == 'lq' or k == 'mask' or k == 'idx':
 continue
 if args.dino_type == 'dinov3':
 img_dino = dino(img)
 elif args.dino_type == 'dinov2':
 img = process_by_dinov2(img)
 if k == 'pred':
 img_dino = dino.get_intermediate_layers(img, n=args.target_layers_to_taken, reshape=True)
 else:
 with torch.no_grad():
 img_dino = dino.get_intermediate_layers(img, n=args.target_layers_to_taken, reshape=True)
 batch[k] = img_dino

 loss_DPO = DPOLoss_(batch)
 # DPO Loss (DPO)
 # total_G_loss = loss_LRR + loss_Dv3D + loss_L1
 total_G_loss = loss_LRR + loss_Dv3D + loss_L1 + loss_DPO
 accelerator.backward(total_G_loss)
 if accelerator.sync_gradients:
 accelerator.clip_grad_norm_(sr_opt, args.max_grad_norm)

 optimizer_sr.step()
 lr_scheduler_sr.step()
 optimizer_sr.zero_grad()
 if accelerator.is_main_process:
 unet_ema.update()
 vae_encoder_ema.update()


 # Checks if the accelerator has performed an optimization step behind the scenes
 if accelerator.sync_gradients:
 if (
 accelerator.is_main_process
 and global_step % args.save_img_steps == 0
 ):
 img_path = os.path.join(args.output_dir, f"img-{global_step}.jpg")
 unet_ema.apply_shadow()
 vae_encoder_ema.apply_shadow()
 with torch.no_grad():
 pred_img, _ = one_mid_timestep_pred(lq_latent)

 unet_ema.restore()
 vae_encoder_ema.restore()
 save_imgs = (torch.stack([lq_img[0], pred_img[0], hq_img[0]], dim=0) + 1) / 2
 save_image(save_imgs.detach(), img_path)
 logger.info(f"img-{global_step}.jpg saved!")

 progress_bar.update(1)
 global_step += 1
 # # accelerator.wait_for_everyone()
 if (
 accelerator.is_main_process
 or accelerator.distributed_type == DistributedType.DEEPSPEED
 ):
 if global_step % args.checkpointing_steps == 0:
 weight_path = os.path.join(args.output_dir, f"weight-{global_step}")
 os.makedirs(weight_path, exist_ok=True)
 unet_path = os.path.join(weight_path, 'unet')
 os.makedirs(unet_path, exist_ok=True)
 vae_path = os.path.join(weight_path, 'vae')
 os.makedirs(vae_path, exist_ok=True)
 unwrap_model(unet).save_pretrained(unet_path)
 unwrap_model(lora_vae).encoder.save_pretrained(vae_path)
 # ---- 应用 EMA 影子参数，保存 EMA 权重 ----
 unet_ema.apply_shadow()
 vae_encoder_ema.apply_shadow()
 unet_path_ema = os.path.join(weight_path, 'unet_lora_adapter')
 vae_path_ema = os.path.join(weight_path, 'vae_encoder_lora_adapter')
 os.makedirs(unet_path_ema, exist_ok=True)
 os.makedirs(vae_path_ema, exist_ok=True)
 # 保存 EMA 版本的权重
 unwrap_model(unet).save_pretrained(unet_path_ema)
 unwrap_model(lora_vae).encoder.save_pretrained(vae_path_ema)

 # 恢复原始参数（继续训练必须）
 unet_ema.restore()
 vae_encoder_ema.restore()
 # accelerator.wait_for_everyone()

 logs = {
 "loss_LRR": loss_LRR.detach().item(),
 # "loss_D_fake": loss_D_fake.detach().item(),
 # "loss_D_real": loss_D_real.detach().item(),
 'loss_dpo': loss_DPO.detach().item(),
 "loss_Dv3D": loss_Dv3D.detach().item(),
 "loss_L1": loss_L1.detach().item(),
 "lr": lr_scheduler_sr.get_last_lr()[0],
 }
 progress_bar.set_postfix(**logs)
 accelerator.log(logs, step=global_step)

 # ---------- 新增：记录到 wandb ----------
 if accelerator.is_main_process and WANDB_AVAILABLE and wandb.run is not None:
 wandb.log(logs, step=global_step)
 # ----------------------------------------

 if global_step >= args.max_train_steps:
 break

 # Save the lora layers
 accelerator.wait_for_everyone()
 if accelerator.is_main_process:
 weight_path = os.path.join(args.output_dir, f"weight-{global_step}")
 os.makedirs(weight_path, exist_ok=True)
 unet_path = os.path.join(weight_path, 'unet')
 os.makedirs(unet_path, exist_ok=True)
 vae_path = os.path.join(weight_path, 'vae')
 os.makedirs(vae_path, exist_ok=True)
 unwrap_model(unet).save_pretrained(unet_path)
 unwrap_model(lora_vae).encoder.save_pretrained(vae_path)
 # ---- 应用 EMA 影子参数，保存 EMA 权重 ----
 unet_ema.apply_shadow()
 vae_encoder_ema.apply_shadow()
 unet_path_ema = os.path.join(weight_path, 'unet_ema')
 vae_path_ema = os.path.join(weight_path, 'vae_ema')
 os.makedirs(unet_path_ema, exist_ok=True)
 os.makedirs(vae_path_ema, exist_ok=True)
 # 保存 EMA 版本的权重
 unwrap_model(unet).save_pretrained(unet_path_ema)
 unwrap_model(lora_vae).encoder.save_pretrained(vae_path_ema)

 # 恢复原始参数（继续训练必须）
 unet_ema.restore()
 vae_encoder_ema.restore()

 # ---------- 新增：结束 wandb 运行 ----------
 if WANDB_AVAILABLE and wandb.run is not None:
 wandb.finish()
 # ----------------------------------------

 accelerator.end_training()


if __name__ == "__main__":
 main()
