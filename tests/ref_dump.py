#!/usr/bin/env python3
# 参考侧 dump (对照基准): 官方 modeling + 自包含量化 checkpoint, 单 prompt 整段 teacher-forced prefill
# 捕获每层后的 hidden (全部位置)、每层路由 topk、全部层 KV cache、最后位置 logits -> npz
# 机制取自量化管线的 generate_final.py (StReader / q4k·q6k 解码 / 选择性读专家 / 官方 DecoderLayer meta 加载; 该脚本已随 checkpoint 上传: HF 仓库 jtc1246/mimo_v2.6_pro_mixed_huawei_2bit_cuda_q4 的 quant_pipeline/)
# 用法 (conda env quant): python -u ref_dump.py [--text ...] [--out ref_dump.npz]
import argparse
import json
import os
import struct
import sys
import time
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoConfig, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/mnt/tmp/mimo_int2_final")  # 默认是本人本机路径 (同 MIMO_MODELS 的默认), 其它环境用 --ckpt 指定
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/mimo_v26_pro_mopd"))
ap.add_argument("--text", default="人工智能的发展历史可以追溯到 20 世纪")
ap.add_argument("--text-file", default="", help="从文件读长文本 (覆盖 --text)")
ap.add_argument("--repeat", type=int, default=1, help="文本重复次数 (拉长到 >2048 覆盖 SWA 环形回绕)")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_dump.npz"))
ap.add_argument("--force-route", default="", help="用引擎导出的路由 ids (npz: ids [T][69][8]) 代替自身 topk 选择, 隔离边界翻转")
ag = ap.parse_args()

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)

sys.path.insert(0, "/root/local_llm/glm5.3-mixed/vendor")  # 本人本机路径: glm5.3-mixed 仓库的 vendor/ (gguf-py, q4_K/q6_K 解码); 其它环境 clone https://github.com/jtc1246/glm5.3-mixed 后改成其 vendor 路径
from gguf import quants as gq
from gguf import GGMLQuantizationType

torch.set_grad_enabled(False)
dev = "cuda"
ST_DTYPE = {"U8": torch.uint8, "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}

class StReader:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY)
        hlen = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.hdr = json.loads(os.pread(self.fd, hlen, 8))
        self.hdr.pop("__metadata__", None)
        self.base = 8 + hlen
    def read(self, name):
        info = self.hdr[name]
        o0, o1 = info["data_offsets"]
        buf = os.pread(self.fd, o1 - o0, self.base + o0)
        return torch.frombuffer(bytearray(buf), dtype=ST_DTYPE[info["dtype"]]).reshape(info["shape"])
    def read_many(self, names, threads=16):
        with ThreadPoolExecutor(threads) as ex:
            return dict(zip(names, ex.map(self.read, names)))

def q4k_to_bf16(enc):
    deq = gq.dequantize(enc.numpy(), GGMLQuantizationType.Q4_K)
    return torch.from_numpy(np.ascontiguousarray(deq)).to(torch.bfloat16).to(dev)

def q6k_to_bf16(enc):
    deq = gq.dequantize(enc.numpy(), GGMLQuantizationType.Q6_K)
    return torch.from_numpy(np.ascontiguousarray(deq)).to(torch.bfloat16).to(dev)

def dequant_expert(u2, s, b):
    u2, s, b = u2.to(dev), s.to(dev), b.to(dev)
    n = u2.shape[0]
    u = torch.stack([(u2 >> (2 * j)) & 3 for j in range(4)], dim=-1).reshape(n, -1).float()  # [n,k] 低位在前
    k = u.shape[1]
    s32 = s.float().repeat_interleave(4, -1)  # [n,k/32]
    w = u.reshape(n, k // 32, 32) * s32.unsqueeze(-1) + b.float().unsqueeze(-1)
    return w.to(torch.bfloat16).reshape(n, k)

cfg = AutoConfig.from_pretrained(ag.repo, trust_remote_code=True)
cfg._attn_implementation = "eager"
cfg.layer_types = ["sliding_attention" if cfg.hybrid_layer_pattern[i] == 1 else "full_attention" for i in range(cfg.num_hidden_layers)]
DecoderLayer = get_class_from_dynamic_module("modeling_mimo_v2.MiMoV2DecoderLayer", ag.repo)
Rotary = get_class_from_dynamic_module("modeling_mimo_v2.MiMoV2RotaryEmbedding", ag.repo)
tok = AutoTokenizer.from_pretrained(ag.repo, trust_remote_code=True)
L = cfg.num_hidden_layers

t0 = time.time()
shared = StReader(f"{ag.ckpt}/shared.safetensors")
emb_w = q4k_to_bf16(shared.read("embed_tokens.q4k"))
head_w = q6k_to_bf16(shared.read("lm_head.q6k"))
norm_w = shared.read("model.norm.weight").to(dev)
log(f"✅ embed/lm_head/norm 就绪 ({time.time() - t0:.0f}s)")
t0 = time.time()
readers, layers, meta_params = [], [], []
for li in range(L):
    r = StReader(f"{ag.ckpt}/layer_{li:02d}.safetensors")
    readers.append(r)
    with torch.device("meta"):
        layer = DecoderLayer(cfg, li, attention_projection_layout=cfg.attention_projection_layout)
    sd = {}
    for nm in r.hdr:
        if nm.startswith("experts."):
            continue
        if nm.endswith(".q4k"):
            sd[nm.replace(".q4k", ".weight")] = q4k_to_bf16(r.read(nm))
        else:
            sd[nm] = r.read(nm).to(dev)
    missing, unexpected = layer.load_state_dict(sd, assign=True, strict=False)
    assert not unexpected and all(".experts." in m for m in missing), (missing, unexpected)
    layer.eval()
    layers.append(layer)
    if li == 1:
        meta_params = {m: layer.get_submodule(f"mlp.experts.0.{m}").weight for m in ("gate_proj", "up_proj", "down_proj")}
log(f"✅ 70 层常驻 ({time.time() - t0:.0f}s), 显存 {torch.cuda.memory_allocated() / 2**30:.1f}GiB")
rot_full = Rotary(config=cfg, is_swa=False).to(dev)
rot_swa = Rotary(config=cfg, is_swa=True).to(dev)

def load_experts(li, eids):
    r = readers[li]
    eids = list(range(cfg.n_routed_experts)) if eids is None else sorted(eids)
    names = [f"experts.{e}.{m}.{p}" for e in eids for m in ("gate_proj", "up_proj", "down_proj") for p in ("u2", "s", "b")]
    raw = r.read_many(names)
    for e in eids:
        for m in ("gate_proj", "up_proj", "down_proj"):
            w = dequant_expert(raw[f"experts.{e}.{m}.u2"], raw[f"experts.{e}.{m}.s"], raw[f"experts.{e}.{m}.b"])
            layers[li].get_submodule(f"mlp.experts.{e}.{m}")._parameters["weight"] = torch.nn.Parameter(w, requires_grad=False)

def unload_experts(li, eids):
    eids = list(range(cfg.n_routed_experts)) if eids is None else eids
    for e in eids:
        for m in ("gate_proj", "up_proj", "down_proj"):
            layers[li].get_submodule(f"mlp.experts.{e}.{m}")._parameters["weight"] = meta_params[m]

if ag.text_file:
    ag.text = open(ag.text_file).read()
ag.text = ag.text * ag.repeat
force_ids = None
if ag.force_route:
    force_ids = np.load(ag.force_route)["ids"]  # [T][69][8]
    log(f"ℹ️ 强制路由: {ag.force_route}")
ids = tok(ag.text, add_special_tokens=False)["input_ids"]
T = len(ids)
log(f"ℹ️ 文本 {ag.text!r} -> {T} tokens: {ids}")
ids_t = torch.tensor(ids).unsqueeze(0)
cache = DynamicCache(config=cfg)
h = torch.nn.functional.embedding(ids_t.to(dev), emb_w)
pos_t = torch.arange(0, T, device=dev).unsqueeze(0)
mk = dict(config=cfg, inputs_embeds=h, attention_mask=None, past_key_values=cache, position_ids=pos_t)
masks = {"full": create_causal_mask(**mk), "swa": create_sliding_window_causal_mask(**mk)}
rf, rs = rot_full(h, pos_t), rot_swa(h, pos_t)
resid = np.zeros((L + 1, T, cfg.hidden_size), dtype=np.float32)
resid[0] = h[0].float().cpu().numpy()
topk_ids = np.zeros((L, T, 8), dtype=np.int32)  # 层 0 dense 行全 0
topk_w = np.zeros((L, T, 8), dtype=np.float32)
attn_all = np.zeros((L, T, cfg.hidden_size), dtype=np.float32)
mlp_all = np.zeros((L, T, cfg.hidden_size), dtype=np.float32)
t0 = time.time()
for li in range(L):
    layer, is_swa = layers[li], cfg.hybrid_layer_pattern[li] == 1
    kw = dict(attention_mask=masks["swa" if is_swa else "full"], position_embeddings=rs if is_swa else rf,
              position_ids=pos_t, past_key_values=cache, use_cache=True, cache_position=pos_t[0])
    if cfg.moe_layer_freq[li] == 0:
        residual = h
        h1 = layer.input_layernorm(h)
        attn_out, _ = layer.self_attn(hidden_states=h1, **kw)
        attn_all[li] = attn_out[0].float().cpu().numpy()
        h = residual + attn_out
        h2 = layer.post_attention_layernorm(h)
        mo = layer.mlp(h2)
        mlp_all[li] = mo[0].float().cpu().numpy()
        h = h + mo
    else:
        residual = h
        h1 = layer.input_layernorm(h)
        attn_out, _ = layer.self_attn(hidden_states=h1, **kw)
        attn_all[li] = attn_out[0].float().cpu().numpy()
        h = residual + attn_out
        h2 = layer.post_attention_layernorm(h)
        if force_ids is None:
            ti, tw = layer.mlp.gate(h2)
        else:  # 选择用引擎 ids, 权重按官方公式从自身 scores gather + 归一化
            g = layer.mlp.gate
            logits_g = torch.nn.functional.linear(h2.view(-1, cfg.hidden_size).float(), g.weight.float())
            scores = logits_g.sigmoid()
            ti = torch.from_numpy(force_ids[:, li - 1, :].astype(np.int64)).to(dev)
            tw = scores.gather(1, ti)
            tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)
        topk_ids[li] = ti.reshape(T, 8).cpu().numpy()
        topk_w[li] = tw.reshape(T, 8).float().cpu().numpy()
        union = set(ti.reshape(-1).tolist())
        eids = None if len(union) > 200 else union
        load_experts(li, eids)
        if force_ids is None:
            mo = layer.mlp(h2)
        else:
            mo = layer.mlp.moe(h2.view(-1, cfg.hidden_size), ti, tw).view(1, T, cfg.hidden_size)
        mlp_all[li] = mo[0].float().cpu().numpy()
        h = h + mo
        unload_experts(li, eids)
    resid[1 + li] = h[0].float().cpu().numpy()
    if li % 10 == 0:
        log(f"  层 {li} ({time.time() - t0:.0f}s)")
hl = h[0, -1].float()
hl = hl * torch.rsqrt(hl.pow(2).mean() + cfg.layernorm_epsilon) * norm_w.float()
logits = (head_w.float() @ hl).cpu().numpy()
# SWA 层 cache 只保留窗口, 各层长度不一; 测试只用最后位置的行
klast = np.stack([cache.layers[li].keys[0, :, -1, :].float().cpu().numpy() for li in range(L)])  # [70][8][192]
vlast = np.stack([cache.layers[li].values[0, :, -1, :].float().cpu().numpy() for li in range(L)])  # [70][8][128]
np.savez(ag.out, tokens=np.array(ids, dtype=np.int32), resid=resid, topk_ids=topk_ids, topk_w=topk_w,
         logits=logits, klast=klast, vlast=vlast, attn=attn_all, mlp=mlp_all)
log(f"✅ dump 完成 -> {ag.out} (logits top1 = {int(logits.argmax())})")
