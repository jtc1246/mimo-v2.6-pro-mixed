# 4bit (W4A8) 12 芯支持设计 (开发中)

2026-12-31 起。目标: 同一引擎通过命令行参数 `--bits {2,4}` 选择 2bit (现有, 8 芯/4 卡) 或 4bit (新增, 12 芯/6 卡); bits=2 路径逐字节不变。权重源 = 合并 checkpoint 的 npu_experts_4bit/ (u4 对称, gate/up s@g128, down s@g64, 见 quant_format.md §3.2/§5), cuda/ 侧仅 embed 换 embed.q5k.bin。

## 1. TP 切分 (bits=4, 64 粒度)

ffn 维 2048 按 64 粒度切 12 芯: 每专家 **8 芯 × 192 + 4 芯 × 128**。"哪 4 芯拿 128" 按专家号轮转以均衡存储:

```
w(e, c)   = ((c - e) mod 12) < 8 ? 192 : 128      # 芯 c 为专家 e 承担的列宽
off(e, c) = Σ_{c'<c} w(e, c')                      # 列起点 (gu 行 = down 列, h 全程本芯)
```

每芯每层存储 = 256 个重切片 (192) + 128 个轻切片 (128) = 629,145,600 B, 69 层 = 43.41GB/芯 (均匀, 可分配 ~48.2GB 内)。固定角色分配会让重芯 48.84GB 放不下, 因此必须轮转。

## 2. 片上布局 (repack_w4.h, 加载期从 u4 源重打包)

数值语义: w = s·(nib−8), nib∈0..15 (源字节低 nibble 在前)。A8 侧 x/h: u8 = q+128。
每 32k 修正项 P32 = sx·(Σ32 xu − 4096) (与 W2 xaux 平面一致)。单组 y 公式 (f32 域):

```
y_g = s·mult·[ sx·(C0 − 128·C1) − 8·ΣP32(组内) ]
C0 = mmad(xu 行), C1 = mmad(全1 行) = Σnib·(16^hi平面);  mult = lo 平面 1 / hi 平面 1/16
```

(推导: Σ s(nib−8)·sx(xu−128) = s·sx·(C0 −128C1 −8Σxu +8·128·K) = s·sx(C0−128C1) − 8s·ΣP32)

### 2.1 gu 块 (k=6144, s@g128)

沿用 glm W4 字节约定: sp = 相邻两组 (2×128k), SP=24。NI = w/16 ∈ {8, 12}。
每 sp = [4t][NI][512B 包字节] + meta [s fp16 [2 组][NI][16 行]]:

```
包字节 (t*NI+ni)*512 + 32r+2n+p = lo: nib(组 2sp,   k = sp*256 + t*32+p*16+r)
                                | hi: nib(组 2sp+1, 同组内 k) << 4
spb_gu(NI) = 4*NI*512 + NI*64        # NI=12: 25344, NI=8: 16896
```

And 平面: 0x0F0F (lo) / 0xF0F0 (hi, 值×16 → s 乘 1/16)。mmad m=2, n=w, k=128。
专家 gu 区 = [gate 24 sp][up 24 sp], GU_B(w) = 2·24·spb_gu = 1,216,512 / 811,008。

### 2.2 down 块 (n=6144 = 8 核×3 块×256 行, k = w, s@g64, 64 段 solo 自配对)

每段 (64k) 每块 (256 行): sp = [NI=16][512B] + meta [s64 fp16 [NI][16 行]]:

```
包字节 ni*512 + 32r+2n+p = lo: nib(k = col0 + seg*64 + p*16+r)
                         | hi: nib(k = col0 + seg*64 + 32 + p*16+r) << 4
spb_dn = 16*512 + 512 = 8704
```

And 平面: lo = 段前半 32k, hi = 后半 (×16)。mmad m=2, n=256, k=32, 每段 2 个。
段序每块内连续 [seg0..seg_{u-1}] (u = w/64 ∈ {2,3}); 块序 [core0 b0..b2]..[core7]。
专家 down 区 = 24·u·8704 = 626,688 / 417,792。专家槽 = [gu][down], 槽大小 1,843,200 / 1,228,800。

### 2.3 blob 与洞

每芯 blob = 69 × LAYER_B_CHIP (629,145,600) + 一个重槽 (洞预留)。层内按 e 升序放变长槽,
偏移表 host 预计算 (e4off[c][e], 与层无关)。BAR 标志页: 探测命中页所在 (层,专家) 槽空出,
其后所有槽整体后移该槽大小; 修正全部在 host 算地址时做 (kernel 只认 host 给的绝对偏移表)。

## 3. decode kernels (新增, W2 kernels 不动)

### k_gemm_w4gu2 (每核一专家, 结构照搬 w2gu2)

- 新增 GM 表 widths[8] i32 (UP scratch 扩展段): 本层 8 专家各自的 w。
- n_core = 2w, NI = w/16; sp 循环 24; 2 平面 And; mmad(2, w, 128) ×2/sp; L0C 奇偶双槽同 W2。
- kernel 开头从 xaux 平面 1..4 求 xs[g] = −8·ΣP32 存 UB ([KS][8] f32, 一次向量加)。
- drain per (sp,gi): sf = Cast(s)·mult; cp = C0 −128·C1 (cps 紧凑化同 W2);
  acc += cp·(sf·xa_sx[g]) + sf·xs[g] (两次 bmk Mul + MulAddDst/Add, 比 W2 少 b 项)。
- 尾部: h[w] = silu(g)·u·wv (过 f16); qx8 **per-64** (ng = w/64): sx64 = amax64/127;
  hrep 槽 = 64 值/槽 (1024B 双 fractal 行0, 同 W2), 本专家槽基 = Σ 前核 u (widths 前缀);
  haux 3 平面 [sx64 | P32 半0 | P32 半1] × [槽][8] (P32 = sx64·(Σ32 xu − 4096))。

### k_gemm_w4sp (down, 结构照搬 w2sp)

- 每核 768 行 × 8 专家 × 各 u 段; tbl[i] = down 基址 (host 绝对), widths 共享。
- per 段: qbuf 8704; 2 平面 And; mmad(2, 256, 32) ×2; drain per 平面:
  acc += (C0−128C1)·(Cast(s64)·mult·sx64[slot]) + Cast(s64)·mult·(−8·P32[slot][half])。
- hrep L0A 常驻 (≤24 槽 = 24KB); slot = 专家槽基 + seg (前缀由 widths 算)。

## 4. prefill kernels (k_pf_gu4 / k_pf_down4, 结构照搬 pf_gu/pf_down)

- fp16 反量化: u16 lane 4 nibble 平面, 掩码 0x000F/0x00F0/0x0F00/0xF000, 幂 1/16/256/4096;
  0xF000 含符号位 → 拆 0x7000/0x8000 两次 And 相减 (同 W2 的 0xC000 处理)。
  w = plane·2^-shift·sd + bd, 其中 **bd = −8·sd** (sd 填好后 Muls 现算, 复用 W2 的 b 加法路径)。
- gu: n = 2w, 权重块 NI = w/16 (pf_gemm 的 fractal 数/meta 偏移/写出按 NI 参数化); s per 128。
- down: k 按 64 段步进; hp 池 h 打包布局 [uc = w/64][M1][4ki][16m][16k]; sd 按段填 (s64), mmad k=64。
- meta 扩展 (仅 W4): 共享段 [etab][tix][wrt][hoff] 不变 (hoff 统一按 w=192 预算, 全芯相同);
  新增 per-chip 段 [wgu i64 [384]] (本芯各专家 gu 基址, 含洞修正; down 基址 = +GU_B(w)) + [wexp i32 [384]]。
  pf_upload 时 host 把 per-chip 段写进本芯 meta (pf_pin 本来就 per-chip)。

### 4.1 pf 反量化平面 (u16 lane = 2 相邻字节 = k 与 k+16)

gu sp 字节 (t,r,n,p): u16 = [3:0] nib(g0,k) | [7:4] nib(g1,k) | [11:8] nib(g0,k+16) | [15:12] nib(g1,k+16)。
组 g0 平面对 = (0x000F, 0x0F00) 幂 (1, 1/256); g1 = (0x00F0, 0xF000) 幂 (1/16, 1/4096, 0xF000 含符号位拆 0x7000+0x8000)。
se/so -> L1 偶/奇 ki 槽与 W2 pf 完全同构 (每组 8 ki = 128k, mmad k=128 不变)。
down 段字节: u16 = [3:0] nib(kh) | [7:4] nib(kh+32) | [11:8] nib(kh+16) | [15:12] nib(kh+32+16);
4 平面 -> ki0..3 (段 = 64k = 4 ki), mmad k=64 步进累加。w = s*(nib-8): 反量化加性项 bd = -8*sd (sd 填好后现算)。

### 4.2 hp 池布局 (W4)

[uc = w/64][M1][4ki][16m][16k] half, 每 (uc, mi) = 2048B; hoff 预算统一按 u=3: pf_chunk4_bytes(mc) = M1 * 6144。

## 5. host 改动

- npu.h: G_nchip (8/12) 运行时, 数组 MAXCHIP=12; pick_cards 需卡数 = G_nchip/2;
  init(bits): W4 分支 blob 大小/加载 (pack_expert_chip_w4, 变长槽)/BAR 洞 (host 修正);
  upload_ring W4 (查 e4off + widths 写 UP 扩展段); enqueue_layer 按 bits 选 kernel;
  worker/pf_worker/poll/collect 全部 NCHIP→G_nchip。
- mimo.cpp: mimo_init(dir, gpu, bits); 专家文件 npu_experts_4bit, SLOT_B4 = 19,660,800,
  EOFF4[6] = {0, 6291456, 6488064, 12779520, 12976128, 19267584} (§3.2 槽内偏移);
  embed q5_K (k_embed_q5k + prefill 版); 回退流式 CUDA kernel k_gemv_w4glu/k_gemv_w4down;
  缓存 tag 仅 bits=4 时追加 " w4" (bits=2 tag 逐字节不变); y 归约循环 G_nchip。
- mimo.py: init(..., bits=2); server.py: --bits {2,4}。

## 6. 验证步骤 (小步)

1. repack_w4 CPU 单测: pack → 按本文档独立解包 → 与 u4 直接反量化逐位一致。
2. decode kernel 对拍 (tests/npu_w4moe, 改自 npu_w2moe): 真权重切片 + 随机激活, 单芯,
   参考 = CPU 按同量化语义 f32; 覆盖 w=192 与 w=128 两种切片。
3. MIMO_NPU=0 回退 (w4 CUDA) 对拍 quant/mimo/generate_final.py --bits 4 贪心 top1。
4. NPU decode E2E: teacher-forced (test_layer/test_gen 风格) vs 回退路径。
5. prefill kernel 对拍 + test_prefill; 最后 12 芯 server 冒烟。

## 7. 进度 (随开发更新)

- ✅ repack_w4.h + CPU 单测 (tests/npu_w4moe/test_repack.cpp, 192/128/非128对齐 col0 全过)
- ✅ decode kernels k_gemm_w4gu2/w4sp + 单芯对拍 (tests/npu_w4moe/moe_test_w4.cpp): gu 相对误差 3.4e-7, down 2.9e-7,
  hrep/haux 一致; 整链 124.6µs (12.9MB 混合宽度 8 专家) 与 W2 基线 125.7µs 持平
- ✅ host decode 集成: npu.h (G_nchip/G_e4off/变长槽加载/洞字节化/upload+enqueue 分支), mimo.cpp (bits 参数/EOFF4/
  embed q5k/回退 w4 kernel/缓存 tag +w4), kernels.cu (k_gemv_w4glu/w4down, k_embed_q5k(_pf)), server --bits
- ✅ 回退路径 teacher-forced 对照 (tests/test_gen_w4.py, 参考 = quant/mimo/gen_int4.log): 中文 95.3% / 英文 97.7% (>=85% 线), 自由贪心流畅
- ✅ NPU 12 芯 decode E2E (test_gen_w4.py): 默认选卡 6 卡 (含新卡 2816/2944), BAR 12/12 命中, 521GB 加载 50.7-51.8s,
  teacher-forced 97.7%/97.7%; decode 实测 41.7 tok/s (~24ms/token, test_prefill 逐 token 段)
- ✅ prefill kernels k_pf_gu4/k_pf_down4 + 对照 (test_prefill.py --bits 4): 末 token top1 一致 (KL 8.6e-3),
  teacher-forced 21/24, 低层 KV 相对 RMS ~2e-3; 踩坑: meta 扩展表尾部 DataCopy 长度非 32B 整倍数 → holeb/holesz
  被截掉读成垃圾 → 野读 GM 整链挂死 (AI core 0%、无设备异常日志), 已补 pad 修复
- ✅ 文档 (README/impl/server --bits 双位宽)
- ✅ server --bits 4 API 冒烟: 1M ctx 加载 ~70s, 缓存 tag 带 w4; 3599 tok 单 chunk prefill ~430 tok/s;
  decode 39.3-41.7 tok/s (~24-25ms/token)
- ✅ 跨 chunk/缓存 (2026-12-31 下半): 5405 tok (2 chunks 流水) 正常; 同 prompt 完整命中 5401/5405 (输出逐字一致,
  ttft 2.1s); 多轮追加命中 5402 只重算 65 (单条消息改尾部命中 0 是既有消息边界语义, 非 W4 问题)
- ✅ 文件隔离: tmp_models/ckpt_w2only|ckpt_w4only 软链目录 (无对方 npu_experts 与 embed) 两种位宽各自初始化+decode 正常
- ✅ 长 prefill: 44.8k tok (11 chunks) x2 发 ~718 tok/s 稳定 (memcpy doorbell 形态), 输出正常
- ⚠️ 2026-12-31 一次 17961 tok prefill 后 E8 卡 (59136) 从 PCIe 掉线 (寄存器读全 F, DMA 死), 服务 507899 退出,
  其余 10 芯预下发自旋 kernel 卡死 100% + 43GB 泄漏 (平台无 BMC 不支持带内 reset, 宿主机重启恢复)。
  排查: 单芯 pf 满 chunk 压测 15 轮 + 4 芯并发 (含 E8 两芯) 全部逐字节确定、对拍 7.9e-4; 重启后 44.8k x2 不复现
  → 定性偏 E8 硬件瞬断 (该卡 12-28 掉线前科, 当天冷启动 probe 也超时重试过); kernel 野写嫌疑排除到高置信。
  伴随发现: 热重启后 6 卡 BAR4 全回 1.1GB (再证"上电定格"), doorbell 走 memcpy 回退

- ✅ decode kernel 提速 (2026-12-31 下半, 纯 kernel 改动, GM 布局/host/pf 零改动): 单芯整链 127.6 -> 88.3µs (101 -> 146 GB/s, gu 57.3->56.7 / down 65.2->31.9)。
  改动: ① down 每轮一个段, 跨 3 块聚合 DMA (26KB) + 整片 And 2 平面 + lo 平面 And 后 int16 乘 16 对齐 hi (And 后高 nibble 为 0, 乘法不跨字节),
  同段 6 个 mmad 在 L0C 原位累加 (cmatrixInitVal=false), drain 整段一次 (48 fractal 单 Cast, 单 scale); ② down qbuf 3 级预取;
  ③ gu 每 sp 一轮 gate+up 双包聚合 DMA, 共用 And 平面喂两个 mmad, drain 宽度 2NI; ④ 两 kernel 的 drain 读 meta 的 Cast 提前 + 立即放行 qbuf
  (V 队列按序执行, 原来下一轮 DMA 被整个 drain 挡住, 这是 down 从 40->32 的关键)。
  地板探针 (drain 空转): gu 54.0 (DMA/结构墙, 25KB 突发 ~171GB/s), down 24.7; 剩余差距为 drain V 本身, 判收益递减停手。

## 8. 遗留疑点

- ✅ 已修: npu.h 的 PF_SCR (917504, 漏 XS 项) 与 kernel 侧 (942080, 含 PF_XS=24576) 不一致, d_pfscr 分配偏小
  → 核 7 的 yg 区超出分配 ~172KB, 此前靠 aclrtMalloc 分配粒度余量未出事; 已把 npu.h PF_SCR 对齐 kernel 公式 (W2/W4 同收益)。
