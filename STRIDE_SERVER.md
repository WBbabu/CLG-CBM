# STRIDE-Base 服务器操作说明

仅供审阅后另行授权使用。以下命令从仓库根目录执行。保留已有 000 的原始配置和日志，先核对同一数据划分、轮数、补样和代码基线。不要使用 git add .。旧版快照单独归档，恢复到空目录后比对，避免覆盖新代码。

## 提交和同步建议

```bash
git branch --show-current
git status -sb -uall
git add -- models/clgcbm.py utils/{gmpa,pscbm,stride,stride_metrics}.py data/cifar100/stride_attributes.json tests/{check_gateway,test_clgcbm,test_gmpa,test_pscbm,test_stride}.py STRIDE_SERVER.md
git diff --cached --check
git diff --cached --stat
git commit -m "Integrate G3, structured STRIDE-Base and C1 with offline regression tests"
git push -u origin CLG-CBM_GMPA_STRIDE_PSCBM
git rev-parse HEAD
```

服务器同步前先在仓库根目录只读检查 `git status --short --branch --untracked-files=all`，再检查 `git diff HEAD -- utils/data.py utils/inc_net.py` 和 `grep -nE 'CIFAR100|clip.load|download_root' utils/data.py utils/inc_net.py`。如果服务器有本地数据或权重路径适配，先记录路径、软链接及差异，保全后再同步。服务器在干净的普通仓库中同步。若有未提交文件，先保全并人工核对，不清理或强制覆盖。核对提交号一致后再继续。

```bash
git status -sb
git fetch origin CLG-CBM_GMPA_STRIDE_PSCBM
git switch CLG-CBM_GMPA_STRIDE_PSCBM
git merge --ff-only origin/CLG-CBM_GMPA_STRIDE_PSCBM
git rev-parse HEAD
```

## 两项训练诊断

`proxy_by_class` 的 fine_id 为 CIFAR 原始细类编号，incremental_id 为增量编号。counts、ratios 和 empty_indices 按资源文件 P02、P03 各自的零基顺序记录，分母为该细类当前真实训练样本数。
`ridge_holdout` 逐组报告当前任务新增类训练留出集的 correct、n、agreement。该子集未参与候选岭模型拟合，但用于正则选择。P01 对照真实粗类，P02、P03 对照 CLIP 教师。该值不是独立泛化评估，也不是历史累计一致率。全量重拟合前计算，逐行特征随即释放。

## Linux 环境预检

默认路径来自仓库根目录的 ../my_data 和 OpenAI CLIP 的 ~/.cache/clip。若服务器已有适配，先对照实际加载代码及软链接，按需为以下预检设置 CIFAR_ROOT（包含 cifar-100-python 的父目录）和 CLIP_WEIGHT（ViT-B/16 权重文件绝对路径）。这两个变量只供预检，不能改变训练路径。若运行时不能访问同一份文件，暂停同步或启动，先核实服务器现有路径映射。check_gateway.py --clip 直接调用 clip.load，若只有 inc_net.py 适配了路径，确认默认缓存也能找到同一文件后再执行，避免触发下载。

```bash
nvidia-smi
python -V
python -m pip check
git cat-file -e 4704b703247cf6f0106a29fb87b14e615c959a17:models/clgcbm.py
python -B -m unittest discover -s tests -p 'test_*.py' -v
python - <<'PY'
import os, torch, torchvision, clip, sklearn, numpy, json, pickle, hashlib
from pathlib import Path
from utils.stride import Stride
print(torch.__version__, torchvision.__version__, sklearn.__version__, numpy.__version__, clip.__file__)
assert torch.cuda.device_count() >= 3
for i in range(3): print(i, torch.cuda.get_device_name(i))
assert "ViT-B/16" in clip.available_models()
from clip.clip import _MODELS
url = _MODELS["ViT-B/16"]
weight = Path(os.environ.get("CLIP_WEIGHT", Path.home()/".cache/clip"/url.split("/")[-1])).expanduser().resolve(strict=True)
data = Path(os.environ.get("CIFAR_ROOT", "../my_data")).expanduser().resolve(strict=True)
print("Preflight paths", data, weight)
assert hashlib.sha256(weight.read_bytes()).hexdigest() == url.split("/")[-2]
# 只读取 torchvision 校验过的官方训练包
dataset = torchvision.datasets.CIFAR100(str(data), train=True, download=False)
torchvision.datasets.CIFAR100(str(data), train=False, download=False)
root = data / "cifar-100-python"
with (root/"train").open("rb") as f: train = pickle.load(f, encoding="latin1")
with (root/"meta").open("rb") as f: meta = pickle.load(f, encoding="latin1")
spec = Stride().spec
table = {i:k for k,g in enumerate(spec["coarse"]) for i in g["fine"]}
assert train["fine_labels"] == dataset.targets
assert [table[i] for i in dataset.targets] == train["coarse_labels"]
print(list(enumerate(meta["coarse_label_names"])))
print(json.loads(Path("exps/50,5_cifar100.json").read_text()))
PY
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -B tests/check_gateway.py --clip
```

检查各任务协方差的秩、条件数和求逆残差。B50-I5 增量任务候选数少于 512，理论上协方差奇异。逆矩阵可能返回巨大误差甚至抛错。遇到异常先停止并保留环境、日志与任务号，不改官方求逆算法。

## 一次性生成七份独立配置

同一个 Bash 会话使用下列命令。使用新运行目录，避免追加到旧日志。不要覆盖官方 JSON。每次只映射一张物理 GPU，程序内部使用逻辑设备 0。

```bash
export RUN="stride_$(date +%Y%m%d_%H%M%S)"
python - <<'PY'
import json, os
from pathlib import Path
run = os.environ["RUN"]
out = Path("runs")/run
out.mkdir(parents=True, exist_ok=False)
base = json.loads(Path("exps/50,5_cifar100.json").read_text())
params = dict(dataset="cifar100", init_cls=50, increment=5, seed=[1993],
              epochs=30, FB_epoch=60, FB_epoch_inc=60, lr=0.01,
              FB_lr_init=0.001, FB_lr_inc=0.001, batch_size=64, num_workers=8,
              pool=10, sg_num=1, sim=1, model_size="ViT-B/16", device=["0"],
              shuffle=True, repeat=False)
print("Overrides", {k:(base.get(k),v) for k,v in params.items() if base.get(k)!=v})
for flags in "100 010 001 110 101 011 111".split():
    cfg = dict(base, **params, prefix=f"{run}_{flags}")
    p = out/f"{flags}.json"
    p.write_text(json.dumps(cfg, indent=2))
    assert json.loads(p.read_text()) == cfg
    print(p, cfg["prefix"])
PY
mkdir -p logs/playground/cifar100/50/5
```

## 七组启动命令

在同一个 Bash 会话分三轮执行。每轮逐个检查退出码、日志、最后一个任务及保存的配置后再执行下一轮。以下函数仅设置三个开关、设备和日志，不设置随机种子。不得运行 000。

```bash
run_clg() {
    local gpu="$1" f="$2"
    local dir="runs/${RUN:?set RUN to the generated directory name}"
    CUDA_VISIBLE_DEVICES="$gpu" CLG_GMPA="${f:0:1}" CLG_STRIDE="${f:1:1}" CLG_PSCBM="${f:2:1}" \
      python -u main.py --config "$dir/$f.json" >"$dir/$f.stdout" 2>&1
}
run_clg 0 100 & a=$!
run_clg 1 010 & b=$!
run_clg 2 001 & c=$!
wait "$a"; echo "100 $?"; wait "$b"; echo "010 $?"; wait "$c"; echo "001 $?"
```

```bash
run_clg 0 110 & a=$!
run_clg 1 101 & b=$!
run_clg 2 011 & c=$!
wait "$a"; echo "110 $?"; wait "$b"; echo "101 $?"; wait "$c"; echo "011 $?"
```

```bash
run_clg 0 111
```

内部日志在 logs/playground/cifar100/50/5/ 下。保留 runs/$RUN 的配置和 stdout。B 开启时搜索 STRIDE task=10 view=full，overall、old、new、average、final、flip_rate 和 delta 均为 0–1 尺度的比率或比率差，final 指截至该轮最后一次准确率。错误迁移、rescue、regression 和 net 是样本数。ECE 使用 15 个等宽区间。T0 无旧类时旧类比率为 null。教师标签只统计训练侧分布，不能解释成人工标注准确率。
