<div align="center">

# EnergyBimanual: A Unified Energy Framework for Unimanual-to-Bimanual Policy Composition

<div>
<a href="https://ieeexplore.ieee.org/author/37087008154">Weili&nbsp;Guan</a><sup>1 3</sup>,
Mingchen&nbsp;Song<sup>1 2</sup>,
<a href="https://homepage.hit.edu.cn/dengxiang">Xiang&nbsp;Deng</a><sup>1 3</sup>,
Jie&nbsp;Wei<sup>1</sup>,
<a href="https://scholar.google.com/citations?hl=en&amp;user=Awsue7sAAAAJ">Dongmei&nbsp;Jiang</a><sup>2</sup>,
<a href="https://scholar.google.com/citations?hl=en&amp;user=yywVMhUAAAAJ">Liqiang&nbsp;Nie</a><sup>1</sup>
</div>
<sup>1</sup>Harbin Institute of Technology (Shenzhen)&nbsp;&nbsp;
<sup>2</sup>Peng Cheng Laboratory&nbsp;&nbsp;
<sup>3</sup>Shenzhen Loop Area Institute
<br><br>
<a href="#manuscript-citation"><img src="https://img.shields.io/badge/Manuscript-Citation-blue" alt="Cite the EnergyBimanual manuscript"></a>
<a href="https://huggingface.co/mingchens/EnergyBimanual"><img src="https://img.shields.io/badge/Checkpoints-Hugging%20Face-yellow" alt="EnergyBimanual checkpoints on Hugging Face"></a>

</div>

## 📖 Introduction

During a handover, the receiving gripper must secure the object before the other lets go. When lifting a tray, both arms must support it throughout the lift. **EnergyBimanual** reuses pretrained single-arm policies and learns these different forms of coordination from a small set of bimanual demonstrations.

[![EnergyBimanual framework showing single-arm policy composition at the top, cross-arm interaction at lower left, and energy-aware denoising at lower right.](docs/images/energybimanual-framework.png)](docs/images/energybimanual-framework.png)

In **panel (a)**, each arm’s policy evaluates a proposed motion at sampled noise levels. A motion that better matches the policy’s predictions receives a lower energy. Adding the left and right energies gives a common score even when one arm uses a diffusion policy and the other uses flow matching.

**Bimanual Energy Interaction**, shown in **panel (b)**, adds a coordination term to that score. Each arm’s encoder takes its proposed action, its state, the visual observation, and the language instruction. Bidirectional cross-attention lets each arm account for the other’s motion. Smoothness and collision penalties discourage abrupt movements and collisions between the arms.

**Panel (c)** shows how the paper uses the joint energy to guide denoising. A lightweight controller reads the current energy and its change since the previous step, adjusts the step size, and decides when to stop. The underlying policy stays fixed and supplies the direction for each update.

This repository provides evaluation code and checkpoints for 13 bimanual RLBench tasks and six RoboTwin 2.0 tasks, with 5, 10, or 20 bimanual demonstrations per task.

## ⚙️ Environment Setup

Run the commands from the EnergyBimanual repository root on a Linux machine with an NVIDIA GPU. RLBench uses CoppeliaSim for physics and OpenGL rendering. RoboTwin 2.0 uses SAPIEN and a Vulkan renderer. Select the Python environment for the benchmark you want to run.

### Bimanual RLBench

Create a Python 3.10 environment for the bimanual RLBench simulator and policy. Unpack CoppeliaSim 4.1, set `COPPELIASIM_ROOT` to the directory containing its executable, and make its shared libraries and Qt plugins visible to PyRep.

```bash
conda create -n energybimanual-rlbench python=3.10 -y
conda activate energybimanual-rlbench

export COPPELIASIM_ROOT=/path/to/CoppeliaSim_Edu_V4_1_0
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"

python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements/rlbench.txt
```

Install the PerAct² forks of PyRep and RLBench in this environment using the upstream editable-install instructions. The evaluator imports their bimanual arm and gripper action modes. On a headless server, configure an X display with OpenGL support so CoppeliaSim can render the camera observations. [PerAct² installation](https://github.com/markusgrotz/peract_bimanual/blob/main/INSTALLATION.md) · [RLBench revision](https://github.com/markusgrotz/RLBench/tree/8af748c51287989294e00c9c670e3330a0e35ed5)

Download the **256 × 256 test split** for the tasks you want to evaluate. Point `PERACT2_DATA_ROOT` at the directory immediately above the task folders. For Push Box, check that the first saved episode and the bimanual action mode are accessible. [PerAct² test data](https://bimanual.github.io/)

```bash
export PERACT2_DATA_ROOT=/path/to/peract2/test
test -f "$PERACT2_DATA_ROOT/bimanual_push_box/variation0/episodes/episode0/low_dim_obs.pkl"
python -c "from rlbench.action_modes.action_mode import BimanualMoveArmThenGripper"
```

### RoboTwin 2.0

All RoboTwin 2.0 evaluations in the paper used the `openpi/.venv` environment with the following versions.

| Python | PyTorch | JAX | jaxlib | Orbax Checkpoint | NVIDIA driver |
| --- | --- | --- | --- | --- | --- |
| 3.11 | 2.7.1 | 0.5.3 | 0.5.3 | 0.11.13 | 550 |

For a fresh environment, create it with `python3.11 -m venv /path/to/openpi/.venv`. Activate it and install the policy dependencies. The requirements select the CUDA 12 build of JAX. Use the matching CUDA build of torchvision 0.22.1 with PyTorch 2.7.1. [PyTorch installation options](https://pytorch.org/get-started/previous-versions/)

```bash
source /path/to/openpi/.venv/bin/activate
export ROBOTWIN_ROOT=/path/to/RoboTwin
python -m pip install torchvision==0.22.1 jaxlib==0.5.3 \
  -r requirements/diffusion.txt -r requirements/openpi.txt
```

Install SAPIEN 3.0.0b1, MPLib 0.2.1 and cuRobo in the same interpreter. For the Franka camera pipeline, install a PyTorch3D build compatible with the installed PyTorch and CUDA versions. Download the RoboTwin object models, textures and robot embodiments into the external RoboTwin checkout. The evaluator reads these assets from `ROBOTWIN_ROOT`. [RoboTwin simulator installation and asset download](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)

```bash
(cd "$ROBOTWIN_ROOT" && bash scripts/_download_assets.sh)
```

| Policy | Robot asset under `ROBOTWIN_ROOT/assets/embodiments/` | Policy inputs |
| --- | --- | --- |
| DP + DP | `franka-panda/` | Head and wrist RGB images and arm joint positions |
| DP3 + DP3 | `franka-panda/` | A 1,024-point cloud and arm joint positions |
| π₀ + π₀ and π₀.₅ + π₀.₅ | `aloha-agilex/` | Head and wrist RGB images, joint positions and a language instruction |

Check that Vulkan lists the NVIDIA GPU and that the selected robot has its `config.yml`. The example below checks Franka. For ALOHA, use `aloha-agilex` as the embodiment.

```bash
vulkaninfo --summary
embodiment=franka-panda
test -d "$ROBOTWIN_ROOT/assets/objects"
test -f "$ROBOTWIN_ROOT/assets/embodiments/$embodiment/config.yml"
```

## 📦 Checkpoints

Weights are organized by benchmark, policy and demonstration count. [Hugging Face model repository](https://huggingface.co/mingchens/EnergyBimanual) · [Download instructions](docs/distribution.md)

### Bimanual RLBench

| Demos per task | EnergyBimanual |
| ---: | --- |
| 5 | [energybimanual_5demo.pth](https://huggingface.co/mingchens/EnergyBimanual/resolve/main/checkpoints/RLBench/energybimanual_5demo.pth) |
| 10 | [energybimanual_10demo.pth](https://huggingface.co/mingchens/EnergyBimanual/resolve/main/checkpoints/RLBench/energybimanual_10demo.pth) |
| 20 | [energybimanual_20demo.pth](https://huggingface.co/mingchens/EnergyBimanual/resolve/main/checkpoints/RLBench/energybimanual_20demo.pth) |

### RoboTwin 2.0

| Demos per task | DP + DP | DP3 + DP3 | π₀ + π₀ | π₀.₅ + π₀.₅ |
| ---: | --- | --- | --- | --- |
| 5 | [dp_5demo.pt](https://huggingface.co/mingchens/EnergyBimanual/resolve/main/checkpoints/RoboTwin2.0/dp_5demo.pt) | [dp3_5demo.pt](https://huggingface.co/mingchens/EnergyBimanual/resolve/main/checkpoints/RoboTwin2.0/dp3_5demo.pt) | [pi0_5demo](https://huggingface.co/mingchens/EnergyBimanual/tree/main/checkpoints/RoboTwin2.0/pi0_5demo) | [pi0.5_5demo](https://huggingface.co/mingchens/EnergyBimanual/tree/main/checkpoints/RoboTwin2.0/pi0.5_5demo) |
| 10 | [dp_10demo.pt](https://huggingface.co/mingchens/EnergyBimanual/resolve/main/checkpoints/RoboTwin2.0/dp_10demo.pt) | [dp3_10demo.pt](https://huggingface.co/mingchens/EnergyBimanual/resolve/main/checkpoints/RoboTwin2.0/dp3_10demo.pt) | [pi0_10demo](https://huggingface.co/mingchens/EnergyBimanual/tree/main/checkpoints/RoboTwin2.0/pi0_10demo) | [pi0.5_10demo](https://huggingface.co/mingchens/EnergyBimanual/tree/main/checkpoints/RoboTwin2.0/pi0.5_10demo) |
| 20 | [dp_20demo.pt](https://huggingface.co/mingchens/EnergyBimanual/resolve/main/checkpoints/RoboTwin2.0/dp_20demo.pt) | [dp3_20demo.pt](https://huggingface.co/mingchens/EnergyBimanual/resolve/main/checkpoints/RoboTwin2.0/dp3_20demo.pt) | [pi0_20demo](https://huggingface.co/mingchens/EnergyBimanual/tree/main/checkpoints/RoboTwin2.0/pi0_20demo) | [pi0.5_20demo](https://huggingface.co/mingchens/EnergyBimanual/tree/main/checkpoints/RoboTwin2.0/pi0.5_20demo) |

DP and DP3 use Franka. The π policies use ALOHA. Download the full π checkpoint directory to keep its parameter shards and normalization statistics together.

## 🧪 Evaluation

### Benchmark results

**Table I. RLBench2.** The columns report the average success rate across 13 bimanual tasks with 5, 10, or 20 demonstrations per task. Values are percentages (mean ± standard deviation). The best mean is bold and the second best is underlined.

| Method | 5 demos | 10 demos | 20 demos |
| --- | ---: | ---: | ---: |
| ACT [18] | 0.0 ± 0.0 | 0.0 ± 0.0 | 3.3 ± 0.8 |
| RVT-LF [49] | 1.4 ± 0.4 | 1.7 ± 0.8 | 6.3 ± 1.1 |
| PerAct-LF [51] | 4.5 ± 1.4 | 8.7 ± 1.1 | 14.6 ± 1.9 |
| PerAct2 [25] | 3.0 ± 0.9 | 4.9 ± 1.1 | 18.2 ± 2.0 |
| DP3 [26] | 5.4 ± 1.5 | 8.2 ± 1.7 | 9.7 ± 2.1 |
| KStarDiffuser [57] | 8.4 ± 2.0 | 18.6 ± 2.6 | 28.2 ± 1.7 |
| AnyBimanual [28] | 6.6 ± 1.5 | 12.8 ± 2.4 | 19.0 ± 2.3 |
| π₀-keypose [23] | 10.3 ± 1.7 | 23.9 ± 2.3 | 27.7 ± 1.7 |
| 3DFA [58] | 18.5 ± 1.6 | 29.9 ± 2.0 | 44.8 ± 1.7 |
| EnergyAction [14] (Ours) | <ins>44.6</ins> ± 2.4 | <ins>63.6</ins> ± 2.4 | <ins>77.3</ins> ± 3.5 |
| **EnergyBimanual (Ours)** | **54.5** ± 2.3 | **71.0** ± 2.2 | **80.2** ± 2.1 |

<details>
<summary>Per-task results for all 13 RLBench2 tasks</summary>

| Task | Method | 5 demos | 10 demos | 20 demos |
| --- | --- | ---: | ---: | ---: |
| Push Box | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 26.0 ± 4.6 |
| Push Box | RVT-LF | 6.3 ± 2.3 | 6.7 ± 3.5 | 44.0 ± 1.0 |
| Push Box | PerAct-LF | 19.2 ± 5.7 | 50.4 ± 2.9 | 63.7 ± 3.1 |
| Push Box | PerAct2 | 4.5 ± 1.2 | 10.6 ± 2.3 | 59.7 ± 7.6 |
| Push Box | DP3 | 16.0 ± 2.6 | 21.6 ± 3.8 | 25.3 ± 4.0 |
| Push Box | KStarDiffuser | 22.0 ± 3.7 | 36.0 ± 3.5 | 79.3 ± 3.5 |
| Push Box | AnyBimanual | 1.6 ± 0.4 | 11.0 ± 2.0 | 31.0 ± 2.1 |
| Push Box | π₀-keypose | 35.8 ± 3.9 | 43.7 ± 3.2 | 55.0 ± 1.9 |
| Push Box | 3DFA | 28.5 ± 2.3 | 36.8 ± 2.2 | 70.0 ± 2.0 |
| Push Box | EnergyAction (Ours) | <ins>68.0</ins> ± 2.9 | <ins>75.2</ins> ± 3.3 | <ins>81.0</ins> ± 0.0 |
| Push Box | **EnergyBimanual (Ours)** | **69.0** ± 2.2 | **85.0** ± 3.4 | **86.0** ± 2.3 |
| Lift Ball | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 17.3 ± 5.8 |
| Lift Ball | RVT-LF | 4.0 ± 2.0 | 4.7 ± 1.5 | 12.3 ± 6.7 |
| Lift Ball | PerAct-LF | 16.5 ± 4.7 | 29.0 ± 1.4 | 42.3 ± 8.1 |
| Lift Ball | PerAct2 | 8.9 ± 1.8 | 11.0 ± 2.8 | 37.7 ± 4.7 |
| Lift Ball | DP3 | 21.2 ± 3.7 | 29.0 ± 1.4 | 34.3 ± 7.6 |
| Lift Ball | KStarDiffuser | 22.2 ± 2.8 | 39.6 ± 3.6 | 87.0 ± 2.7 |
| Lift Ball | AnyBimanual | 3.9 ± 0.0 | 15.0 ± 2.9 | 22.0 ± 2.1 |
| Lift Ball | π₀-keypose | 38.5 ± 2.9 | 67.7 ± 3.1 | 68.0 ± 2.4 |
| Lift Ball | 3DFA | 42.6 ± 1.8 | 51.7 ± 2.1 | 84.0 ± 2.2 |
| Lift Ball | EnergyAction (Ours) | <ins>48.0</ins> ± 1.1 | <ins>74.2</ins> ± 1.3 | **98.0** ± 2.0 |
| Lift Ball | **EnergyBimanual (Ours)** | **75.0** ± 1.9 | **80.0** ± 2.2 | <ins>96.0</ins> ± 0.8 |
| Push Buttons | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Push Buttons | RVT-LF | 6.7 ± 0.6 | 8.3 ± 3.8 | 12.7 ± 3.5 |
| Push Buttons | PerAct-LF | 7.7 ± 1.1 | 7.8 ± 1.0 | 8.0 ± 2.8 |
| Push Buttons | PerAct2 | 15.5 ± 3.5 | 30.7 ± 5.7 | 50.7 ± 4.2 |
| Push Buttons | DP3 | 9.4 ± 2.2 | 15.2 ± 3.1 | 18.0 ± 2.3 |
| Push Buttons | KStarDiffuser | 2.8 ± 1.2 | 10.0 ± 1.3 | 28.0 ± 1.2 |
| Push Buttons | AnyBimanual | 18.6 ± 3.0 | 28.0 ± 3.4 | 39.0 ± 2.4 |
| Push Buttons | π₀-keypose | 5.1 ± 0.8 | 35.7 ± 2.1 | 36.0 ± 1.9 |
| Push Buttons | 3DFA | 20.7 ± 1.9 | 72.7 ± 2.4 | 73.0 ± 1.8 |
| Push Buttons | EnergyAction (Ours) | <ins>43.3</ins> ± 2.4 | <ins>74.4</ins> ± 3.1 | <ins>82.5</ins> ± 3.1 |
| Push Buttons | **EnergyBimanual (Ours)** | **47.0** ± 1.2 | **77.0** ± 1.7 | **83.0** ± 1.4 |
| Pick Plate | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Pick Plate | RVT-LF | 0.7 ± 0.6 | 1.0 ± 0.0 | 1.0 ± 0.0 |
| Pick Plate | PerAct-LF | 2.8 ± 0.7 | 2.9 ± 1.1 | 3.0 ± 0.0 |
| Pick Plate | PerAct2 | 1.8 ± 0.5 | 1.9 ± 0.6 | 2.0 ± 1.8 |
| Pick Plate | DP3 | 4.0 ± 1.6 | 7.1 ± 1.8 | 8.5 ± 1.8 |
| Pick Plate | KStarDiffuser | 2.3 ± 1.0 | 5.2 ± 1.0 | 5.5 ± 0.9 |
| Pick Plate | AnyBimanual | 0.8 ± 0.2 | 5.7 ± 1.1 | 6.0 ± 2.1 |
| Pick Plate | π₀-keypose | 6.6 ± 2.0 | 38.7 ± 1.4 | 39.0 ± 2.0 |
| Pick Plate | 3DFA | 16.8 ± 1.3 | 28.0 ± 2.0 | 53.0 ± 2.1 |
| Pick Plate | EnergyAction (Ours) | <ins>43.3</ins> ± 2.6 | <ins>60.2</ins> ± 3.2 | <ins>72.0</ins> ± 4.8 |
| Pick Plate | **EnergyBimanual (Ours)** | **73.0** ± 1.9 | **65.0** ± 2.0 | **79.0** ± 3.1 |
| Drawer | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Drawer | RVT-LF | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Drawer | PerAct-LF | 3.9 ± 0.9 | 7.8 ± 1.5 | 27.0 ± 2.5 |
| Drawer | PerAct2 | 0.6 ± 0.25 | 0.7 ± 0.0 | 2.3 ± 1.5 |
| Drawer | DP3 | 5.7 ± 2.3 | 10.2 ± 1.9 | 12.0 ± 2.0 |
| Drawer | KStarDiffuser | 8.7 ± 3.1 | 8.8 ± 2.0 | 9.0 ± 0.9 |
| Drawer | AnyBimanual | 7.1 ± 2.0 | 10.0 ± 1.7 | 16.0 ± 2.4 |
| Drawer | π₀-keypose | 15.5 ± 1.7 | 27.8 ± 2.2 | 38.0 ± 2.0 |
| Drawer | 3DFA | 18.5 ± 1.0 | 25.0 ± 1.5 | 53.0 ± 1.9 |
| Drawer | EnergyAction (Ours) | <ins>58.0</ins> ± 3.0 | <ins>91.0</ins> ± 1.1 | **92.0** ± 0.9 |
| Drawer | **EnergyBimanual (Ours)** | **83.0** ± 2.6 | **98.0** ± 1.5 | <ins>90.0</ins> ± 1.6 |
| Fridge | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Fridge | RVT-LF | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Fridge | PerAct-LF | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.0 ± 0.3 |
| Fridge | PerAct2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 7.0 ± 0.0 |
| Fridge | DP3 | 2.6 ± 1.4 | 4.6 ± 1.9 | 5.5 ± 1.5 |
| Fridge | KStarDiffuser | 1.4 ± 1.2 | 6.0 ± 2.3 | 9.5 ± 0.8 |
| Fridge | AnyBimanual | 0.9 ± 0.8 | 5.0 ± 2.1 | 13.0 ± 2.0 |
| Fridge | π₀-keypose | 1.2 ± 1.0 | 10.0 ± 2.9 | 20.0 ± 2.3 |
| Fridge | 3DFA | 10.3 ± 1.8 | 15.0 ± 2.1 | 49.0 ± 2.3 |
| Fridge | EnergyAction (Ours) | <ins>28.5</ins> ± 2.5 | <ins>38.0</ins> ± 2.8 | <ins>50.0</ins> ± 8.5 |
| Fridge | **EnergyBimanual (Ours)** | **57.0** ± 3.2 | **75.0** ± 2.9 | **83.0** ± 2.5 |
| Handover | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Handover | RVT-LF | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.7 ± 0.6 |
| Handover | PerAct-LF | 0.1 ± 0.1 | 0.2 ± 0.2 | 0.3 ± 0.3 |
| Handover | PerAct2 | 0.9 ± 0.6 | 1.0 ± 0.8 | 17.3 ± 0.6 |
| Handover | DP3 | 1.8 ± 1.3 | 2.6 ± 1.7 | 3.2 ± 1.2 |
| Handover | KStarDiffuser | 5.5 ± 2.2 | 5.6 ± 2.6 | 5.8 ± 0.6 |
| Handover | AnyBimanual | 5.5 ± 2.3 | 6.7 ± 2.5 | 7.0 ± 2.5 |
| Handover | π₀-keypose | 0.8 ± 0.7 | 0.9 ± 0.8 | 1.0 ± 1.6 |
| Handover | 3DFA | 8.7 ± 1.5 | 18.0 ± 2.4 | 43.0 ± 1.6 |
| Handover | EnergyAction (Ours) | <ins>14.5</ins> ± 2.1 | **43.4** ± 3.0 | <ins>68.0</ins> ± 7.0 |
| Handover | **EnergyBimanual (Ours)** | **16.0** ± 2.2 | <ins>31.0</ins> ± 2.7 | **70.0** ± 3.1 |
| Pick Laptop | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Pick Laptop | RVT-LF | 0.0 ± 0.0 | 0.3 ± 0.6 | 1.0 ± 1.0 |
| Pick Laptop | PerAct-LF | 0.0 ± 0.0 | 0.0 ± 0.0 | 7.0 ± 2.7 |
| Pick Laptop | PerAct2 | 0.9 ± 0.9 | 1.0 ± 0.2 | 3.0 ± 0.6 |
| Pick Laptop | DP3 | 1.5 ± 1.1 | 2.2 ± 1.5 | 2.7 ± 2.9 |
| Pick Laptop | KStarDiffuser | 3.6 ± 1.8 | 14.0 ± 3.5 | 17.0 ± 2.0 |
| Pick Laptop | AnyBimanual | 3.8 ± 1.7 | 3.9 ± 1.9 | 4.0 ± 2.3 |
| Pick Laptop | π₀-keypose | 2.9 ± 1.5 | <ins>16.0</ins> ± 3.6 | 22.0 ± 1.3 |
| Pick Laptop | 3DFA | <ins>13.7</ins> ± 1.9 | 14.0 ± 2.0 | 29.0 ± 1.5 |
| Pick Laptop | EnergyAction (Ours) | **15.8** ± 2.0 | **19.2** ± 2.3 | <ins>43.5</ins> ± 8.7 |
| Pick Laptop | **EnergyBimanual (Ours)** | 11.0 ± 1.9 | 15.0 ± 2.2 | **45.0** ± 3.0 |
| Straighten | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Straighten | RVT-LF | 0.0 ± 0.0 | 0.3 ± 0.6 | 0.7 ± 0.6 |
| Straighten | PerAct-LF | 1.2 ± 1.0 | 1.2 ± 0.9 | 4.3 ± 3.1 |
| Straighten | PerAct2 | 1.3 ± 1.0 | 1.3 ± 0.4 | 6.0 ± 0.7 |
| Straighten | DP3 | 1.1 ± 0.9 | 1.7 ± 1.1 | 2.0 ± 1.1 |
| Straighten | KStarDiffuser | 0.3 ± 0.2 | 0.4 ± 0.1 | 0.5 ± 0.4 |
| Straighten | AnyBimanual | 1.8 ± 1.2 | 12.0 ± 3.1 | 17.0 ± 2.9 |
| Straighten | π₀-keypose | 5.7 ± 1.2 | 5.8 ± 1.5 | 6.0 ± 1.0 |
| Straighten | 3DFA | 8.7 ± 1.4 | 8.8 ± 1.7 | 9.0 ± 1.1 |
| Straighten | EnergyAction (Ours) | <ins>33.3</ins> ± 2.7 | <ins>34.2</ins> ± 2.4 | **46.8** ± 3.2 |
| Straighten | **EnergyBimanual (Ours)** | **43.0** ± 3.3 | **35.0** ± 2.8 | <ins>34.0</ins> ± 2.6 |
| Sweep Dust | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Sweep Dust | RVT-LF | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Sweep Dust | PerAct-LF | 3.0 ± 1.6 | 9.1 ± 2.7 | 22.0 ± 0.6 |
| Sweep Dust | PerAct2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 25.0 ± 1.5 |
| Sweep Dust | DP3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Sweep Dust | KStarDiffuser | 18.9 ± 3.1 | 76.3 ± 5.2 | 83.0 ± 4.4 |
| Sweep Dust | AnyBimanual | 28.6 ± 4.8 | 42.7 ± 4.2 | 43.0 ± 2.2 |
| Sweep Dust | π₀-keypose | 0.7 ± 0.6 | 0.8 ± 0.7 | 1.0 ± 0.8 |
| Sweep Dust | 3DFA | 18.7 ± 2.0 | 18.8 ± 2.2 | 19.0 ± 1.4 |
| Sweep Dust | EnergyAction (Ours) | <ins>71.3</ins> ± 2.8 | <ins>95.2</ins> ± 1.4 | **97.5** ± 0.6 |
| Sweep Dust | **EnergyBimanual (Ours)** | **88.0** ± 2.4 | **96.0** ± 1.3 | <ins>95.0</ins> ± 1.7 |
| Lift Tray | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Lift Tray | RVT-LF | 0.0 ± 0.0 | 0.0 ± 0.0 | 4.0 ± 1.0 |
| Lift Tray | PerAct-LF | 0.4 ± 0.3 | 0.8 ± 0.6 | 6.0 ± 0.0 |
| Lift Tray | PerAct2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 4.0 ± 1.6 |
| Lift Tray | DP3 | 3.8 ± 1.4 | 6.7 ± 1.8 | 8.0 ± 1.7 |
| Lift Tray | KStarDiffuser | 3.8 ± 1.7 | 11.7 ± 2.8 | 12.0 ± 1.9 |
| Lift Tray | AnyBimanual | 1.0 ± 0.7 | 8.0 ± 2.2 | 9.0 ± 2.3 |
| Lift Tray | π₀-keypose | 3.9 ± 1.6 | 22.0 ± 3.2 | 27.0 ± 1.7 |
| Lift Tray | 3DFA | 21.3 ± 1.5 | 38.7 ± 1.8 | 39.0 ± 1.8 |
| Lift Tray | EnergyAction (Ours) | <ins>45.0</ins> ± 2.3 | <ins>55.0</ins> ± 2.6 | <ins>94.0</ins> ± 1.8 |
| Lift Tray | **EnergyBimanual (Ours)** | **47.0** ± 2.4 | **83.0** ± 2.1 | **95.0** ± 1.5 |
| Handover (e) | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Handover (e) | RVT-LF | 0.0 ± 0.0 | 1.0 ± 1.0 | 3.0 ± 0.0 |
| Handover (e) | PerAct-LF | 2.8 ± 1.1 | 3.0 ± 1.2 | 3.3 ± 0.6 |
| Handover (e) | PerAct2 | 5.0 ± 1.7 | 5.3 ± 2.1 | 22.0 ± 1.0 |
| Handover (e) | DP3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Handover (e) | KStarDiffuser | 15.8 ± 3.2 | 22.0 ± 3.7 | 23.7 ± 0.6 |
| Handover (e) | AnyBimanual | 9.7 ± 2.0 | 11.0 ± 2.4 | 31.0 ± 2.3 |
| Handover (e) | π₀-keypose | 16.2 ± 2.9 | 32.0 ± 3.8 | 37.0 ± 1.8 |
| Handover (e) | 3DFA | 21.0 ± 1.4 | 48.7 ± 2.0 | 49.0 ± 1.7 |
| Handover (e) | EnergyAction (Ours) | **68.0** ± 2.5 | <ins>78.6</ins> ± 2.8 | <ins>89.8</ins> ± 2.8 |
| Handover (e) | **EnergyBimanual (Ours)** | <ins>66.0</ins> ± 2.7 | **91.0** ± 1.6 | **92.0** ± 1.8 |
| Take Tray | ACT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Take Tray | RVT-LF | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.0 ± 0.0 |
| Take Tray | PerAct-LF | 0.6 ± 0.4 | 0.6 ± 0.5 | 1.0 ± 0.0 |
| Take Tray | PerAct2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Take Tray | DP3 | 3.1 ± 1.2 | 5.6 ± 1.7 | 6.5 ± 1.4 |
| Take Tray | KStarDiffuser | 1.5 ± 0.9 | 6.4 ± 1.8 | 6.7 ± 1.9 |
| Take Tray | AnyBimanual | 2.8 ± 1.0 | 8.0 ± 2.1 | 9.0 ± 2.2 |
| Take Tray | π₀-keypose | 1.2 ± 0.8 | 9.7 ± 2.0 | 10.0 ± 1.2 |
| Take Tray | 3DFA | 11.1 ± 1.1 | 12.7 ± 1.4 | 13.0 ± 1.2 |
| Take Tray | EnergyAction (Ours) | **42.8** ± 2.1 | <ins>88.8</ins> ± 2.5 | <ins>90.0</ins> ± 2.2 |
| Take Tray | **EnergyBimanual (Ours)** | <ins>34.0</ins> ± 2.0 | **92.0** ± 1.7 | **94.0** ± 1.4 |

</details>

**Table II. RoboTwin 2.0.** Each dual-arm baseline is followed by the EnergyBimanual composition of two single-arm policies with the same backbone. Bold marks the higher mean within each pair. With 20 demonstrations per task, the six-task average for π₀ rises from 43.7% to 63.8% under composition.

| Method | 5 demos | 10 demos | 20 demos |
| --- | ---: | ---: | ---: |
| DP | 2.0 ± 0.5 | 9.2 ± 1.2 | 19.0 ± 1.6 |
| DP + DP | **4.7** ± 0.9 | **13.2** ± 1.6 | **24.7** ± 2.4 |
| DP3 [26] | 17.0 ± 2.0 | 32.7 ± 3.0 | 40.8 ± 2.7 |
| DP3 + DP3 | **24.3** ± 2.5 | **37.2** ± 2.9 | **47.0** ± 3.2 |
| π₀ | 16.3 ± 1.7 | 21.5 ± 2.0 | 43.7 ± 3.0 |
| π₀ + π₀ | **26.7** ± 2.2 | **43.3** ± 2.9 | **63.8** ± 3.0 |
| π₀.₅ | 43.0 ± 2.8 | 52.3 ± 2.8 | 74.7 ± 2.5 |
| π₀.₅ + π₀.₅ | **50.8** ± 2.8 | **62.7** ± 3.0 | **80.0** ± 2.2 |

<details>
<summary>Per-task results for all 6 RoboTwin 2.0 tasks</summary>

| Task | Method | 5 demos | 10 demos | 20 demos |
| --- | --- | ---: | ---: | ---: |
| Place Burger Fries | DP | 0.0 ± 0.0 | 6.0 ± 1.4 | 21.0 ± 3.0 |
| Place Burger Fries | DP + DP | **3.0** ± 1.2 | **7.0** ± 1.8 | **28.0** ± 3.5 |
| Place Burger Fries | DP3 | 14.0 ± 2.4 | **49.0** ± 4.0 | 53.0 ± 3.7 |
| Place Burger Fries | DP3 + DP3 | **33.0** ± 3.5 | **49.0** ± 4.1 | **57.0** ± 3.8 |
| Place Burger Fries | π₀ | 6.0 ± 1.5 | 8.0 ± 1.8 | 32.0 ± 3.4 |
| Place Burger Fries | π₀ + π₀ | **31.0** ± 3.2 | **51.0** ± 3.8 | **69.0** ± 3.4 |
| Place Burger Fries | π₀.₅ | **59.0** ± 3.8 | **69.0** ± 3.0 | 76.0 ± 2.6 |
| Place Burger Fries | π₀.₅ + π₀.₅ | 57.0 ± 3.2 | 64.0 ± 3.4 | **83.0** ± 2.5 |
| Grab Roller | DP | 11.0 ± 2.1 | 44.0 ± 3.6 | **81.0** ± 2.4 |
| Grab Roller | DP + DP | **19.0** ± 2.7 | **57.0** ± 3.9 | 80.0 ± 2.8 |
| Grab Roller | DP3 | 61.0 ± 4.2 | 64.0 ± 3.8 | **92.0** ± 2.1 |
| Grab Roller | DP3 + DP3 | **66.0** ± 3.9 | **84.0** ± 2.7 | 90.0 ± 2.5 |
| Grab Roller | π₀ | 67.0 ± 3.6 | 77.0 ± 3.1 | 94.0 ± 2.0 |
| Grab Roller | π₀ + π₀ | **78.0** ± 3.0 | **84.0** ± 2.9 | **96.0** ± 1.5 |
| Grab Roller | π₀.₅ | 92.0 ± 2.0 | 93.0 ± 1.7 | 99.0 ± 0.8 |
| Grab Roller | π₀.₅ + π₀.₅ | **93.0** ± 1.8 | **94.0** ± 1.3 | **100.0** ± 0.0 |
| Place Bread Skillet | DP | **1.0** ± 0.6 | 2.0 ± 0.9 | 2.0 ± 1.1 |
| Place Bread Skillet | DP + DP | 0.0 ± 0.0 | **4.0** ± 1.0 | **4.0** ± 1.3 |
| Place Bread Skillet | DP3 | **2.0** ± 0.8 | 3.0 ± 1.0 | 7.0 ± 1.5 |
| Place Bread Skillet | DP3 + DP3 | 1.0 ± 0.5 | **9.0** ± 1.7 | **17.0** ± 2.4 |
| Place Bread Skillet | π₀ | 5.0 ± 1.2 | 16.0 ± 2.4 | 40.0 ± 3.3 |
| Place Bread Skillet | π₀ + π₀ | **5.0** ± 1.1 | **18.0** ± 2.0 | **45.0** ± 3.2 |
| Place Bread Skillet | π₀.₅ | 21.0 ± 2.7 | 40.0 ± 3.3 | 54.0 ± 3.5 |
| Place Bread Skillet | π₀.₅ + π₀.₅ | **26.0** ± 2.6 | **45.0** ± 3.1 | **67.0** ± 2.8 |
| Place Can Basket | DP | 0.0 ± 0.0 | 2.0 ± 0.8 | 1.0 ± 0.7 |
| Place Can Basket | DP + DP | **6.0** ± 1.5 | **9.0** ± 2.0 | **21.0** ± 3.2 |
| Place Can Basket | DP3 | 20.0 ± 3.0 | **37.0** ± 3.6 | 43.0 ± 3.2 |
| Place Can Basket | DP3 + DP3 | **22.0** ± 3.1 | 29.0 ± 3.5 | **51.0** ± 4.0 |
| Place Can Basket | π₀ | 13.0 ± 2.1 | **18.0** ± 2.5 | 31.0 ± 3.0 |
| Place Can Basket | π₀ + π₀ | **18.0** ± 2.4 | 16.0 ± 2.1 | **36.0** ± 3.0 |
| Place Can Basket | π₀.₅ | 10.0 ± 1.9 | 42.0 ± 3.4 | **67.0** ± 2.8 |
| Place Can Basket | π₀.₅ + π₀.₅ | **43.0** ± 3.0 | **55.0** ± 3.4 | **67.0** ± 2.9 |
| Place Cans Plasticbox | DP | **0.0** ± 0.0 | **1.0** ± 0.5 | **6.0** ± 1.5 |
| Place Cans Plasticbox | DP + DP | **0.0** ± 0.0 | 0.0 ± 0.0 | 5.0 ± 1.4 |
| Place Cans Plasticbox | DP3 | 4.0 ± 1.1 | 13.0 ± 2.3 | 16.0 ± 2.8 |
| Place Cans Plasticbox | DP3 + DP3 | **15.0** ± 2.3 | **18.0** ± 2.6 | **31.0** ± 3.2 |
| Place Cans Plasticbox | π₀ | 2.0 ± 0.8 | 8.0 ± 1.6 | 34.0 ± 3.3 |
| Place Cans Plasticbox | π₀ + π₀ | **11.0** ± 1.7 | **55.0** ± 3.8 | **82.0** ± 3.0 |
| Place Cans Plasticbox | π₀.₅ | **45.0** ± 3.4 | 37.0 ± 3.1 | 92.0 ± 1.8 |
| Place Cans Plasticbox | π₀.₅ + π₀.₅ | 40.0 ± 3.0 | **66.0** ± 3.4 | **97.0** ± 1.2 |
| Put Object Cabinet | DP | **0.0** ± 0.0 | 0.0 ± 0.0 | 3.0 ± 1.1 |
| Put Object Cabinet | DP + DP | **0.0** ± 0.0 | **2.0** ± 0.9 | **10.0** ± 2.0 |
| Put Object Cabinet | DP3 | 1.0 ± 0.7 | 30.0 ± 3.5 | 34.0 ± 3.0 |
| Put Object Cabinet | DP3 + DP3 | **9.0** ± 1.7 | **34.0** ± 3.0 | **36.0** ± 3.3 |
| Put Object Cabinet | π₀ | 5.0 ± 1.0 | 2.0 ± 0.7 | 31.0 ± 3.1 |
| Put Object Cabinet | π₀ + π₀ | **17.0** ± 2.0 | **36.0** ± 3.0 | **55.0** ± 3.6 |
| Put Object Cabinet | π₀.₅ | 31.0 ± 2.7 | 33.0 ± 2.5 | 60.0 ± 3.3 |
| Put Object Cabinet | π₀.₅ + π₀.₅ | **46.0** ± 3.2 | **52.0** ± 3.3 | **66.0** ± 3.5 |

</details>

<sub>Note on Table I. While preparing our code for release, we noticed that Table I still reported earlier results for RVT-LF [49], an external baseline used solely for comparison. We updated only that row in the final manuscript we submitted to TPAMI. The EnergyBimanual results and the paper’s conclusions are unchanged.</sub>

### Bimanual RLBench

Each command evaluates one EnergyBimanual checkpoint on all 13 tasks with a single seed. To run one task, replace `all` with its name, for example `bimanual_push_box`.

**5 demonstrations per task**

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py rlbench \
  --method energybimanual --demos 5 --task all --seed 7
```

**10 demonstrations per task**

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py rlbench \
  --method energybimanual --demos 10 --task all --seed 7
```

**20 demonstrations per task**

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py rlbench \
  --method energybimanual --demos 20 --task all --seed 8
```

### RoboTwin 2.0

The examples run DP3 + DP3 on `grab_roller` and π₀ + π₀ on `place_burger_fries`. Use `--task all` to run all six tasks for either policy.

**5 demonstrations per task**

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py robotwin \
  --method dp3 --demos 5 --task grab_roller --seed 0

CUDA_VISIBLE_DEVICES=1 python evaluate.py robotwin \
  --method pi0 --demos 5 --task place_burger_fries --seed 0
```

**10 demonstrations per task**

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py robotwin \
  --method dp3 --demos 10 --task grab_roller --seed 0

CUDA_VISIBLE_DEVICES=1 python evaluate.py robotwin \
  --method pi0 --demos 10 --task place_burger_fries --seed 0
```

**20 demonstrations per task**

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py robotwin \
  --method dp3 --demos 20 --task grab_roller --seed 0

CUDA_VISIBLE_DEVICES=1 python evaluate.py robotwin \
  --method pi0 --demos 20 --task place_burger_fries --seed 0
```

The optional ALOHA patch records and skips scene seeds when the expert planner cannot find a target.

```bash
git apply --check patches/aloha-expert-seeds.patch
git apply patches/aloha-expert-seeds.patch
```

**Note.** Due to a bug in RLBench2, some tasks may return no result during multi-task evaluation. Rerunning the affected tasks can resolve this issue. Some tasks may therefore have been evaluated more than once. We report the mean and standard deviation of the resulting success rates. For the journal version, we reevaluated the checkpoint used in the conference paper over multiple runs, using more random seeds than in the original evaluation.

## 🗂️ Project Structure

```text
evaluate.py                  Evaluation entry point
rlbench2/                    RLBench policies and evaluator
robotwin/                    RoboTwin policies, tasks and evaluator
requirements/                Policy dependencies
patches/                     Optional ALOHA expert patch
checkpoints/                 Model weights (separate download)
CHECKSUMS.sha256             Checkpoint checksums
licenses/                    Third-party licenses
```

## 🙏 Acknowledgement

We thank the PerAct² and RoboTwin teams for their simulators, tasks and evaluation assets. The policy implementations build on the work of the 3D FlowMatch Actor, Diffusion Policy, 3D Diffusion Policy and OpenPI authors. [PerAct²](https://bimanual.github.io/) · [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) · [3D FlowMatch Actor](https://github.com/nickgkan/3d_flowmatch_actor) · [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) · [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) · [OpenPI](https://github.com/Physical-Intelligence/openpi)

<a name="manuscript-citation"></a>

## 📚 Citation

```bibtex
@misc{guan2026energybimanual,
  title  = {{EnergyBimanual}: A Unified Energy Framework for Unimanual-to-Bimanual Policy Composition},
  author = {Guan, Weili and Song, Mingchen and Deng, Xiang and Wei, Jie and Jiang, Dongmei and Nie, Liqiang},
  year   = {2026},
  note   = {Manuscript}
}
```
