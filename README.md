<div align="center">

# GroundingVLN: Reasoning and Acting with Grounding for Vision-Language Navigation

<p align="center">
  <a href="https://teacher-tom.github.io/GroundingVLN/"><img src="https://img.shields.io/badge/Project_Page-GroundingVLN-2EA44F?style=flat&amp;labelColor=555555" alt="Project Page"></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2609.18581"><img src="https://img.shields.io/badge/arXiv-2609.18581-B31B1B?style=flat&amp;labelColor=555555&amp;logo=arxiv&amp;logoColor=white" alt="Paper on arXiv"></a>
  &nbsp;
  <a href="https://huggingface.co/TeacherTom/GroundingVLN_checkpoints"><img src="https://img.shields.io/badge/Hugging_Face-Model-FFD21E?style=flat&amp;labelColor=555555&amp;logo=huggingface" alt="Model on Hugging Face"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/TeacherTom/GroundingCotVLN-188K"><img src="https://img.shields.io/badge/Hugging_Face-Dataset-FFD21E?style=flat&amp;labelColor=555555&amp;logo=huggingface" alt="Dataset on Hugging Face"></a>
  &nbsp;
  <a href="https://teacher-tom.github.io/GroundingVLN/#demos"><img src="https://img.shields.io/badge/Demo-Navigation_Replays-FFD63A?style=flat&amp;labelColor=555555" alt="Navigation Demos"></a>
</p>

<p align="center"><strong>ICLR 2027</strong></p>

<p align="center">
  <a href="https://teacher-tom.github.io/GroundingVLN/#real"><img src="assets/teaser.webp" width="800" alt="A robot follows three pixel goals through a doorway, along a hallway and into the kitchen toward the microwave."></a>
</p>

</div>

## 💡 Introduction

**GroundingVLN** connects language instructions to motion through **visual grounding**. Given “Walk to the microwave,” the model tracks landmarks across views and selects a point on the floor near the appliance. A geometric planner turns that **pixel goal** into a sequence of movements.

We train the model on **GroundingCotVLN-188K** and use **Grounded and Execution-Aware Reinforcement Learning (GEAR)** to reward reachable goals that advance the agent along the instructed route.

## 📦 Data

### GroundingCotVLN-188K

Sign in to Hugging Face and request access to [GroundingCotVLN-188K](https://huggingface.co/datasets/TeacherTom/GroundingCotVLN-188K). Each example pairs a visual observation and navigation history with grounded reasoning and an action.

| Split | Navigation decisions |
| --- | ---: |
| R2R train | 73,914 |
| RxR train | 114,491 |
| **Total training examples** | **188,405** |
| R2R val_unseen | 12,906 |

### R2R-CE and RxR-CE

For closed-loop evaluation, prepare the benchmark episodes (`.json` or `.json.gz`) and matching Habitat scenes. You can skip the training examples and image archives if you only want to evaluate a checkpoint.

```text
data/
├── episodes/
│   ├── r2r.json.gz
│   └── rxr.json.gz
└── scenes/
    └── <scene_id>/
        ├── <scene_id>.glb
        └── <scene_id>.navmesh
```

## 📊 Evaluation

### 1. Set up the environment

Run the commands from the repository root on Linux with a CUDA-capable GPU and EGL support. Install [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) and the simulation dependencies in one environment and [vLLM](https://github.com/vllm-project/vllm) in another.

For local inference, request access to the [GroundingVLN checkpoint on Hugging Face](https://huggingface.co/TeacherTom/GroundingVLN_checkpoints). Once approved, download the checkpoint and set `MODEL` to its local directory.

```bash
conda create -n groundingvln-sim python=3.9 -y
conda activate groundingvln-sim
conda install -c conda-forge -c aihabitat habitat-sim=0.3.3 headless withbullet -y
python -m pip install -e '.[simulation]'

conda create -n groundingvln-inference python=3.11 -y
conda run -n groundingvln-inference python -m pip install vllm==0.26.0
export VLLM="$(conda run -n groundingvln-inference which vllm)"
export MODEL=/path/to/groundingvln-checkpoint
```

Keep `groundingvln-sim` active. To use an existing navigation server, replace `--model "$MODEL" --vllm "$VLLM"` with `--base-url http://127.0.0.1:8000/v1 --model-name groundingvln`. The evaluator shuts down services it starts.

Install the dependencies for your chosen executor.

**RTAB-Map (default)** estimates pose from RGB-D observations and builds a local map. Install RTAB-Map core and utilite, OpenCV, PCL, nlohmann-json, CMake and a C++17 compiler. Build the [RGB-D service](native/rtabmap_rgbd_server/README.md) against your RTAB-Map installation. We tested version 0.23.11.

```bash
export RTABMAP_PREFIX=/path/to/rtabmap/install
cmake -S native/rtabmap_rgbd_server -B build/rtabmap \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$RTABMAP_PREFIX"
cmake --build build/rtabmap --parallel
```

**Habitat SPF** uses simulator pose and the scene NavMesh to follow predicted pixel goals. Install [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) from a compatible checkout.

```bash
python -m pip install -e /path/to/habitat-lab/habitat-lab
```

### 2. Load an existing instruction cache

The [bundled index](src/groundingvln/configs/decompositions/reviewed.json) covers 1,839 R2R-CE `val_unseen` instructions. The evaluator loads it automatically when you omit `--decomposition-cache`. You can skip the API setup for these instructions.

To use a [downloaded cache](https://huggingface.co/datasets/TeacherTom/GroundingCotVLN-188K/tree/main/decompositions), add one of the following options to the evaluation command.

| Local setup | Evaluation option |
| --- | --- |
| Save `reviewed.json` in `cache/` | `--decomposition-cache cache/reviewed.json` |
| Extract `r2r_val_unseen.zip` into `cache/` | `--decomposition-cache cache` |

A custom cache replaces the bundled index. The evaluator checks every selected instruction before starting navigation. Missing or mismatched entries stop the run.

### 3. Decompose instructions in batches with an external API

For instructions outside the existing cache, configure a separate text model with an OpenAI-compatible Chat Completions endpoint. Only the preparation command calls this API. The navigation model reads the resulting cache.

```bash
export GROUNDINGVLN_DECOMPOSITION_BASE_URL="https://your-provider.example/v1"
export GROUNDINGVLN_DECOMPOSITION_MODEL="your-text-model"
# If your provider requires a key, enter it without echoing it to the terminal.
read -rsp "API key: " GROUNDINGVLN_DECOMPOSITION_API_KEY
export GROUNDINGVLN_DECOMPOSITION_API_KEY
```

Generate the cache for the split you plan to evaluate. The following example selects English RxR-CE episodes.

```bash
python -m groundingvln.decompose generate \
  --task rxr --split val_unseen --language en-IN,en-US \
  --dataset data/episodes/rxr.json.gz --workers 4 --output cache/rxr
```

To generate a fresh R2R-CE cache, run the following command and add `--decomposition-cache cache/r2r` to the R2R-CE evaluation command.

```bash
python -m groundingvln.decompose generate \
  --task r2r --split val_unseen \
  --dataset data/episodes/r2r.json.gz --workers 4 --output cache/r2r
```

Rerunning a command reuses valid entries. Keep the task, split and language selection consistent between preparation and evaluation.

### 4. Evaluate R2R-CE or RxR-CE

**R2R-CE with RTAB-Map** uses the bundled instruction cache.

```bash
python -m groundingvln.evaluate \
  --task r2r --split val_unseen --executor rtabmap \
  --dataset data/episodes/r2r.json.gz --scenes data/scenes \
  --model "$MODEL" --vllm "$VLLM" \
  --rtabmap-bin build/rtabmap/rtabmap_rgbd_server --rtabmap-lib "$RTABMAP_PREFIX/lib" \
  --full --workers 2 --output outputs/r2r-rtabmap
```

**RxR-CE with Habitat SPF** uses the English instruction cache prepared above.

```bash
python -m groundingvln.evaluate \
  --task rxr --split val_unseen --language en-IN,en-US --executor spf \
  --dataset data/episodes/rxr.json.gz --scenes data/scenes \
  --decomposition-cache cache/rxr \
  --model "$MODEL" --vllm "$VLLM" \
  --full --workers 2 --output outputs/rxr-spf
```

Both benchmarks support both executors. For SPF, use `--executor spf` and omit the two `--rtabmap-*` options. For RTAB-Map, use `--executor rtabmap` and include both options from the first example. To evaluate all RxR-CE languages, omit `--language` during both cache generation and evaluation.

For a quick check, replace `--full` with `--sample 1`. Use a fresh output directory for each run. Aggregate results are saved in `summary.json`.

## 📝 Annotation

We are preparing the data annotation code for release. It will be available soon.

## 🏋️ Training

We are preparing the supervised fine-tuning and GEAR reinforcement learning code for release. It will be available soon.

## 🎬 Demo

[Watch the navigation replays](https://teacher-tom.github.io/GroundingVLN/#demos) to follow the agent from the kitchen to the bedroom. The panorama highlights the sink, the oven and the next pixel goal. The map shows how the route unfolds.

<p align="center">
  <a href="https://teacher-tom.github.io/GroundingVLN/#demos"><img src="assets/demo.webp" width="600" alt="Open the navigation replay showing grounded landmarks, a floor target and the route through the kitchen."></a>
</p>

To preview the overlay on your own panorama without a GPU or checkpoint, replay the [synthetic decision](examples/decision.txt). This example uses fixed coordinates.

```bash
python -m pip install -e .
python -m groundingvln.infer --response examples/decision.txt \
  --image panorama.png --instruction "Walk to the doorway." --output outputs/replay
```

---

## 📜 Citation

```bibtex
@misc{li2026groundingvlnreasoningactinggrounding,
  title={GroundingVLN: Reasoning and Acting with Grounding for Vision-Language Navigation},
  author={Kailing Li and Yu Han and Tianwen Qian and Yuqian Fu and Jingyu Gong and Jiangming Shi and Xiaoling Wang},
  year={2026},
  eprint={2609.18581},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2609.18581},
}
```
