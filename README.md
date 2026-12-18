# GroundingVLN

**Reasoning and Acting with Grounding for Vision-Language Navigation** · ICLR 2027

[Project page](https://teacher-tom.github.io/GroundingVLN/) · [Paper on arXiv](https://arxiv.org/abs/2609.18581) · [Navigation demos](https://teacher-tom.github.io/GroundingVLN/#demos)

> **We will release the full GroundingVLN code in this repository soon.**

GroundingVLN follows natural language instructions by locating landmarks in the camera view and choosing where to move next. For example, given “Walk by the sink and oven,” it identifies both appliances and selects a pixel on the floor between them. A geometric planner uses depth information to guide the agent toward that point.

We train the model with Grounded and Execution-Aware Reinforcement Learning (GEAR), which rewards reachable goals that advance the agent along the instructed route.
