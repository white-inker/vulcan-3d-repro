# VULCAN: Tool-Augmented Multi Agents for Iterative 3D Object Arrangement (Independent Reproduction)

**Independent reproduction** of the CVPR 2025 paper by Kuang et al. (Stanford / Google / NYU).

This is a research implementation built from scratch for an undergraduate SRTP (Student Research Training Program) project. It is **not** the official code release from the authors.

Project page (official): [vulcan-3d.github.io](https://vulcan-3d.github.io)

---

## Demo

instruction: Move the cup onto the rug.

![demo1](./asset/demo1.png)

instruction: Move the cup onto the rug and move donut onto the floor.

![demo2](./asset/demo2.png)

## What this project does

Given a 3D scene in Blender and a natural-language instruction (e.g. "move the pillow onto the table"), the system edits the scene step by step — moving one object at a time — while maintaining physical plausibility (no collisions, no floating objects).

The approach uses three specialized LLM agents:

| Agent | Role                                                                                                                                 |
|-------|--------------------------------------------------------------------------------------------------------------------------------------|
| **Planner** | Sees the history of rendered images and past edits. Produces a single-step instruction and a target 2D pixel coordinate.             |
| **Executor** | Runs a ReAct loop: calls visual probing tools on the 3D scene, then outputs symbolic constraints for a gradient-based solver.        |
| **Evaluator** | 3 or more independent instances score each result on a terrible→excellent scale. The step is accepted only if consensus is positive. |

Failed steps trigger **adaptive backtracking** (anchor depth halved, scene restored to earlier snapshot), inspired by AIMD in TCP congestion control.


## Differences from the paper

This is an independent reproduction. Known differences:

1. The paper uses Gemini-2.5-pro; our implementation uses OpenAI-compatible API endpoints (tested with GPT-4/5 series).
2. The paper does not publicly release its scene files; we use our own test scenes.
3. "Structural object" identification heuristics (for collision ignore lists) were inferred rather than taken from a specification.
4. An engineering fallback mechanism (`ExecutorFallbackBuilder`) is available for when the Executor produces invalid constraint output — this is a deviation from the pure paper algorithm and is recorded in `summary.json` as a deviation when used.

## Architecture

```
run_vulcan.py (entry point)
  ├── Launches Blender as a subprocess with the MCP server (addon.py)
  └── M2Orchestrator.run()
        ├── PlannerAgent    → 2D plan from history images + instruction
        ├── ExecutorAgent   → ReAct loop → symbolic constraints
        ├── BlenderMCPClient → TCP socket calls to Blender
        ├── Constraint Solver (AdamW, 800 iters, collision-free filtering)
        └── EvaluatorAgent × 3 → vote on result quality
```

Invariants:
- Only one object moves per step
- The Executor never writes Blender scripts — it outputs constraints that a gradient optimizer solves
- All 2D coordinates are normalized to [0,1] relative to the image frame (x=0 left, y=0 up)
- The system records all deviations from the pure paper algorithm in `summary.json`

## Constraint types

7 constraint types are implemented (see paper §9.2 for mathematical definitions):

`CloseToPix` · `Contact` · `NoOverhang` · `Distance` · `FaceTo` · `BackTo` · `Rotate`

The solver uses finite-difference gradients (the loss functions contain non-smooth ReLU/min/max), optimizing `[dx, dy, dz, dyaw]` with AdamW. Only yaw rotation is optimized; pitch and roll are fixed.

## Physical validation

- **Collision detection**: Solidify → Remesh (VOXEL) → Boolean INTERSECT → BMesh volume calculation. A collision is flagged if intersection volume > 0.01.
- **Floating detection**: Ray cast downward from the bottom-center of each bounding box (0.01m tolerance). Only *newly* floating objects (vs. the initial scene baseline) count as failures.

## Quick start

```bash
pip install -r requirements.txt

# Run with a config and task
python src/run_vulcan.py --config config/settings.yaml --task tasks/task1.json

# Check configuration without running
python src/run_vulcan.py --config config/settings.yaml --check-entry

# Run with an already-running Blender MCP (skip auto-launch)
python src/run_vulcan.py --config config/settings.yaml --no-launch-blender
```

## Configuration

Copy the sample config and edit it:

```bash
cp config/settings_sample.yaml config/settings.yaml
```

Key settings:

```yaml
model:
  base_url: "https://api.openai.com/v1"   # OpenAI-compatible endpoint
  api_key: "YOUR_API_KEY"
  planner_model: "gpt-4.1"
  executor_model: "gpt-4.1"
  evaluator_model: "gpt-4.1"

search:
  max_steps: 6
  attempts_per_step: 4
  evaluators_per_step: 3
  enable_executor_fallback: false          # engineering fallback for invalid Executor output

solver:
  sigma_pix: 0.2                           # Gaussian perturbation stddev
  tau: 0.1                                 # error threshold for candidate rejection
  samples: 16                              # perturbed coordinate samples
```

## Output structure

Each run produces under `runs/<task_id>_<timestamp>/`:

```
config.snapshot.yaml          # frozen config copy
summary.json                  # final state, step counts, collision/floating counts, deviations
initial_render.png
NNN_step_XX_visit_YY/         # per-step directories
  planner_output.json         # raw Planner response
  executor_round_*.json       # raw Executor tool calls & output per round
  constraints.json            # final constraint set
  attempt_*.png               # attempt renders with transition visualization
  evaluator_output_*.json      # per-Evaluator verdicts
  accepted.png                # accepted result
```

## Tasks

Tasks are JSON files under `tasks/`:

```json
{
  "task_id": "task1",
  "mode": "general",
  "blender_file": "tasks/resources/test1.blend",
  "instruction": "Move the Pillow onto the Table-top.",
  "max_steps": 4
}
```

Two modes:
- `general` — single high-level instruction, Planner decomposes into steps
- `per_step` — pre-defined step-by-step instructions with `per_step_instructions` array

## Visual probing tools (MCP)

The Executor has access to 5 tools via TCP calls to Blender:

| Tool | Description |
|------|-------------|
| `list_all_object_in_view` | Cast grid of rays, return all visible objects |
| `list_objects_in_area` | Cast rays in a normalized image sub-region |
| `ray_probe` | Cast a single ray at pixel coordinates, return hit point + normal + object name |
| `ray_probe_for_plane` | Like ray_probe, but also extracts the coplanar surface via BFS (cosine threshold 0.95) |
| `render_with_highlight` | Render the scene with a specific object highlighted |

`max_distance` is floored at 100m to prevent LLMs from passing too-short ray distances.

## Solver details

From `addon.py`:

- **Parameterization**: `[dx, dy, dz, dyaw]` — translation + yaw rotation only
- **Optimizer**: AdamW (β₁=0.9, β₂=0.999, ε=1e-8, weight_decay=1e-2)
- **Schedule**: Linear LR decay from 0.1 → 1e-4 over 800 iterations
- **Early stop**: 120 iterations without improvement
- **Gradients**: Finite differences with step 1e-4
- **Constraint weights**: CloseToPix=0.5, Contact=100, NoOverhang=20 (align=1), Distance=0.3, FaceTo/BackTo=0.5
- **Collision filter**: Candidates sorted by error, first collision-free solution wins

## Requirements

- Python 3.10+
- Blender 3.0+ (tested on 5.x)
- OpenAI-compatible API access
- See `requirements.txt` for Python dependencies

## Project structure

```
src/run_vulcan.py               entry point
src/vulcan/
  core/
    orchestrator.py              main pipeline: Planner→Executor→Solver→Evaluator
    models.py                    dataclasses: AppConfig, TaskSpec, AttemptContext
    config_io.py                 YAML/JSON config loading
  agents/
    agents.py                    PlannerAgent, ExecutorAgent, EvaluatorAgent
    prompts.py                   loads system prompts from config/prompts/*.txt
    openai_compat.py             OpenAI-compatible HTTP client with image encoding
    context.py                   tool history compaction for Executor
  blender/
    mcp_client.py                TCP socket client for Blender MCP
    start_mcp.py                 MCP server launcher script
  executor/
    session.py                   ExecutorSessionRunner (ReAct loop)
    tools.py                     ExecutorToolRunner (dispatches 5 visual tools)
    fallback.py                  ExecutorFallbackBuilder (best-effort constraints)
  utils/
    parsers.py                   LLM JSON output parsing + constraint validation
    scene_index.py               canonical object name resolution
    rendering.py                 render calls + grid annotation overlay
    constraint_utils.py          CloseToPix coordinate extraction
addon.py                         Blender MCP server (runs inside Blender)
config/prompts/                  system prompts for Planner, Executor, Evaluator
tasks/                           task definition JSON files
```

## Citation

If you find this project useful, please cite the original VULCAN paper:

```bibtex
@misc{kuang2025vulcantoolaugmentedmultiagents,
   title={VULCAN: Tool-Augmented Multi Agents for Iterative 3D Object Arrangement}, 
   author={Zhengfei Kuang and Rui Lin and Long Zhao and Gordon Wetzstein and Saining Xie and Sanghyun Woo},
   year={2025},
   eprint={2512.22351},
   archivePrefix={arXiv},
   primaryClass={cs.CV},
   url={https://arxiv.org/abs/2512.22351}, 
   }
```

## License

This project is released under the MIT License.

This repository is an independent research reproduction of the VULCAN paper and is not affiliated with the original authors.

The `addon.py` implementation includes components derived from BlenderMCP by ahujasid.

## Acknowledgments

This is an undergraduate SRTP project. We thank the paper authors (Kuang, Lin, Zhao, Wetzstein, Xie, Woo) for their clear exposition of the method in both the main paper and supplementary materials.

