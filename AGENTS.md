# Repository Guidelines

## Project Structure & Module Organization

The core simulator abstraction lives in `metasim/`; its tests are under `metasim/test/`. Robot, scene, and benchmark definitions are organized in `roboverse_pack/`. Learning code is in `roboverse_learn/`, with A2A and related imitation-learning policies under `roboverse_learn/il/policies/` and Hydra configuration in `roboverse_learn/il/configs/`. Use `get_started/` for runnable examples, `generation/` for asset tooling, and `docs/source/` for documentation. Treat `data_policy/`, `roboverse_data/`, and `il_outputs/` as datasets or generated experiment artifacts; avoid adding large outputs to commits.

## Build, Test, and Development Commands

- `pip install -e .` installs the Python package in editable mode. Add a simulator extra when needed, for example `pip install -e ".[mujoco]"`.
- `pip install -r roboverse_learn/il/policies/a2a/requirements.txt` installs A2A-specific dependencies.
- `bash roboverse_learn/il/collect_demo.sh` collects demonstration data.
- `bash roboverse_learn/il/il_run.sh --task_name_set close_box --policy_name a2a --train_enable True --eval_enable False` starts a training run.
- `python -m pytest -k general -vv` runs simulator-independent tests; `python -m pytest -k mujoco -vv` selects MuJoCo tests.
- `pre-commit run --all-files` applies repository checks and Ruff formatting before submission.

## Coding Style & Naming Conventions

Target Python 3.8 or newer and use four-space indentation. Ruff enforces a 120-character line limit, import sorting, common correctness rules, and Google-style docstrings. Run `ruff check --fix .` and `ruff format .` when iterating. Use `snake_case` for modules, functions, variables, tasks, and YAML files; use `PascalCase` for classes and configuration dataclasses. Keep simulator-specific behavior isolated behind existing MetaSim interfaces.

## Testing Guidelines

Pytest is the test framework. Name files `test_*.py` and place MetaSim coverage in the matching `metasim/test/<area>/` directory; policy-local unit tests may remain beside their policy. Mark pure unit tests with `@pytest.mark.general` and do not request the `handler` fixture. Use `@pytest.mark.mujoco`, `@pytest.mark.isaacsim`, or `@pytest.mark.sim(...)` for backend coverage. No numeric coverage threshold is configured, but new behavior and bug fixes should include focused regression tests.

## Commit & Pull Request Guidelines

Recent history favors Conventional Commit-style subjects such as `feat(momentum_flow): add MomentumMemory with unit tests` and `fix(scope): concise imperative summary`. Keep commits focused. Pull requests should summarize motivation and behavior, link the issue with `Fixes #...`, identify dependencies and change type, document test commands/results, and attach before/after screenshots or videos for visual changes. Run all pre-commit checks, update relevant docs, avoid new warnings, and ensure your name appears in `CONTRIBUTORS.md`.
