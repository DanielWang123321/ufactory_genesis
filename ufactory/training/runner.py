"""RSL-RL runner with task-independent metrics and checkpoint manifests."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from rsl_rl.runners import OnPolicyRunner

from ufactory.training.artifacts import write_checkpoint_manifest


class ArtifactOnPolicyRunner(OnPolicyRunner):
    """Write the integrity manifest immediately after every RSL-RL checkpoint."""

    checkpoint_training_config: dict[str, Any] | None = None
    checkpoint_env: Any | None = None

    def __init__(self, *args: Any, executor_action_contract: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.executor_action_contract = executor_action_contract
        # rsl-rl-lib 6.1+ initializes current_learning_iteration=None and auto-advances
        # from current_learning_iteration + 1 inside learn(); 5.5/6.0 start at 0 and do not.
        self._auto_advances_iteration: bool = getattr(self, "current_learning_iteration", 0) is None
        self._completed_iteration: int | None = None
        self._next_iteration: int = 0
        self._in_learn: bool = False
        original_log = self.logger.log

        def log_with_metrics(**metrics: Any) -> None:
            episodes = self.logger.ep_extras
            keys = {key for episode in episodes for key in episode}
            values = {
                key: torch.cat(
                    [torch.as_tensor(episode[key]).flatten().cpu() for episode in episodes if key in episode]
                )
                for key in keys
            }
            stats = metrics.get("stats_dict")
            stats_dict = stats if isinstance(stats, dict) else {}
            if "learning_rate" in metrics:
                learning_rate = float(metrics["learning_rate"])
            elif "Optimizer/learning_rate" in stats_dict:
                learning_rate = float(stats_dict["Optimizer/learning_rate"])
            else:
                learning_rate = float(getattr(getattr(self, "alg", None), "learning_rate", 0.0))
            if "action_std" in metrics:
                raw_std = metrics["action_std"]
                action_std = float(raw_std.mean().item()) if isinstance(raw_std, torch.Tensor) else float(raw_std)
            elif "Model/mean_policy_std" in stats_dict:
                raw_std = stats_dict["Model/mean_policy_std"]
                action_std = float(raw_std.mean().item()) if isinstance(raw_std, torch.Tensor) else float(raw_std)
            else:
                action_std = 0.0
            self._completed_iteration = int(metrics["it"])
            self._next_iteration = self._completed_iteration + 1
            report = {
                "iteration": metrics["it"],
                "completed_episodes": values["success_rate"].numel() if "success_rate" in values else 0,
                "collection_s": metrics["collect_time"],
                "learning_s": metrics["learn_time"],
                "learning_rate": learning_rate,
                "action_std": action_std,
                "loss": metrics["loss_dict"],
                "episode": {key: value.float().mean().item() for key, value in values.items()},
            }
            original_log(**metrics)
            with (Path(self.logger.log_dir) / "training_metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(report, allow_nan=False) + "\n")

        self.logger.log = log_with_metrics

    @property
    def last_completed_iteration(self) -> int:
        """Return the last completed learning iteration as a safe non-None integer."""
        return 0 if self._completed_iteration is None else self._completed_iteration

    def restore_training_state(
        self,
        resume_state: Mapping[str, Any],
        *,
        env: Any | None = None,
        strict: bool = True,
    ) -> bool:
        """Load algorithm/env state and align the starting iteration across rsl-rl 5.5/6.0/6.1+."""
        load_iteration = bool(self.alg.load(dict(resume_state), None, strict=strict))
        if load_iteration:
            raw_iter = resume_state.get("iter")
            if raw_iter is None:
                # Saved before iteration 0 (e.g. initial validation checkpoint before any learn()).
                self._completed_iteration = None
                self._next_iteration = 0
                self.current_learning_iteration = None if self._auto_advances_iteration else 0
            else:
                saved_iter = int(raw_iter)
                self._completed_iteration = saved_iter
                self._next_iteration = saved_iter + 1
                self.current_learning_iteration = saved_iter if self._auto_advances_iteration else saved_iter + 1
        resume_infos = resume_state.get("infos")
        if env is not None and isinstance(resume_infos, Mapping) and "ufactory_env_state" in resume_infos:
            env.load_training_state_dict(resume_infos["ufactory_env_state"])
        return load_iteration

    def learn_segment(self, num_learning_iterations: int, *, init_at_random_ep_len: bool = False) -> None:
        """Run one contiguous training segment without double-incrementing iterations on 6.1+."""
        n_iters = int(num_learning_iterations)
        if n_iters <= 0:
            return
        if self._auto_advances_iteration:
            self.current_learning_iteration = self._completed_iteration
        else:
            self.current_learning_iteration = self._next_iteration
        self._in_learn = True
        try:
            self.learn(
                num_learning_iterations=n_iters,
                init_at_random_ep_len=init_at_random_ep_len,
            )
        finally:
            self._in_learn = False
        cur = getattr(self, "current_learning_iteration", None)
        if cur is not None:
            self._completed_iteration = int(cur)
            self._next_iteration = self._completed_iteration + 1

    def save(self, path: str, infos: dict[str, Any] | None = None) -> None:
        saved_infos = {} if infos is None else dict(infos)
        if self.checkpoint_env is not None:
            saved_infos["ufactory_env_state"] = self.checkpoint_env.training_state_dict()
        had_attr = hasattr(self, "current_learning_iteration")
        previous_iter = getattr(self, "current_learning_iteration", None)
        if not self._in_learn:
            # Persist the last *completed* iteration (None before iter 0) rather than the pending
            # next-start cursor used by rsl-rl 5.5/6.0 prior to learn().
            self.current_learning_iteration = self._completed_iteration
        try:
            super().save(path, saved_infos)
        finally:
            if not self._in_learn:
                if had_attr:
                    self.current_learning_iteration = previous_iter
                elif hasattr(self, "current_learning_iteration"):
                    delattr(self, "current_learning_iteration")
        if self.checkpoint_training_config is not None:
            write_checkpoint_manifest(
                Path(path),
                training_config=self.checkpoint_training_config,
                executor_action_contract=self.executor_action_contract,
            )
