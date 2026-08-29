"""Solver-consistent Euler sampling and fixed-point flow inversion."""

from __future__ import annotations

from typing import Callable, List, NamedTuple, Tuple, Union

import torch


VelocityModel = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class MidpointTrace(NamedTuple):
    """States at which the explicit-midpoint solver queried the velocity field."""

    endpoints: List[torch.Tensor]
    start_states: List[torch.Tensor]
    start_times: List[torch.Tensor]
    midpoint_states: List[torch.Tensor]
    midpoint_times: List[torch.Tensor]


def _validate_num_steps(num_steps: int) -> None:
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")


def euler_rollout(
    model: VelocityModel,
    source: torch.Tensor,
    condition: torch.Tensor,
    num_steps: int,
    *,
    return_trajectory: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
    """Integrate a conditional velocity field from t=0 to t=1 with Euler steps."""
    _validate_num_steps(num_steps)
    x = source
    trajectory = [x]
    dt = 1.0 / num_steps
    batch_size = source.shape[0]

    for step in range(num_steps):
        time = torch.full((batch_size,), step * dt, device=x.device, dtype=x.dtype)
        x = x + dt * model(x, time, condition)
        trajectory.append(x)

    if return_trajectory:
        return x, trajectory
    return x


def invert_euler(
    model: VelocityModel,
    target: torch.Tensor,
    condition: torch.Tensor,
    num_steps: int,
    *,
    fixed_point_iterations: int = 12,
    return_trajectory: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
    """Invert the exact deployed Euler map one step at a time.

    Each forward step is ``x_next = x + dt * v(x, t, condition)``.  Its
    inverse is the implicit equation ``x = x_next - dt * v(x, t, condition)``,
    solved by fixed-point iteration as in FlowDAgger.
    """
    _validate_num_steps(num_steps)
    if fixed_point_iterations <= 0:
        raise ValueError(
            f"fixed_point_iterations must be positive, got {fixed_point_iterations}",
        )

    x_next = target
    reverse_trajectory = [x_next]
    dt = 1.0 / num_steps
    batch_size = target.shape[0]

    for step in reversed(range(num_steps)):
        time = torch.full((batch_size,), step * dt, device=target.device, dtype=target.dtype)
        x = x_next
        for _ in range(fixed_point_iterations):
            x = x_next - dt * model(x, time, condition)
        x_next = x
        reverse_trajectory.append(x_next)

    if return_trajectory:
        return x_next, list(reversed(reverse_trajectory))
    return x_next


def midpoint_rollout(
    model: VelocityModel,
    source: torch.Tensor,
    condition: torch.Tensor,
    num_steps: int,
    *,
    reverse: bool = False,
    return_trace: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, MidpointTrace]]:
    """Integrate a conditional velocity field with the explicit-midpoint method."""
    _validate_num_steps(num_steps)
    x = source
    batch_size = source.shape[0]
    direction = -1.0 if reverse else 1.0
    dt = direction / num_steps
    endpoints = [x]
    start_states = []
    start_times = []
    midpoint_states = []
    midpoint_times = []

    for step in range(num_steps):
        scalar_time = 1.0 - step / num_steps if reverse else step / num_steps
        time_start = torch.full(
            (batch_size,),
            scalar_time,
            device=x.device,
            dtype=x.dtype,
        )
        velocity_start = model(x, time_start, condition)
        state_mid = x + 0.5 * dt * velocity_start
        time_mid = time_start + 0.5 * dt
        velocity_mid = model(state_mid, time_mid, condition)

        if return_trace:
            start_states.append(x)
            start_times.append(time_start)
            midpoint_states.append(state_mid)
            midpoint_times.append(time_mid)

        x = x + dt * velocity_mid
        endpoints.append(x)

    if return_trace:
        trace = MidpointTrace(
            endpoints=endpoints,
            start_states=start_states,
            start_times=start_times,
            midpoint_states=midpoint_states,
            midpoint_times=midpoint_times,
        )
        return x, trace
    return x


def invert_midpoint(
    model: VelocityModel,
    target: torch.Tensor,
    condition: torch.Tensor,
    num_steps: int,
    *,
    fixed_point_iterations: int = 8,
    return_trajectory: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
    """Invert the exact deployed explicit-midpoint map by fixed-point iteration.

    A forward step is

    ``x_next = x + dt * v(x + 0.5 * dt * v(x, t), t + 0.5 * dt)``.

    This routine solves that implicit equation for ``x`` at every discrete step.
    It is more solver-consistent but much more expensive than reverse integration.
    """
    _validate_num_steps(num_steps)
    if fixed_point_iterations <= 0:
        raise ValueError(
            f"fixed_point_iterations must be positive, got {fixed_point_iterations}",
        )

    x_next = target
    reverse_trajectory = [x_next]
    batch_size = target.shape[0]
    dt = 1.0 / num_steps
    for step in reversed(range(num_steps)):
        time_start = torch.full(
            (batch_size,),
            step / num_steps,
            device=target.device,
            dtype=target.dtype,
        )
        time_mid = time_start + 0.5 * dt
        x = x_next
        for _ in range(fixed_point_iterations):
            velocity_start = model(x, time_start, condition)
            state_mid = x + 0.5 * dt * velocity_start
            velocity_mid = model(state_mid, time_mid, condition)
            x = x_next - dt * velocity_mid
        x_next = x
        reverse_trajectory.append(x_next)
    if return_trajectory:
        return x_next, list(reversed(reverse_trajectory))
    return x_next
