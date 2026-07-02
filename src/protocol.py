from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RollingWindow:
    split: str
    origin_index: int
    train_start: int
    train_end: int


@dataclass(frozen=True)
class ProtocolSpec:
    train_window: int
    validation_window: int
    test_window: int


PROTOCOL_PRESETS = {
    "60/12/12": ProtocolSpec(train_window=60, validation_window=12, test_window=12),
    "60/12/24": ProtocolSpec(train_window=60, validation_window=12, test_window=24),
}


def get_protocol_spec(name: str) -> ProtocolSpec:
    if name not in PROTOCOL_PRESETS:
        raise ValueError(f"Unknown protocol {name!r}. Available: {sorted(PROTOCOL_PRESETS)}")
    return PROTOCOL_PRESETS[name]


def build_rolling_windows(n_obs: int, protocol: ProtocolSpec) -> list[RollingWindow]:
    """Build final validation/test rolling-origin windows with fixed train length."""

    required = protocol.train_window + protocol.validation_window + protocol.test_window
    if n_obs < required:
        raise ValueError(
            f"Not enough observations for protocol: need at least {required}, got {n_obs}"
        )

    validation_start = n_obs - protocol.validation_window - protocol.test_window
    validation_end = n_obs - protocol.test_window
    test_start = n_obs - protocol.test_window

    windows: list[RollingWindow] = []
    for origin_index in range(validation_start, validation_end):
        windows.append(
            RollingWindow(
                split="validation",
                origin_index=origin_index,
                train_start=origin_index - protocol.train_window,
                train_end=origin_index,
            )
        )
    for origin_index in range(test_start, n_obs):
        windows.append(
            RollingWindow(
                split="test",
                origin_index=origin_index,
                train_start=origin_index - protocol.train_window,
                train_end=origin_index,
            )
        )
    return windows


def build_full_rolling_windows(
    n_obs: int,
    train_window: int,
    split: str = "full_rolling",
) -> list[RollingWindow]:
    """Build a full-history rolling-origin protocol with fixed train length.

    Each feasible origin uses exactly the previous ``train_window`` rows for
    training. The returned ``train_end`` follows pandas slicing convention and
    is exclusive, so ``panel.iloc[train_start:train_end]`` is the training set.
    """

    if train_window <= 0:
        raise ValueError("train_window must be positive")
    if n_obs <= train_window:
        raise ValueError(
            f"Not enough observations for full rolling window: "
            f"need more than {train_window}, got {n_obs}"
        )

    return [
        RollingWindow(
            split=split,
            origin_index=origin_index,
            train_start=origin_index - train_window,
            train_end=origin_index,
        )
        for origin_index in range(train_window, n_obs)
    ]
