"""
af3_epitope/params.py — ForceParams dataclass for AF3 epitope guidance.

The 9 tunable force function parameters are exposed as AF3_EPITOPE_* env vars.
num_diffusion_steps is a separate runner argument (not a force parameter).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields


NORMAL_MODES = ("pca", "local_density")


def validate_normal_mode(normal_mode: str) -> str:
    """Validate the run-level normal definition used by the guidance force."""
    if normal_mode not in NORMAL_MODES:
        raise ValueError(
            f"normal_mode must be one of {NORMAL_MODES}; got {normal_mode!r}"
        )
    return normal_mode


@dataclass
class ForceParams:
    """Parameters for the comwell_hs epitope guidance force function.

    Three force components:
      1. COM-well attraction: pulls peptide COM toward epitope surface (eta, d_approach, d0)
      2. Half-space penalty:  prevents approach from wrong side (whs, margin)
      3. Anti-clash repulsion: prevents atom overlap (rclash, wclash, clash_tmin)
    """
    # Force 1 — COM-well
    eta: float = 20.0          # attraction strength (force magnitude cap)
    d_approach: float = 10.0   # target point offset beyond epitope COM (Å)
    d0: float | None = None    # dead zone radius (Å); None -> case-specific runner default
    tmin: float = 1.0          # active while noise > tmin; lower keeps bias active later

    # Force 2 — Half-space
    whs: float = 10.0          # half-space penalty weight
    margin: float = 0.0        # allowed burial depth (Å, ≤ 0 for groove binders)

    # Force 3 — Anti-clash
    rclash: float = 2.5        # clash repulsion radius (Å)
    wclash: float = 50.0       # rigid-body clash-force norm cap (validator: >= eta)
    clash_tmin: float = 20.0   # noise level below which clash force activates

    def validate(self) -> None:
        """Raise ValueError on physically invalid parameter combinations."""
        for field in dataclass_fields(self):
            value = getattr(self, field.name)
            if field.name == "d0" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"{field.name} must be a finite number"
                    + (" or None" if field.name == "d0" else "")
                    + f"; got {value!r}"
                )
            if not math.isfinite(float(value)):
                raise ValueError(f"{field.name} must be finite; got {value!r}")

        if self.eta > 0 and self.wclash < self.eta:
            raise ValueError(
                f"wclash ({self.wclash}) must be >= eta ({self.eta}): "
                "the current operational validator requires wclash >= eta. "
                "This compares configured caps, not realized force magnitudes."
            )

    def to_env_dict(
        self,
        default_d0: float = 5.0,
        normal_mode: str = "pca",
    ) -> dict[str, str]:
        """Return AF3_EPITOPE_* env vars as a string dict.

        Args:
            default_d0: case-specific fallback used only when ``d0`` is None.
        """
        self.validate()
        validate_normal_mode(normal_mode)
        if isinstance(default_d0, bool) or not isinstance(default_d0, (int, float)):
            raise ValueError(f"default_d0 must be a finite number; got {default_d0!r}")
        if not math.isfinite(float(default_d0)):
            raise ValueError(f"default_d0 must be finite; got {default_d0!r}")
        d0_val = self.d0 if self.d0 is not None else default_d0
        return {
            "AF3_EPITOPE_MODE":       "comwell_hs",
            "AF3_EPITOPE_ETA":        str(self.eta),
            "AF3_EPITOPE_D0":         str(d0_val),
            "AF3_EPITOPE_TMIN":       str(self.tmin),
            "AF3_EPITOPE_D_APPROACH": str(self.d_approach),
            "AF3_EPITOPE_WHS":        str(self.whs),
            "AF3_EPITOPE_MARGIN":     str(self.margin),
            "AF3_EPITOPE_RCLASH":     str(self.rclash),
            "AF3_EPITOPE_WCLASH":     str(self.wclash),
            "AF3_EPITOPE_CLASH_TMIN": str(self.clash_tmin),
            "AF3_EPITOPE_NORMAL_MODE": normal_mode,
        }


# Vanilla AF3: all guidance forces disabled (eta=whs=wclash=0)
VANILLA = ForceParams(eta=0.0, whs=0.0, wclash=0.0)
