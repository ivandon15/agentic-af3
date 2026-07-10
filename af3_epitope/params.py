"""
af3_epitope/params.py — ForceParams dataclass for AF3 epitope guidance.

The 7 tunable force function parameters are exposed as AF3_EPITOPE_* env vars.
num_diffusion_steps is a separate runner argument (not a force parameter).
"""
from __future__ import annotations

from dataclasses import dataclass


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
    d0: float | None = None    # dead zone radius (Å); None → rg/2 at runtime, fallback 8.0
    tmin: float = 1.0          # noise level below which bias force activates (bias_tmin)

    # Force 2 — Half-space
    whs: float = 10.0          # half-space penalty weight
    margin: float = 0.0        # allowed burial depth (Å, ≤ 0 for groove binders)

    # Force 3 — Anti-clash
    rclash: float = 2.5        # clash repulsion radius (Å)
    wclash: float = 50.0       # clash repulsion weight (must be >= eta)
    clash_tmin: float = 20.0   # noise level below which clash force activates

    def validate(self) -> None:
        """Raise ValueError on physically invalid parameter combinations."""
        if self.eta > 0 and self.wclash < self.eta:
            raise ValueError(
                f"wclash ({self.wclash}) must be >= eta ({self.eta}): "
                "if clash repulsion is weaker than COM-well attraction, "
                "the peptide will bury into the receptor."
            )

    def to_env_dict(self, rg: float | None = None) -> dict[str, str]:
        """Return AF3_EPITOPE_* env vars as a string dict.

        Args:
            rg: peptide radius of gyration from monomer pre-computation.
                Used to set d0 = rg/2 when self.d0 is None.
        """
        d0_val = self.d0 if self.d0 is not None else (rg if rg else 8.0)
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
        }


# Vanilla AF3: all guidance forces disabled (eta=whs=wclash=0)
VANILLA = ForceParams(eta=0.0, whs=0.0, wclash=0.0)
