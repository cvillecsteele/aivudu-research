"""Extract the portable calibration from an existing full study."""

import numpy as np


def pack(folder):
    """Extract only the calibration, three filter taps and two native gate rows used here."""
    from governor_build import calibration, slots, unit
    from governor_dev import root

    slot = slots()[0]
    r = slot.resource
    c = calibration()
    with np.load(root / "native.npz") as f:
        tap = [r.address, r.address + 2048, 4096 + r.channel]
        np.savez_compressed(
            folder / "calibration.npz",
            address=[r.layer, r.head, r.value, r.key],
            chosen=slot.chosen,
            reference=c["ref"],
            reader=c["reader"],
            direction=unit("residual_out"),
            taps=f["kernel"].reshape(-1, 4)[tap, 3],
            slope=f["ssm_a"][r.head],
            bias=f["ssm_dt.bias"][r.head],
            gates=f["ssm_beta_alpha.weight"].reshape(64, -1)[[r.head, r.head + 32]],
        )
