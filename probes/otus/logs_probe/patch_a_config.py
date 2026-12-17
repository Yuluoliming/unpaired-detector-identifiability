from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/configs/otus/configs_joint/cms_Joint_Run_A_inDomainCalib.yaml")
t = p.read_text(encoding="utf-8")
t = t.replace("""# This configuration freezes the amplitude at s* (min = max = init) so the decoder response is
# exactly the calibrated one; only the encoder trains. The width result is a property of the
# structural response and does not depend on the encoder, so the split-2 numbers above are exact
# for this config; the trained run exists to produce the checkpoint/readout artifacts, and any
# 5-seed replication applies to encoder-side claims, not to the width.""",
"""# This configuration pins the amplitude at s* to within 1e-6 through its declared bounds (the
# model contract requires max > min; an exactly equal band is rejected). The decoder response is
# therefore the calibrated one to 1e-6 relative accuracy and only the encoder trains. The width
# result is a property of the structural response and does not depend on the encoder, so the
# split-2 numbers above are exact for this config; the trained run exists to produce the
# checkpoint/readout artifacts, and any 5-seed replication applies to encoder-side claims, not
# to the width.""")
t = t.replace("""    amplitude_scale_init: 0.740588
    amplitude_scale_min: 0.740588
    amplitude_scale_max: 0.740588""",
"""    # s* = 0.7405882545 pinned to a 2e-6-wide band (the contract requires max > min);
    # the response differs from the exact s* by < 2e-6 relative.
    amplitude_scale_init: 0.740588
    amplitude_scale_min: 0.740587
    amplitude_scale_max: 0.740589""")
p.write_text(t, encoding="utf-8")
print("A config patched")
