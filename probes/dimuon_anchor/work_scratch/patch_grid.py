import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder.py")
s = p.read_text(encoding="utf-8")
s = s.replace('A_LO, A_HI, A_N = -0.70, 2.00, 701',
'''# The grid only needs to cover the range where the residual actually lives.
# [-0.7, 2.0] over 701 points made every MLP evaluation (N*G, 96) wide, which is
# what blew up the 12 GB card: 20k muons x 701 points = 14M rows x 96 floats
# = 5.4 GB for the hidden state alone.
A_LO, A_HI, A_N = -0.50, 0.60, 331''')
s = s.replace("            chunk = 20_000 if self.device.type == \"cuda\" else 200_000",
'''            # (chunk * A_N, 96) floats must fit in the card along with the
            # (chunk * A_N, K) intermediates; 4000 x 331 x 96 x 4B ~ 0.5 GB.
            chunk = 4_000 if self.device.type == "cuda" else 100_000''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched grid + chunk")
