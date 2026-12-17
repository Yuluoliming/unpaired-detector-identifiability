import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder.py")
s = p.read_text(encoding="utf-8")
s = s.replace("    def encode(self, pt_reco, eta, q, chunk: int = 500_000):",
'''    def encode(self, pt_reco, eta, q, chunk: int | None = None):''')
s = s.replace('''        """Return dict of posterior summaries per muon."""
        pt_reco = np.asarray(pt_reco, np.float64)''',
'''        """Return dict of posterior summaries per muon.

        The posterior grid is (chunk, A_N); on a 12 GB card a 500k-row chunk needs
        tens of GB because several (chunk, A_N, K) intermediates coexist, so the
        chunk size is chosen from the device rather than fixed.
        """
        if chunk is None:
            chunk = 20_000 if self.device.type == "cuda" else 200_000
        pt_reco = np.asarray(pt_reco, np.float64)''')
p.write_text(s, encoding="utf-8", newline="\n")
p2 = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_encoder.py")
t = p2.read_text(encoding="utf-8")
t = t.replace("        o = encode_pairs(e_enc, k, m0r, chunk=100_000)",
              "        o = encode_pairs(e_enc, k, m0r)")
p2.write_text(t, encoding="utf-8", newline="\n")
print("patched adaptive chunk")
