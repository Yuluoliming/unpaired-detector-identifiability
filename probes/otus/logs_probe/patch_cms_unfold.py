from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/cms_unfolding_prototype.py")
t = p.read_text(encoding="utf-8")
old = """        block = arrays[sample]
        m_z = mass_of(block["z_test"])
        m_x = mass_of(block["x_test"])
        if len(m_z) > args.max_events:
            m_z = rng.choice(m_z, args.max_events, replace=False)
        if len(m_x) > args.max_events:
            m_x = rng.choice(m_x, args.max_events, replace=False)
        z_tensor = torch.as_tensor(np.ascontiguousarray(block["z_test"]), dtype=torch.float32, device=device)
        if len(z_tensor) > min(len(m_z), args.max_events):
            index = rng.choice(len(z_tensor), min(len(m_z), args.max_events), replace=False)
            z_tensor = z_tensor[index]"""
new = """        block = arrays[sample]
        z_all = np.asarray(block["z_test"])
        if len(z_all) > args.max_events:
            z_index = rng.choice(len(z_all), args.max_events, replace=False)
        else:
            z_index = np.arange(len(z_all))
        z_selected = z_all[z_index]
        m_z = mass_of(z_selected)
        m_x = mass_of(block["x_test"])
        if len(m_x) > args.max_events:
            m_x = rng.choice(m_x, args.max_events, replace=False)
        z_tensor = torch.as_tensor(np.ascontiguousarray(z_selected), dtype=torch.float32, device=device)"""
assert old in t
t = t.replace(old, new.replace("m_z[: len(m_d)]", "m_z"))
# fix the delta alignment: decoded rows correspond to z_selected rows
t = t.replace("operator, edges, delta = kernel_from_decoded(sample, m_d, m_z[: len(m_d)])",
              "operator, edges, delta = kernel_from_decoded(sample, m_d, m_z)")
p.write_text(t, encoding="utf-8")
print("alignment patched")
