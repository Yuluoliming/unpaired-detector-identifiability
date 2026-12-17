import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''            m = p @ a_grid
            a_mean[s:e] = m
            a_sd[s:e] = np.sqrt(np.clip(p @ (a_grid[None, :] - m[:, None]) ** 2, 0, None))''',
'''            # p is (n, G) and a_grid is (G,), so the MEAN is p @ a_grid -> (n,).
            # The VARIANCE is an elementwise weighted sum, NOT a matmul: writing
            # `p @ (a_grid - m[:,None])**2` multiplies two (n, G) arrays and
            # raises "gufunc signature (n?,k),(k,m?)". Sum over the grid axis.
            d2 = (a_grid[None, :] - (p @ a_grid)[:, None]) ** 2
            a_mean[s:e] = p @ a_grid
            a_sd[s:e] = np.sqrt(np.clip((p * d2).sum(axis=1), 0.0, None))
            assert np.isfinite(a_mean[s:e]).all() and np.isfinite(a_sd[s:e]).all()''')
# normalisation assertion on the posterior
s = s.replace(
'''            p = np.exp(lp)
            p /= p.sum(axis=1, keepdims=True)''',
'''            p = np.exp(lp)
            p /= p.sum(axis=1, keepdims=True)
            assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6), "posterior not normalised"''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: variance as weighted sum + assertions")
