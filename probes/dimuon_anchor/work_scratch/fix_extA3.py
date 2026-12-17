import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/extA_feasibility.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''        loss = poisson_nll(pred, data)
        loss.backward(retain_graph=True)
        grads = [p.grad for p in sim.model.parameters() if p.grad is not None]
        gnorm = float(torch.sqrt(sum((g ** 2).sum() for g in grads))) if grads else 0.0''',
'''        loss = poisson_nll(pred, data)
        # the hard histogram legitimately yields a loss with no grad_fn -- that
        # IS the finding, not a crash. Only back-propagate when it is possible.
        if loss.requires_grad:
            loss.backward(retain_graph=True)
            grads = [p.grad for p in sim.model.parameters() if p.grad is not None]
            gnorm = float(torch.sqrt(sum((g ** 2).sum() for g in grads))) if grads else 0.0
        else:
            gnorm = 0.0''')
s = s.replace('''        out[tag] = {"grad_norm": gnorm, "loss": float(loss.detach()),''',
'''        out[tag] = {"grad_norm": gnorm, "requires_grad": bool(loss.requires_grad),
                    "loss": float(loss.detach()),''')
s = s.replace('''            print(f"  {tag:4s}: |grad| = {v['grad_norm']:.3e}   "
                  f"NLL = {v['loss']:.1f}   wall = {v['wall_ms']:.0f} ms")''',
'''            print(f"  {tag:4s}: requires_grad={str(v['requires_grad']):5s}  "
                  f"|grad| = {v['grad_norm']:.3e}   NLL = {v['loss']:.1f}   "
                  f"wall = {v['wall_ms']:.0f} ms")''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: check requires_grad before backward")
