import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/work_scratch/scan_pt.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''    a,b,c = sim.model.sample(torch.log(torch.tensor(p,dtype=torch.float32)),
                             torch.tensor(e,dtype=torch.float32),
                             torch.tensor(q,dtype=torch.float32))
    a=a.numpy(); b=b.numpy(); c=c.numpy()''',
'''    abc, _ = sim.model.sample(torch.log(torch.tensor(p, dtype=torch.float32)),
                              torch.tensor(e, dtype=torch.float32),
                              torch.tensor(q, dtype=torch.float32))
    abc = abc.detach().cpu().numpy()
    a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]''')
p.write_text(s, encoding="utf-8", newline="\n")
print("fixed the sample() unpacking")
