
import onnx, collections
m = onnx.load(r"D:\otus_program_data\otus_fastsim\artifacts\t7a_j1\N1_legacy.onnx", load_external_data=False)
prod = {}
for n in m.graph.node:
    for o in n.output:
        prod[o] = n
for n in m.graph.node:
    if n.name == "/Expand_143":
        print("NODE", n.op_type, n.name, "inputs", list(n.input), "outputs", list(n.output))
        for inp in n.input[1:]:
            p = prod.get(inp)
            chain = []
            cur = p
            for _ in range(6):
                if cur is None: break
                chain.append(f"{cur.op_type}({cur.name}) -> {list(cur.output)[:2]} in={list(cur.input)[:4]}")
                cur = prod.get(cur.input[0]) if cur.input else None
            print("SHAPE CHAIN:"); print("\n".join(chain))
        # find all Expand nodes
ex = [n for n in m.graph.node if n.op_type == "Expand"]
print("n_expand", len(ex))
print("expand names", [n.name for n in ex][:10])
# where does If come from
ifs = [n for n in m.graph.node if n.op_type == "If"]
print("n_if", len(ifs), [n.name for n in ifs][:5])
