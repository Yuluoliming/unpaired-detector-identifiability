
import onnxruntime as ort
for p in ["D:/otus_program_data/otus_fastsim/artifacts/b0_gauss_io_v2.onnx","D:/otus_program_data/otus_fastsim/artifacts/b0e_empirical_io_v2.onnx","D:/otus_program_data/otus_fastsim/artifacts/b5_refine_io_v2.onnx"]:
    s=ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    print(p, "IN", [i.name for i in s.get_inputs()], "OUT", [o.name for o in s.get_outputs()])
