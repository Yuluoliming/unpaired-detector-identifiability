import torch, time
x = torch.zeros(400*1024*1024, dtype=torch.uint8, device="cuda")
time.sleep(6)
print("allocated_MiB", torch.cuda.memory_allocated()/2**20)
