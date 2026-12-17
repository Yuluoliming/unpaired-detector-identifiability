import os, shutil
root = r"C:\Users\AhrixMarin\Desktop\otus_rebirth"
print("ROOT", root)
print("DISK", shutil.disk_usage(root))
for name in sorted(os.listdir(root)):
    p = os.path.join(root, name)
    try:
        if os.path.isdir(p):
            total = 0; n = 0
            for dp, dn, fn in os.walk(p):
                for f in fn:
                    fp = os.path.join(dp, f)
                    try:
                        total += os.path.getsize(fp); n += 1
                    except OSError:
                        pass
            print(f"DIR\t{name}\t{total}\t{n}")
        else:
            print(f"FILE\t{name}\t{os.path.getsize(p)}\t1")
    except OSError as e:
        print("ERR", name, e)
