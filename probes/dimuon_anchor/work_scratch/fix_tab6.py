import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
# caption line 722 (1-indexed): "fraction is invariant to 0.05%; ..."
i = next(k for k,l in enumerate(lines) if "fraction is invariant to" in l)
print("before:", lines[i])
lines[i] = lines[i].replace("fraction is invariant to $0.05\\%$;",
                            "fraction moves by $0.5$ percentage points ($0.7\\%$ relative);")
print("after :", lines[i])
# body line 694: "moves from 76.8% to 76.3% --- a" ... check the next line
j = next(k for k,l in enumerate(lines) if "The signal fraction moves from" in l)
print(f"body {j+1}: {lines[j]}")
print(f"body {j+2}: {lines[j+1]}")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
