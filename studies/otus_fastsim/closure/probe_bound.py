import io,sys,json
sys.stdout.reconfigure(encoding="utf-8")
p="docs/T8a_REPORT.md"
t=io.open(p,encoding="utf-8").read()
old="逐条状态见 §5 之外的 "+chr(96)+"docs/T8a_STATUS.md"+chr(96)+"\u3002"
if old in t:
    t=t.replace(old,"逐条状态见 "+chr(96)+"docs/T8a_STATUS.md"+chr(96)+"\u3002")
    io.open(p,"w",encoding="utf-8",newline=chr(10)).write(t)
    print("typo fixed")
else:
    print("pattern not found")
j=json.load(open("verify/T8a/U4_anchor_fits.json",encoding="utf-8"))
for lab,info in j["cells"].items():
    if isinstance(info,dict) and "nominal" in info:
        print("Z",lab,"at_bound",info["nominal"].get("at_bound"),"converged",info["nominal"].get("converged"))
for lab,info in j["cells"]["ups1s"].items():
    print("ups",lab,"at_bound",info["nominal"].get("at_bound"),"conv",info["nominal"].get("converged"),"chi2ndf",round(info["nominal"].get("chi2_ndf",float("nan")),3))
