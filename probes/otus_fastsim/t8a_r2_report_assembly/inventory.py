import glob,os,sys,json
sys.stdout.reconfigure(encoding='utf-8')
groups={
 'docs': [r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs\T8a-r2_REPORT.md", r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs\T8a-r2_STATUS.md"],
 'verify': glob.glob(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\*.json"),
 'work_rt2': glob.glob(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\t8a_r2_report_assembly\*"),
 'w3_hist': glob.glob(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r2_w3_hist\*"),
 'fsr_v2_qedoff': glob.glob(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\*qedoff*"),
 'closure_w5': sorted(set(glob.glob(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\*sfsr*")+glob.glob(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\*eprime*")+glob.glob(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_e_z_s*'))),
}
tot=0
for k,v in groups.items():
    s=sum(os.path.getsize(p) for p in v if os.path.exists(p))
    tot+=s
    print(f'{k}: {len(v)} files, {s/1e6:.2f} MB')
    for p in v:
        if os.path.exists(p): print('   ', os.path.basename(p), f'{os.path.getsize(p)/1e6:.2f} MB')
print('TOTAL MB', round(tot/1e6,2))
import shutil
t=shutil.disk_usage('C:\\')
print('C: free GB', round(t.free/1e9,2), 'total', round(t.total/1e9,2))