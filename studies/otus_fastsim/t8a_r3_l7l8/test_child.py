import time,sys
f=open(r'C:\\Users\\AhrixMarin\\Desktop\\otus_program\\studies\\otus_fastsim\\t8a_r3_l7l8\\test_tick.log','a')
for i in range(12):
    f.write('tick %d %s\n'%(i,time.strftime('%H:%M:%S'))); f.flush(); time.sleep(10)
