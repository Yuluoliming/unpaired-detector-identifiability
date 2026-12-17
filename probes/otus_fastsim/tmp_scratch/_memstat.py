import sqlite3
c = sqlite3.connect("C:/Users/AhrixMarin/Desktop/otus_program/archive/otus_fastsim/tool_state/dsh-meow/memory.db")
rows = c.execute("select id, subcategory, length(content) from project where status='active' and project='otus_fastsim' order by length(content) desc").fetchall()
print("N", len(rows), "TOTAL", sum(r[2] for r in rows))
for r in rows:
    print(r[0], r[1], r[2])
