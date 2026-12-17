import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/summary_dashboard.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'    sim_med = {"jpsi": 3.091855525970459, "ups1s": 9.446394920349121}',
'    sim_med = {"jpsi": 3.091855525970459, "psi2s": 3.680208206176758,\n'
'               "ups1s": 9.446394920349121}')
s = s.replace(
'''        else:
            ax.annotate("n/a\\n(no sim run)", xy=(i + w / 2, 0), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=7,
                        color="grey")''',
'''        else:
            ax.annotate("n/a", xy=(i + w / 2, 0), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=7,
                        color="grey")''')
s = s.replace(
'''    ax.annotate("worth less than\\nno pairing!", xy=(256, tf[4]), xytext=(8, 22),
                fontsize=7.5, color="#d62728",
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#d62728"))''',
'''    ax.text(1.03, base_t * 2.4,
            "tail estimate is WORSE than\\nnot estimating it (bias-variance)",
            fontsize=7.5, color="#d62728", va="bottom")''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched dashboard")
