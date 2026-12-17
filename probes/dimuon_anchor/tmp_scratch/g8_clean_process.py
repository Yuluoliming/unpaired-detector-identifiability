from pathlib import Path
import shutil
# docstrings/comments
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/protocol.py'); t=p.read_text(encoding='utf-8')
t=t.replace('''intersection of the cells each method can cover.  Before Round 6 the analytic
family was fitted on 14 J/psi bins while the network used 12 of them, so the
comparison mixed two training sets.''','''intersection of the cells each method can cover.  In the archived protocol the
analytic family was fitted on 14 J/psi bins while the network used 12 of them, so
the comparison mixed two training sets.''')
p.write_text(t,encoding='utf-8')

p=Path('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/rochester_baseline_matched.py'); t=p.read_text(encoding='utf-8')
t=t.replace('"""Matched-protocol Rochester-family baseline (Round 6, G1).','"""Matched-protocol Rochester-family baseline.')
p.write_text(t,encoding='utf-8')

p=Path('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/anchor_error_systematics.py'); t=p.read_text(encoding='utf-8')
t=t.replace('"""Round 6 G2: anchor-fit error validation and background-order systematics.','"""Anchor-fit error validation and background-order systematics.')
t=t.replace('    # G2.3: background-order systematics per usable J/psi cell','    # background-order systematics per usable J/psi cell')
t=t.replace('    # G2.4: propagate into Fisher at theta0','    # propagate into Fisher at theta0')
t=t.replace('median bootstrap/sigma_err over the six G2.1 cells','median bootstrap/sigma_err over the six bootstrap cells')
p.write_text(t,encoding='utf-8')

p=Path('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/tools/recompute_g5_provenance.py'); t=p.read_text(encoding='utf-8')
t=t.replace('"source": "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_QUESTIONS_unanswerable.md",','"source": "computed from the definition below (normal-approximation two-proportion power)",')
p.write_text(t,encoding='utf-8')

# result JSON backup + description
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json')
shutil.copy2(p, p.with_name('g1_paper_values.v1c.json'))
t=p.read_text(encoding='utf-8')
t=t.replace('Paper-facing numbers for the common-cell matched benchmark (Round 6 G1).','Paper-facing numbers for the common-cell matched benchmark.')
p.write_text(t,encoding='utf-8')

# number map section labels
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
shutil.copy2(p, p.with_name('number_map.yaml.bak_g8'))
t=p.read_text(encoding='utf-8')
n=t.count('  section: round6\n')
t=t.replace('  section: round6\n','  section: What the resonance anchors determine\n')
p.write_text(t,encoding='utf-8')
print('round6 sections replaced:',n)
