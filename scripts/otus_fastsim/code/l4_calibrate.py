# -*- coding: utf-8 -*-
"""统一相关度口径：把与"本项目同一任务"无关的 3 分降到 2（Lead 裁定，2026-11-05）。
规则见 lit/raw/l4_calibration.json 的 rule 字段。"""
import csv, json, os, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "catalog.csv")

RULE = ("3 = 与本项目同一任务：(a) mu/径迹/事件级对象响应的学习式快模拟；"
        "(b) 对象级可观测量的数据驱动 unfolding/校准；(c) 我们要借用的 unfolding 方法本体。"
        "2 = 同类但对象不同、方法可迁移：量能器/光子簇射生成、喷注校准/JES/b-tag、条件生成与密度估计方法、重尾与重要性采样、验证指标。")

DOWN = {
    # 量能器/光子簇射生成：同类快模拟但对象不同
    "P001": "ALICE ZDC 量能器簇射生成（NF 微调）",
    "P003": "AtlFast3 参数化+ML 量能器快模拟",
    "P007": "ALICE ZDC 流匹配簇射生成",
    "P013": "CLAS12 量能器命中自回归生成",
    "P014": "CaloFlow 归一化流簇射生成",
    "P015": "FARICH 光子命中条件 GAN",
    "P022": "CaloDREAM 流匹配簇射仿真",
    "P023": "sPHENIX 全事件量能器 DDPM",
    "P029": "ALICE ZDC 逆自回归流",
    "P043": "CALICE pi 簇射核密度估计",
    "P050": "视觉 transformer 簇射生成对比",
    "P053": "CaloGAN 三维电磁簇射",
    "P054": "CaloFlow 归纳式逐层 NF",
    "P073": "CaloClouds II 得分模型簇射",
    "P083": "CaloGraph 图扩散簇射",
    "P091": "CaloFlow II 概率密度蒸馏",
    "P095": "CaloShowerGAN",
    "P099": "Convolutional L2LFlows",
    "P110": "ATLAS 光子簇射 VAE/GAN",
    "P129": "L2LFlows 高粒度簇射",
    "P137": "3D 电磁量能器 GAN 快模拟",
    "P145": "CaloArt 扩散 transformer 簇射",
    "P219": "CaloPointFlow II 点云簇射",
    "P240": "CMS 电磁簇射特征的数据驱动标定（对象为量能器）",
    # 喷注校准 / 味标定：方法可迁移，对象为喷注
    "P025": "ATLAS 小半径喷注 JES/JER 标定",
    "P063": "大半径喷注能量与质量 in-situ 标定",
    "P143": "轻味喷注误标效率刻度",
    "P159": "Run2 大半径喷注标定",
    "P163": "13 TeV 喷注能量标度与分辨",
    "P195": "粲喷注鉴别刻度",
    # 方法可迁移但对象/任务不同
    "P020": "集合条件扩散生成喷注内粒子（重建对象级）",
    "P119": "STCF 参数化快模拟包（非学习式，全子系统）",
}

rows = list(csv.DictReader(open(CAT, encoding="utf-8-sig")))
fields = list(rows[0].keys())
shutil.copyfile(CAT, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "catalog_precalib.csv"))
changed, missing = [], []
for r in rows:
    pid = r["编号"].strip()
    if pid in DOWN:
        if str(r["相关度"]).strip() == "3":
            r["相关度"] = "2"
            changed.append(pid)
        else:
            missing.append("%s(现=%s)" % (pid, r["相关度"]))
with open(CAT, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
hist = {}
for r in rows:
    hist[r["相关度"]] = hist.get(r["相关度"], 0) + 1
json.dump({"rule": RULE, "downgraded": DOWN, "changed": sorted(changed),
           "not_applied": missing, "hist_after": hist},
          open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "l4_calibration.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("downgraded", len(changed), "not_applied", missing)
print("hist", sorted(hist.items()))
