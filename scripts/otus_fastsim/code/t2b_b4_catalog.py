# -*- coding: utf-8 -*-
import json,csv,os,re
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
pool=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_pool.json",encoding="utf-8"))
b1=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b1_results.json",encoding="utf-8"))
def norm(s): return re.sub(r"[^a-z0-9]+","",(s or "").lower())
bykey={}; bytitle={}
for k,it in pool.items():
    bykey[k]=it; bytitle.setdefault(norm(it.get("title")),it)
# b1 extras
for aid,x in b1["arxiv"].items():
    it={"src":"arxiv","id":aid,"title":x["title"],"authors":x["authors"],"year":(x.get("published") or "")[:4],
        "journal":x.get("journal_ref") or "","doi":x.get("doi") or "","abstract":x.get("abstract") or "","category":x.get("primary_category") or ""}
    bykey.setdefault("arx:"+aid,it); bytitle.setdefault(norm(it["title"]),it)
k2=b1["k2"][0]
it2={"src":"inspire","id":"1429936","title":k2["title"],"authors":k2["authors"],"year":"2016","journal":"CMS-PAS-SMP-14-007","doi":"","abstract":k2["abstract"],"category":"hep-ex"}
bykey["ins:1429936"]=it2; bytitle.setdefault(norm(it2["title"]),it2)
k8=b1["crossref_k8"][0]
it8={"src":"crossref","id":k8["doi"],"title":k8["title"],"authors":k8["authors"],"year":str(k8["year"]),"journal":"Bioinformatics 25 (2009) 1923-1929","doi":k8["doi"],"abstract":"","category":""}
bykey["doi:"+k8["doi"]]=it8; bytitle.setdefault(norm(it8["title"]),it8)

def fa(authors):
    if not authors: return ""
    a0=authors[0].strip().replace("  "," ")
    if "Collaboration" in a0: return a0
    parts=a0.replace(",","").split()
    if len(parts)>=2: return parts[-1]+" "+"".join(p[0] for p in parts[:-1] if p)
    return a0

SPEC=[
("arx:2412.13872","C2",3,"配对","μ","","CMS 用 W→μν 与 Z→μμ 数据精确测量 W 质量，方法核心是 μ 动量刻度与分辨率的联合校准。"),
("ins:1429936","C2",3,"配对","μ","","7 TeV 4.7 fb⁻¹ 双 μ 数据去掉一个 μ 构成 W-like 候选测 Z 质量，作为 W 质量分析技术的闭环验证。"),
("arx:1206.4071","C2",2,"配对","μ","","40 pb⁻¹ 7 TeV 数据上 CMS μ 重建/鉴别/触发效率在覆盖区普遍高于 95%，并给出动量分辨率的首次数据检验。"),
("arx:1201.4704","C2",2,"配对","μ","","用 J/ψ→μμ 与 Z→μμ 的双 μ 质量分辨率联合测量 ATLAS μ 谱仪动量分辨率，并用直穿 μ 的 alignment 约束外推。"),
("arx:1408.7086","C2",2,"配对","μ","","总结 ATLAS 8 TeV 下 μ 重建效率、动量刻度与分辨率的 data-driven 修正量。"),
("doi:10.1016/j.nuclphysbps.2015.09.453","C2",2,"配对","μ","","ATLAS 8 TeV：动量刻度不确定度 0.05%（中心）至 0.2%（大 η），中心低 pT μ 分辨率约 1.7%。"),
("ins:1503502","C2",2,"配对","μ","","面向 W 质量测量，用 Z→μμ 与 J/ψ 检验 CMS μ 动量分辨率并给出残余偏差。"),
("doi:10.2172/1421662","C2",1,"不涉及","μ","","D0 Run II μ 动量分辨率的实验技术报告（摘要缺失，仅据题名）。[推断]"),
("arx:2311.04670","C2",3,"配对","μ","","用 pseudomass 双 Crystal Ball 拟合在 η–φ 分区提取电荷相关曲率偏差，校正高 pT μ 的动量刻度。"),
("arx:2312.01772","C2",3,"配对","μ","","LHCb 用 J/ψ→μμ 与 B⁺→J/ψK⁺ 大样本校准谱仪动量刻度，并检验随 run 的稳定性。"),
("doi:10.25358/openscience-12672","C2",3,"配对","μ","","ATLAS 13 TeV 博士论文：用 J/ψ、Υ、Z→μμ 共振峰做 μ 动量刻度与分辨率校准，并给出 Z 质量测量。"),
("doi:10.22323/1.476.0962","C2",2,"配对","μ","","ATLAS 用 29 fb⁻¹ 13.6 TeV 数据更新 μ 动量刻度与分辨率校准流程，并把修正施加到模拟。"),
("ins:1234096","C2",1,"不涉及","μ","","D0 Reco v10 的 μ 动量分辨率内部笔记（未获合作组审批）。"),
("ins:1204136","C2",1,"配对","μ","","用 41 pb⁻¹ 7 TeV 数据的 Z→μμ 质量宽度测 ATLAS 首轮重建 μ 动量分辨率。"),
("ins:308862","C2",1,"不涉及","μ","","早期前向 μ 动量分辨率的角度依赖研究（摘要缺失）。[推断]"),
("ins:351942","C2",1,"不涉及","μ","","研究强子量能器中的 μ 能损对动量分辨率的影响（摘要缺失）。[推断]"),
("ins:291332","C2",1,"不涉及","μ","","早期 μ 动量分辨率笔记（摘要缺失）。[推断]"),
("doi:10.1051/epjconf/202429509032","C1,C3",3,"配对","μ","","CMS 用 ML 在 FastSim 与 FullSim 之间做事例级精修，目标是在 Phase 2 保持 FastSim 速度的同时恢复 FullSim 精度。"),
("doi:10.1051/epjconf/202533701014","C1,C3",3,"配对","事件级","","CMS FlashSim 以端到端 ML 从产生子对象直接生成 NanoAOD 重建对象，把事例产生速度提高数个量级而精度损失有限。"),
("doi:10.22323/1.485.0077","C1,C3",2,"配对","事件级","","FlashSim 的会议综述：NanoAOD 端到端生成流程与精度/速度权衡。"),
("ins:2704573","C1,C4",2,"配对","事件级","","FlashSim 原型用条件归一化流从产生子对象直接采样重建对象，跳过 Geant4 与重建。"),
("arx:2401.02692","C1,C3",2,"配对","径迹","","用归一化流从数据学习 dE/dx 分布以替代传统调参的探测器模拟，属径迹级数据驱动响应修正。"),
("arx:2305.04646","C3,C4",2,"配对","事件级","","CURTAINs 用最大似然训练条件流把一侧边带映射到另一侧，构造未观测区域的数据模板。"),
("arx:1712.01814","C3",2,"配对","事件级","","用序列神经网络逐事例把重建量映射回粒子级，实现多于一个观测量输入的探测器 smearing 修正。"),
("arx:2512.07074","C3,C6",2,"配对","事件级","","把 nuisance 参数并入 ML 展开，使截面修正与系统不确定度同时估计。"),
("doi:10.1007/jhep07(2026)012","C3",2,"配对","事件级","","把 OmniFold 扩展到高背景环境，联合处理背景、接收度、效率与不确定度。"),
("ins:3195923","C3",1,"配对","喷注","","用 ML 展开喷注子结构观测量，讨论多子系统复合响应下的去卷积。"),
("arx:1909.04451","C1",2,"配对","μ","","SHiP 用 GAN 快速产生靶与屏蔽中的 μ 及探测响应，替代全模拟。"),
("arx:2303.11428","C1",2,"配对","事件级","","Lamarr 在 LHCb Gauss 框架内用 ML 替代全模拟，把 Run 3 快模拟提速约两个量级。"),
("doi:10.1051/epjconf/202533701063","C1",2,"配对","径迹","","用生成式 ML 做硅探测器响应快模拟，指出量能器之外径迹/像素侧也开始有生成模型。"),
("arx:2604.05893","C1",2,"配对","径迹","","用测量数据驱动的参数化像素响应模拟 MAPS，避免依赖 TCAD 工艺细节。"),
("arx:2609.12054","C1",1,"配对","事件级","","用生成式 ML 产生 Muon Collider 的束流诱导背景，以缓解 BIB 模拟的计算瓶颈。"),
("doi:10.1007/jhep02(2014)057","C1",2,"不涉及","通用","","Delphes 3 用参数化径迹传播、量能器与 μ 鉴别做通用对撞机快模拟。"),
("ins:639488","C1",3,"不涉及","μ,径迹","","ATLAS 内探测器与 μ 系统的 μ 径迹快模拟参数化，直接以参数化替换 Geant4 径迹响应。"),
("arx:physics/0306052","C1",1,"不涉及","通用","","CMS FAMOS 用可配置参数化快模拟与重建替代全模拟。"),
("arx:0901.4183","C1",1,"不涉及","径迹","","LiC Detector Toy 用 MATLAB 单径迹快模拟做径迹探测器几何与材料预算优化。"),
("doi:10.1088/1748-0221/15/01/p01030","C3",3,"配对","通用","","用神经网络参数化探测器响应（含校准与灵敏度提升），是可把响应写成可微参数的早期方案。"),
("arx:1203.0217","C1",1,"不涉及","通用","","SGV 3.0 通用快探测器模拟，包含径迹与量能器参数化。"),
("arx:1612.00796","C6",2,"不涉及","通用","","EWC 用 Fisher 信息加权正则约束重要参数，在学新任务时不遗忘旧任务。"),
("arx:1501.07668","C5",2,"不涉及","通用","","以 Fisher 信息矩阵为参数空间度规综述 sloppy 模型：少数参数组合控制预测，其余方向几乎不可辨识。"),
("doi:10.1371/journal.pcbi.0030189","C5",2,"不涉及","通用","","系统生物学模型普遍呈现 sloppy 谱：Fisher 特征值跨多个量级，参数组合而非单个参数可辨识。"),
("doi:10.1093/bioinformatics/btp358","C5",2,"不涉及","通用","","用 profile likelihood 区分结构/实践不可辨识性，并给出可辨识参数轮廓的数值判据。"),
("arx:1403.1417","C5",1,"不涉及","通用","","指出 sloppy 模型仍可能可辨识，sloppiness 与参数可辨识性不是同一概念。"),
("doi:10.1103/physreve.95.032314","C5",1,"不涉及","通用","","用模型流形几何 delineate 结构/实践不可辨识方向，给出诊断参数组合的方法。"),
("arx:1608.05679","C5",1,"不涉及","通用","","为 sloppiness 建立模型流形与结构可辨识性的严格数学定义。"),
("arx:1802.05641","C5",1,"不涉及","通用","","把可辨识性、active subspace 与参数空间降维统一到同一几何框架。"),
("arx:2207.09745","C5",1,"不涉及","通用","","系统比较 a priori 结构可辨识性分析工具的可扩展性与可靠性。"),
("doi:10.1371/journal.pcbi.1005227","C5",1,"不涉及","通用","","在 sloppy 系统中讨论模型保真度、实验设计与参数估计的相互限制。"),
("doi:10.1063/5.0084988","C5",1,"不涉及","通用","","比较 Bayesian、频率派与信息几何三类参数不确定度量化在 sloppy 模型上的表现。"),
("doi:10.1103/physrevd.100.015021","C3",2,"配对","μ","","用 2.11 fb⁻¹ 7 TeV CMS Open Data 在双 μ 道搜寻 14–66 GeV 窄共振，展示开放数据双 μ 分析的可行性。"),
("doi:10.1103/vvv3-5kkl","C3",2,"配对","μ","","在 13 TeV CMS Open Data 中用异常检测分离反孤立 Υ→μμ，把显著性提到 6.4σ。"),
("arx:2410.05755","C3",1,"配对","μ","","用 CMS 2012 开放数据研究高质量双 μ 的 Collins–Soper 角分布，并给出 Mono-Z′ 解释。"),
("arx:2109.11274","C3",1,"配对","μ","","用 CMS 8 TeV 开放数据在双 μ + 大 MET 道搜寻暗物质与重 Z′。"),
("arx:2606.17569","C3",1,"配对","μ","","提出在不变质量–时间二维做非分箱似然，搜寻质量周期性变化的 Z′ 共振。"),
("doi:10.1088/1674-1137/ad20d5","C3",1,"配对","μ","","用 CMS 8 TeV 开放数据在双 μ + 大 MET 道搜寻暗费米子与重中性规范玻色子。"),
("arx:2005.06265","C3",1,"配对","μ","","ILD 用 μμS⁰ 反冲质量做 500 GeV 额外标量搜寻的基准分析。"),
("doi:10.1016/j.nima.2025.171095","C1",1,"配对","μ","","针对宇宙线空气簇射 μ 探测器，用快模拟替代全模拟以生成大统计样本。"),
("arx:2605.17635","C1",1,"配对","通用","","用 ML 快模拟 FARICH 环形成像 Cherenkov 探测器响应。"),
("doi:10.1088/1674-1137/40/8/086201","C1",1,"配对","μ","","JUNO 中心探测器用参数化方法快模拟 μ 事例。"),
("arx:0907.5563","C1",1,"不涉及","μ","","MUPAGE 用参数化公式快速产生大气 μ 事例，服务中微子望远镜。"),
("arx:0907.5514","C1",1,"不涉及","μ","","CMSCGEN 用 CORSIKA 拟合的动量/角分布参数化产生宇宙 μ。"),
]

def getit(key,pat=None):
    if key in bykey: return bykey[key]
    if pat:
        m=[it for t,it in bytitle.items() if norm(pat) in t]
        if m: return m[0]
    raise KeyError(key)

rows=[]
n=400
for key,theme,score,data,obj,code,concl in SPEC:
    it=getit(key)
    title=it.get("title","")
    # enrich arxiv twin
    twin=None
    if not (it.get("src")=="arxiv" and it.get("id")):
        twin=bytitle.get(norm(title))
        if twin is not None and not (twin.get("src")=="arxiv" and twin.get("id")): twin=None
    arx = it.get("id","") if it.get("src")=="arxiv" else (twin.get("id","") if twin else "")
    journal=it.get("journal") or (twin.get("journal") if twin else "") or ("arXiv preprint" if arx else "")
    year=str(it.get("year") or (twin.get("year") if twin else "") or "")
    m=re.findall(r"(19|20)\d{2}",journal or "")
    if m:
        # take last 4-digit year in journal
        ys=re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)",journal)
        if ys: year=ys[-1]
    cat=it.get("category","")
    n+=1
    rows.append({"编号":"P%03d"%n,"标题":title,"第一作者":fa(it.get("authors") or []),"年份":year,
                 "期刊或会议":journal,"类别":cat,"所属主题":theme,"相关度":str(score),"一句话结论":concl,
                 "数据需求":data,"对象":obj,"是否公开代码":code,"arXiv":arx})
with open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv","w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=["编号","标题","第一作者","年份","期刊或会议","类别","所属主题","相关度","一句话结论","数据需求","对象","是否公开代码","arXiv"])
    w.writeheader(); w.writerows(rows)
print("rows",len(rows))
from collections import Counter
print(Counter(r["相关度"] for r in rows), Counter(r["所属主题"].split(",")[0] for r in rows))
for r in rows[:5]+rows[-3:]: print(r["编号"],r["相关度"],r["年份"],"|",r["标题"][:60],"|",r["期刊或会议"][:40],"|",r["arXiv"])
