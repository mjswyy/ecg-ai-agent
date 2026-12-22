# 第六章 质量保障与工程实践
本章讨论系统的质量保障。医疗人工智能的特殊性在于：指标好看并不等于系统可用，一次“看起来合理的错误输出”可能造成实际伤害。本文因此把缺陷发现与安全约束作为独立的一章，而不是附录里的说明。
## 第一节 审查驱动的缺陷治理
### 一、五轮独立审查
在系统基本成型后，本文组织了五轮相互独立的代码审查。每轮由若干名审查员在不参考历史报告的前提下，逐行通读代码与文档，只读验证问题是否真实存在，不执行训练与网络请求。表14 汇总了各轮的发现数量与主要红线。
表14  五轮独立审查的结果
| 轮次 | 严重 | 中等 | 轻微 | 主要红线问题 |
| 第一轮 | 28 | 159 | 193 | INCART 预处理受损、模型数字与产物不一致 |
| 第二轮 | 17 | 47 | 79 | 标签体系与官方评分集不符、记录级划分泄漏、报告臂真值泄漏 |
| 第三轮 | 8 | 21 | 42 | 分类器失败被包装为“常规随访”、两套划分并存矛盾 |
| 第四轮 | 9 | 33 | 59 | 双契约不兼容、检查点加载静默降级、幻觉率分母错配 |
| 第五轮 | 2 | 14 | 42 | QT 门控漏判、提炼校验必然崩溃 |
注：第二轮的 17/47/79 取自该轮报告的模块合计行；第一至五轮的统计口径不完全一致，宜看趋势而非逐格比较。
严重问题的数量依次为 28、17、8、9、2，呈现明显的收敛趋势。收敛并不是因为代码写得越来越小心，而是因为每一轮都把上一轮的缺陷转化为可执行的检查项。
### 二、定向复检与“修复引入新缺陷”
每轮修复之后，本文还会安排定向复检：由独立的复检员逐处实测本轮修改，重点看“修改本身是否引入新问题”。四轮复检的新发现问题数依次为 14、9、12、0，各轮实测修复点依次为 145、16、50、16 处（累计 227 处）。最后一轮复检未发现新问题，标志着“检查—修复—新缺陷—再检查”的循环收敛。
这个过程留下了几条可复用的经验。其一，修复引入的新缺陷往往比原缺陷更隐蔽：例如在重算脚本中引用了未定义的日志对象，导致每次运行都崩溃；又如随机种子的重播种写错了属性名，代码不报错，只是静默地不再起作用。其二，任何“静默回退”都是风险：检查点加载失败时回退到不安全的加载方式，看似提高了兼容性，实际打开了任意代码执行的入口。其三，分母与分子必须同源：幻觉率的检测模式从五类扩到八类，而分母仍按五类统计，结果算出大于 100% 的比率——这类错误只能靠“指标越界即视为缺陷”的机械检查发现。
### 三、可执行的质量证据
为避免“审查结论停留在文字”，本文为每条红线配备了可重复执行的验证脚本：安全类（噪声与导联脱落不得产出假心率）、回归类（修复不得影响正常路径）、知识库类（方向敏感类别不得含对侧判据）、数据类（条数、标签一致性与填充正确性）。这些脚本构成了一套轻量回归测试，任何一次改动都可以在数分钟内确认没有破坏既有保证。
## 第二节 医疗安全设计
本节把散落在各章的安全约束集中陈述，它们构成本系统的“红线”。
### 一、测量失败必须显式
任何测量工具的失败都必须以空值加不足标志的形式返回，禁止用零值或默认值顶替。聚合层把“成功返回但标记不足”与“抛出异常”同等计为失败；报告层在对应位置显示“测量失败”而非数字。这条规则的代价是演示时偶尔出现“测不出”，收益是系统永远不会给出一个来源不明的数值。
### 二、分类失败不得包装为正常
若分类器未运行或运行失败，最终建议必须明确写出“分析未完成，请勿据此排除异常”。早期实现把分类失败与“未见异常”合并处理，输出“建议常规随访”，这是把系统的无能伪装成医学结论，属于不可接受的设计。
### 三、真值不得进入推理路径
演示系统提供参考答案页签，但官方标注只写界面，不进入提示、不进入发现层。原因已在第四章说明：一旦真值进入推理路径，白名单不变量与全部评测口径同时失效。这条约束以注释与函数边界的形式固化在代码中，避免后来者“顺手”把它接进提示。
### 四、阈值与情境的定标边界
逐类阈值只能在验证集上确定；情境字段只能影响风险与建议层；紧急度答案字段不得注入提示。三条边界的共同点是：它们都决定了“系统能知道什么”，而不是“系统能说得多好”。一旦越界，指标会变好，结论会变假。
## 第三节 可复现性
### 一、产物链
本文要求每个数字都能追溯到具体脚本与输出文件。分类指标对应特征缓存与分类头训练脚本，跨源指标对应逐源评估脚本，Agent 指标对应评测脚本与其记录文件，知识库规模对应编译产物。论文中的表格与图中数字均可由这些产物复算，不依赖人工记录。
### 二、缓存与串行
评测脚本对模型响应做内容级缓存，缓存键包含提示全文、温度与模型名。三臂实验共用同一缓存文件，因此必须串行执行——若并行运行，两个臂会互相命中对方写入的缓存，指标随即失真。这一约束在脚本层面以说明与串行调度实现，并在文档中显著标注。
### 三、划分与清单的锚点
患者级划分的锚点文件被固定下来，脚本在写回前做三重断言（总数、三划分条数、泄漏为零），任一不符即终止。清单文件、特征缓存与评估集之间的行对齐一律按记录标识而非行号，避免不同写回顺序造成错位。
## 第四节 本章小结
本章说明了系统的质量保障机制：五轮独立审查把严重问题从 28 条收敛到 2 条，四轮定向复检把新发现问题从 14 条收敛到 0 条；四条安全红线（测量失败显式、分类失败不包装、真值不进推理、定标边界）被固化为代码约束；产物链、缓存策略与划分锚点保证了可复现性。这些工作不产生新的指标，却决定了已有指标是否值得相信。
# 第七章 总结与展望
## 第一节 工作总结
本文围绕“情境感知与自主交互学习”的目标，设计并实现了一个面向心电图分析的 AI Agent。工作的实质可以概括为一句话：把“看到了什么”与“该怎么办”分开，并让前者可追溯、后者可验证。
在数据层，本文按官方评分集重建了 27 类标签体系，剔除无评分类标签的记录得到 37 749 条有效样本，并以患者为单位重建划分（30 232、3 763、3 754），用三重断言保证口径固定。在模型层，本文采用 ECGFounder 冻结特征加轻量分类头的范式，取得测试集宏平均 AUC 0.9456、Top-5 命中率 97.66% 的结果，并通过六变体消融厘清了元数据增益的真实来源——年龄与性别对波形分类没有帮助，情境的价值不在发现层。在知识层，本文构建了覆盖 27 类、含 595 条判据与 174 份来源的分级可信知识库，用方向序列门解决了左右对称类别的判据污染问题。在决策层，本文以 ReAct 结构组织规划、工具调用与反思，用白名单约束把“发现层只能来自分类器阳性”变成系统不变量，并给出测量失败显式、分类失败不包装等安全规则。在评测层，本文建立了五维评测、三臂对照与情境敏感性基准，用可计算的指标回答“系统是否真的随情境调整、是否编造了不存在的东西”。
实验结果表明：系统在 130 条记录上注入纠错 7/7（对照 4.07%）、数值幻觉 1.21%、发现层 Top-5 93.08%；三臂报告质量评分为 3.369、3.377 与 3.177，依据性三臂均最高；情境基准上发现层越界编造为 0（570/570），紧急度单调性违例为 0，情境敏感性 97.5%。
## 第二节 研究的局限性
本文的局限同样需要明确陈述。
第一，外部验证不足。MIMIC-IV-ECG 仅完成了基于 150 类原始头的零样本域分析（n=500，与 CinC 同规模对照），因类别空间与本文 27 类不一致，未将其作为结论依据；27 类口径下的跨库有监督迁移尚未验证。因此“跨中心泛化”的结论主要基于同源六子集的分解，证据强度有限。
第二，评测规模有限。Agent 五维评测仅 130 条记录，情境基准仅 40 条记录，虽然覆盖全部类别，但统计功效不足以支撑细粒度结论；报告质量评分依赖语言模型判官，本身存在评分噪声。
第三，缺少临床医生参与。情境基准的紧急度规则来自共识性硬规则（如急诊不低于体检），而非医生逐例标注；风险层与建议层的临床合理性仍需前瞻性评估。
第四，幻觉尚未归零。约 1% 的数值声明未被工具锚定，实测 6 条全部是“电轴度数”——工具链不提供电轴测量，模型却倾向于给出具体角度。这说明“未测量即声明”的抑制仍需从输出模式层面强制约束。
第五，架构尚未完全收口。评测采用“直调工具 + 直调模型”的路径，与框架层的 ReAct 实现是两套代码；分类器尚未注册到工具注册表。这一分离在方法学上是诚实的（评测不受框架实现影响），但在工程上是债务。
第六，知识库的内容质量不均。个别类别的定义粒度偏粗，来源数偏少（最少的类别仅一份来源），且知识以英文资料为主，中文本地化尚未系统开展。
## 第三节 未来工作
围绕上述局限，后续工作可从四个方向推进。
其一，补强外部验证。在获得 MIMIC-IV-ECG 数据后重跑域分析，并设计跨库有监督迁移实验；同时补充不同信噪比、导联脱落比例下的鲁棒性曲线，量化系统在真实采集条件下的退化边界。
其二，改进小样本类别与跨源泛化。针对长尾分布引入重采样、代价敏感损失或标签相关性建模；针对批次漂移设计在线监测与定期重校准机制，而不假设一次训练长期有效。
其三，把安全约束前移。将“未测量即声明”从提示约束升级为输出模式约束：报告模板中电轴、PR、QRS 等字段默认填“未测量”，只有工具返回数值时才允许改写；并用规则校验器在渲染前拦截一切无来源的数值。
其四，收口架构并扩大评测。把分类器注册进工具注册表，使演示、评测与框架三条路径共用同一套工具契约；把情境基准扩展到百条量级并邀请临床医生抽检，同时引入清单式判分以降低判官噪声。更进一步，可探索把“情境”从提示字段升级为结构化输入（如结构化病史、检验指标），让风险层真正建立在多源证据之上。
从更长远的角度看，本文提出的分层思路并不局限于心电图。凡是“客观测量 + 处境决策”并存的场景，都可以沿用同一套结构：确定性工具负责可追溯的测量，基础模型负责表征与判别，分级知识库负责提供可引用的依据，语言模型负责组织语言与交互，而系统约束负责保证四者不越界。
# 参考文献
[1] 中国心血管健康与疾病报告编写组. 中国心血管健康与疾病报告2022概要[J]. 中国循环杂志, 2023, 38(6): 583-612.
[2] Hannun A Y, Rajpurkar P, Haghpanahi M, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network[J]. Nature Medicine, 2019, 25(1): 65-69.
[3] Ribeiro A H, Ribeiro M H, Paixão G M M, et al. Automatic diagnosis of the 12-lead ECG using a deep neural network[J]. Nature Communications, 2020, 11(1): 1760.
[4] Perez Alday E A, Gu A, Shah A J, et al. Classification of 12-lead ECGs: the PhysioNet/Computing in Cardiology Challenge 2020[J]. Physiological Measurement, 2021, 41(12): 124003.
[5] Li J, Aguirre A D, Moura Junior V, et al. An electrocardiogram foundation model built on over 10 million recordings[J]. NEJM AI, 2025, 2(7): AIoa2401033.
[6] He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 770-778.
[7] Ismail Fawaz H, Lucas B, Forestier G, et al. InceptionTime: finding AlexNet for time series classification[J]. Data Mining and Knowledge Discovery, 2020, 34(6): 1936-1962.
[8] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems 30. 2017: 5998-6008.
[9] Strodthoff N, Wagner P, Schaeffter T, et al. Deep learning for ECG analysis: benchmarks and insights from PTB-XL[J]. IEEE Journal of Biomedical and Health Informatics, 2021, 25(5): 1519-1528.
[10] Radford A, Kim J W, Hallacy C, et al. Learning transferable visual models from natural language supervision[C]//Proceedings of the 38th International Conference on Machine Learning (PMLR 139). 2021: 8748-8763.
[11] Singhal K, Azizi S, Tu T, et al. Large language models encode clinical knowledge[J]. Nature, 2023, 620(7972): 172-180.
[12] Thirunavukarasu A J, Ting D S J, Elangovan K, et al. Large language models in medicine[J]. Nature Medicine, 2023, 29(8): 1930-1940.
[13] Ji Z, Lee N, Ishii E, et al. Survey of hallucination in natural language generation[J]. ACM Computing Surveys, 2023, 55(12): 248:1-248:38.
[14] Lewis P, Perez E, Piktus A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//Advances in Neural Information Processing Systems 33. 2020: 9459-9474.
[15] Yao S, Zhao J, Yu D, et al. ReAct: synergizing reasoning and acting in language models[C]//The Eleventh International Conference on Learning Representations (ICLR). 2023.
[16] Wagner P, Strodthoff N, Bousseljot R D, et al. PTB-XL, a large publicly available electrocardiography dataset[J]. Scientific Data, 2020, 7(1): 154.
[17] Goldberger A L, Amaral L A N, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals[J]. Circulation, 2000, 101(23): e215-e220.
[18] ECGpedia. ECGpedia: a free electrocardiography textbook and reference[EB/OL]. [2026-12-11]. https://en.ecgpedia.org/.
[19] LITFL. LITFL ECG library[EB/OL]. [2026-12-11]. https://litfl.com/ecg-library/.
[20] DeepSeek-AI. DeepSeek-V3 technical report[R/OL]. arXiv:2412.19437, 2024. https://arxiv.org/abs/2412.19437.
# 附录
## 附录A  主要符号与缩写
表15  主要符号与缩写
| 缩写 | 含义 |
| ECG | 心电图（Electrocardiogram） |
| AUC | 受试者工作特征曲线下面积 |
| CI | 置信区间 |
| MLP | 多层感知机 |
| LLM | 大语言模型 |
| RAG | 检索增强生成 |
| ReAct | 推理与行动交替的智能体范式 |
| HRV | 心率变异性 |
| SDNN | RR 间期标准差 |
| QTc | 校正后的 QT 间期 |
| SNOMED CT | 系统化医学术语集 |
## 附录B  主要脚本清单
表16  主要脚本与作用
| 文件 | 作用 |
| preprocess_data_5k.py | 官方协议预处理，生成 500 Hz、5 000 点信号 |
| patient_level_split.py | 患者级划分与三重断言 |
| relabel_official_27.py | 按官方评分集重贴标签 |
| train_ecgfounder_head.py | 冻结特征加分类头训练，输出逐类阈值 |
| eval_agent_llm.py | Agent 五维评测 |
| eval_agent_context.py | 情境敏感性基准 |
| rejudge_with_rubric.py | 报告质量复评 |
| crawl_knowledge.py / distill_knowledge.py / compile_knowledge.py | 知识库采集、提炼与编译 |
| verify_kb_direction.py | 知识库方向一致性验证 |
| web_demo/app.py | 演示系统 |
# 致谢
我在中国科大读书的四年时间转瞬即逝，在这四年的本科生涯里学会了很多，在此我要对指导过我的老师，帮助过我的同学，照顾过我的朋友说一声谢谢。
首先感谢我的导师谢洪老师对我的悉心教诲，激发了我对科学研究的兴趣和对科研工作的责任感。此论文是在导师的指导下完成的，在实验结果的讨论、论文的结构、撰写和修改等方面都提出了宝贵的意见，也提供了很多的帮助。导师认真严谨的科研态度，敏锐的科学洞察力，独到的见解使我受益良多，也会深刻影响我以后的工作和生活。在此表达我最诚挚的谢意！
2026 年 12 月
