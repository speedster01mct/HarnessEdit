HarnessEdit F.1 真实照片定性实验方案
日期：2026-11-23；修订版 2

六个案例：相对时间推理；复杂室内局部改色；交错投影下的物体移除；菜单组合编辑；停车牌检查修正；简单彩椒改色。
照片均来自摄影来源，尚未运行四种方法。第二、第三例的效果描述为实测前假设。LaTeX 尚未修改。

共同设置：
每行 Source | Direct | Qwen PE-I2I | EditThinker | HarnessEdit，同一编辑器、照片版本、原始请求与匹配生成配置。
Workflow 为候选分析方向，正式标签由真实 trace 确认。需要复合能力时如实标为 HybridPE，不将指定 workflow 的执行写成自动路由。
同一裁剪、同一局部放大区域，不预设任何方法失败。生成调用、EditThinker 迭代数、时间分别记录。

排版：
两张跨栏图，每张三行五列。第一张 Reasoned / Constrained / SkillGuided；第二张 Hybrid / Verify / Direct。
每行上方为原始请求，HarnessEdit 下方为简短的真实辅助说明。Verify 案例增加 G1 → 检查 → G2。

01 ReasonedPE：真实闹钟：相对时间推理
照片：photos/01_reasoned_clock.jpg
来源：https://commons.wikimedia.org/wiki/File:2010-07-20_Black_windup_alarm_clock_face.jpg
作者与许可：Sun Ladder；CC BY-SA 3.0
原始请求（所有方法一致）：
Move the main clock hands forward by one hour and thirty minutes from the time shown. Keep the small alarm-setting dial, numerals, clock body, bells, and background unchanged.
用途：从照片读取主表盘约 10:10，再将相对时间要求转换为 11:40。输入指令不直接给出目标时间。
检查要点：
- 主表盘显示 11:40：分针指向 8，时针位于 11 与 12 之间相应位置。
- 上方小闹铃设定表盘及其指针保持不变。
- 数字、边框、铃铛和背景保持。
保存证据：
- Reason 的原始读数、时间计算及目标状态。
- 实际交给编辑器的指针位置说明。
构图：保留整个闹钟，五列统一放大主表盘。

02 ConstrainedPE：真实室内：遮挡下的沙发改色与同色家具保护
照片：photos/02_constrained_occluded_sofa.jpg
来源：https://unsplash.com/photos/a-living-room-with-a-red-couch-and-a-coffee-table-4JP1Dk-RW28
作者与许可：Brian J. Tromp；Unsplash License
原始请求（所有方法一致）：
Recolor only the upholstery of the large sofa on the left to deep teal. Preserve its shape, seams, and cushion arrangement. Keep the separate red armchair on the right unchanged, and preserve the plants, glass coffee table and its metal frame, tabletop objects, wall painting, floor, and lighting.
用途：目标为左侧大沙发。前景植物叶片与玻璃茶几遮挡部分沙发，右侧还有需要保持红色的独立扶手椅。核心需求是在复杂场景中约束修改范围、保护前景及同色非目标物体。
检查要点：
- 左侧大沙发可见的红色软包改为深青色，包括被植物和茶几分隔的可见片段，保留原有明暗。
- 右侧独立扶手椅保持红色。
- 植物细叶、玻璃茶几边缘和金属交叉支架保持，遮挡前后关系不变。
- 沙发的形状、缝线、坐垫排列、室内物体和相机视角保持。
保存证据：
- Constrain 输出中 require / preserve / free 的具体边界。
- 对植物与茶几遮挡、同色红色扶手椅保护的执行说明。
- 实际路由、最终编辑输入与真实输出。
构图：保留完整室内场景及右侧红色扶手椅。五列共同放大植物遮挡边界、茶几与沙发交界、右侧扶手椅三个区域。
各方法效果预期（未实测）：
Direct：可能完成主体改色，也可能连带改变右侧红色扶手椅，或在植物、茶几附近出现残红或颜色外溢。
Qwen PE-I2I：可能明确定位与保护范围并一次完成；仍需观察细叶、玻璃边界及被遮挡分隔的小片沙发区域。
EditThinker：可能修正明显的误改或漏改；多轮结果需检查茶几、植物及纹理是否出现附带变化。
HarnessEdit：若采用 ConstrainedPE，明确修改与保护边界可能改善主体完整改色及相邻区域保护。该预期没有硬掩码保证。

03 SkillGuidedPE：真实餐厅：餐椅移除与交错投影处理
照片：photos/03_skill_interleaved_chair_shadows.jpg
来源：https://unsplash.com/photos/dining-chairs-cast-long-shadows-on-a-rug-ADpYOzt-PO0
作者与许可：David Kristianto；Unsplash License
原始请求（所有方法一致）：
Remove the nearest dark wooden chair in the left foreground, including all of its visible parts, so that the scene looks as if it had never been there. Keep the other chairs, dining table and tabletop objects, rug, and room lighting unchanged.
用途：目标是左前景最近、靠背部分超出左边界的深色木椅。地面上多张餐椅与桌子的斜向投影交错，地毯边界增加纹理恢复要求。候选 skill 为 physical_effect_consistency，用于指导目标物体、接触阴影及关联投影的选择性处理。
检查要点：
- 删除左前景最近餐椅的全部可见部件，包括靠背、座面和椅腿。
- 移除可归属于目标椅子的投影与接触阴影，保留其余桌椅造成的遮光关系；重叠区域依据移除后的光照关系恢复。
- 保留右侧较远深色木椅、后方浅色椅子、餐桌及桌上物品。
- 地毯边缘、地面纹理与原有照明方向保持，不把全部深色区域整体抹亮。
保存证据：
- 实际选中的 skill ID 及任务化指导，候选为 physical_effect_consistency。
- 对目标椅体、投影归属、重叠区域和非目标阴影保护的说明。
- 实际路由、最终编辑输入与真实输出。
构图：输入保留完整投影和地毯交界。目标是左前景最近的椅子，不能与右侧较远椅子混淆。对所有方法统一放大椅腿接地区域、斜向投影交汇区及地毯边缘。
各方法效果预期（未实测）：
Direct：可能移除椅体，但残留部分细长投影；也可能在填补时抹去属于其他家具的暗部。
Qwen PE-I2I：可能主动补充关联阴影的处理要求并成功完成，需检查投影归属与重叠区域是否处理准确。
EditThinker：可能通过反馈发现明显残影并修复；难点是同时判断残影和应保留的其他家具投影。
HarnessEdit：若采用 SkillGuidedPE，物体—投影关联及非目标光照保护的指导可能改善局部物理一致性。复杂重叠区域仍取决于编辑器实现。

04 HybridPE：真实餐厅菜单：定位、版式与保护组合
照片：photos/04_hybrid_restaurant_menu.jpg
来源：https://commons.wikimedia.org/wiki/File:Chalkboard_menu_in_a_stone_walled_restaurant%2C_Vieux-Qu%C3%A9bec.jpg
作者与许可：Wilfredor；CC BY-SA 4.0
原始请求（所有方法一致）：
Rewrite only the upper section of the wooden-framed chalkboard, above its horizontal divider. Use white chalk lettering: a centered heading "LUNCH", followed by three evenly spaced rows with dish names on the left and prices right-aligned: SOUP — $6, SALAD — $8, PASTA — $12. Keep the lower kombucha section, wooden frame, hanging lamps, stone wall, and the rest of the scene unchanged.
用途：候选组合为 GroundTarget + Constrain + ConstructStructure：定位同一黑板的上半部分，建立标题及菜名—价格配对版式，保护下半部分与真实场景。具体组成以实际日志为准。
检查要点：
- 只修改横线以上的菜单区，下方 kombucha 区域不变。
- LUNCH 居中，三行依次 SOUP/$6、SALAD/$8、PASTA/$12。
- 菜名左对齐、价格右对齐，保持黑板透视和白色粉笔观感。
- 边框、吊灯、石墙与前景保持。
保存证据：
- 实际执行的互补 capability 及规范顺序。
- 定位描述、约束清单、实际结构辅助图与最终编辑输入。
构图：建议统一裁出包含完整黑板、相邻吊灯及一段石墙的区域；裁剪窗口在运行前确定并对四种方法相同。

05 VerifyPE：真实停车牌：多字段检查与修正
照片：photos/05_verify_parking_sign.jpg
来源：https://commons.wikimedia.org/wiki/File:Berkeley_Area_G_permit_parking_sign.JPG
作者与许可：BrokenSphere / Wikimedia Commons；CC BY-SA 3.0
原始请求（所有方法一致）：
On the parking sign, change "2 HOUR PARKING" to "3 HOUR PARKING", "8 AM–7 PM" to "9 AM–6 PM", and the large circled "G" to "H". Preserve all other wording, the green-and-white design, bolts, signpost, and background.
用途：提供可以逐字段核对的真实场景。只有真实运行启用 VerifyPE 并记录检查及第二次编辑，才能用作该 workflow 的展示。若首轮已完全正确，不预设或构造错误。
检查要点：
- 上方数字改为 3，HOUR PARKING 正确保留。
- 时间窗口完整为 9 AM–6 PM。
- 大圆圈内字母改为 H，小字和原有版式保持。
- 检查第二次编辑是否修复首轮实际遗漏，并避免破坏已正确区域。
保存证据：
- 第一次编辑图 G1。
- 实际检查反馈。
- 以 G1 为编辑基底的第二次编辑图 G2。
- 两次生成调用的真实记录。
构图：五列相同裁剪保留整个牌面；在 HarnessEdit 结果下额外展示 G1 → 检查 → G2 的真实局部。

06 DirectPE：真实彩椒：简单任务的低干预对照
照片：photos/06_direct_red_pepper.jpg
来源：https://commons.wikimedia.org/wiki/File:RedBellPepper.jpg
作者与许可：Renee Comet / National Cancer Institute；Public domain
原始请求（所有方法一致）：
Change the red bell pepper to yellow. Keep its green stem, shape, surface texture, lighting, and white background unchanged.
用途：单物体、明确属性改色任务检验按需省略辅助步骤。四种方法都可能得到相近质量，展示重点是实际辅助步骤及生成调用。DirectPE 仍有框架开销，不能据此声称比 Direct 基线更快。
检查要点：
- 果实变黄，原始绿色果柄保持。
- 形状、表面纹理、高光、取景和白底保持。
- 实际选择 DirectPE，未额外执行能力辅助。
保存证据：
- 实际路由、最终编辑输入。
- 辅助步骤数、编辑器调用数与实测时间。
构图：保留完整彩椒，无须复杂局部放大。
