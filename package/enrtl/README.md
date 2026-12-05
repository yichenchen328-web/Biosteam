# enrtl 包：使用说明

阶段 4 的打包结果（2026-12-05）。step 1–3 写好的函数原样搬进这个包，只新增了一个总入口 `ENRTL` 类。step 文件夹里的旧代码和检查脚本都还在，没有改动。

## 文件结构

```
code\
  enrtl\                   ← 包本身
    __init__.py            对外接口：ENRTL、parameters
    core.py                局部组成项 + 长程项（来自 step 1，含 Bollas 修正）
    temperature.py         τ 的温度依赖、水的密度（来自 step 2）
    solvents.py            溶剂数据、混合溶剂物性、Born 项、浓度换算（来自 step 3）
    model.py               ENRTL 类（新写的，只负责把上面的函数按顺序串起来）
    parameters.py          文献参数表（Chen & Song 2004 表 1–3，Chen 1986 表 1）
  enrtl_tests\
    test_equivalence.py    打包检查：新包和 step 1–3 的结果必须一致
  examples\
    example_enrtl.py       三个用法示例
```

## 数据输入：四样东西

```python
import sys; sys.path.insert(0, r'F:\Chem Eng\Yoel research\eNRTL\code')
from enrtl import ENRTL, parameters as lit

model = ENRTL(
    solvents=['Water', 'Methanol'],                     # ① 溶剂（分子）
    ions={'K+': 1, 'Cl-': -1},                          # ② 离子和电荷
    parameters=lit.combine(lit.WATER_METHANOL,          # ③ 二元参数
                           lit.CHEN_SONG_2004_WATER,
                           lit.CHEN_SONG_2004_METHANOL),
    salts={'KCl': {'K+': 1, 'Cl-': 1}},                 # ④ 盐由哪些离子组成（用质量摩尔浓度输入时才需要）
)
```

**① 溶剂**：名字必须在 `solvents.SOLVENTS` 里，目前有 Water、Methanol、Ethanol，而且必须包含 Water，因为离子的参考态是"在水中无限稀释"。要加新溶剂，在 `SOLVENTS` 里补分子量和介电常数的三个系数，在 `solvent_density` 里补密度。

**② 离子**：字典 {名字: 带符号的电荷}，如 `{'Na+': 1, 'SO4-2': -2}`。混合溶剂里要用 Born 项，离子必须在 `BORN_RADIUS` 里有半径；单一溶剂不需要。

**③ 参数**：一个字典装所有二元对，键的形状决定类型：

| 键 | 类型 | 值 |
|---|---|---|
| `('Water', 'Methanol')` | 分子–分子 | (τ_12, τ_21, α)，τ_12 = 分子 1 在分子 2 周围 |
| `('Water', ('K+', 'Cl-'))` | 分子–盐，**阳离子在前** | (τ_m,ca, τ_ca,m, α) |
| `(('Na+', 'Cl-'), ('K+', 'Cl-'))` | 盐–盐（必须有共同离子） | (τ_12, τ_21, α) |

τ 可以是数字，也可以带温度：`('ab', a, b)` 表示 τ = a + b/T；`('cg', ΔG/Rθ, ΔH/Rθ, ΔCp/R)` 表示 Chen (1986) 的 Clarke–Glew 形式，数字照抄论文表格即可。
- 没给的对 τ = 0，也就是"没有相互作用信息"。溶剂–盐对缺参数时会发警告。
- 参数表里涉及本模型没有的物种的对会自动跳过（记在 `model.unused_parameters`），所以可以把整张文献表直接传进去。
- 自己拟合的参数用同样格式写一个字典，再用 `lit.combine(文献表, 自己的表)` 合并；后面的会覆盖前面的。

**④ 盐**：`{'KCl': {'K+': 1, 'Cl-': 1}, 'Na2SO4': {'Na+': 2, 'SO4-2': 1}}`，数字是化学计量数。程序会检查电中性。

## 计算：两种输入方式

**方式 A：质量摩尔浓度（实验数据最常用）**

```python
model.gamma_pm({'KCl': 1.0}, T=298.15, w_solvents={'Water': 0.6, 'Methanol': 0.4})
# → {'KCl': 1.8052...}
```
- 浓度单位：mol / kg **混合溶剂**（不含盐）；
- `w_solvents`：不含盐的溶剂质量分数。只有一种溶剂时可以不写；
- 返回每种盐的平均离子活度系数（质量摩尔浓度尺度）。

**方式 B：真实物种的摩尔分数（BioSTEAM 以后会这样调用）**

```python
x = model.x_from_molality({'KCl': 1.0}, {'Water': 0.6, 'Methanol': 0.4})   # 也可以自己给 x
gamma = model.gamma(x, T=298.15)        # 每个物种的活度系数，顺序同 model.names
ln_gamma = model.ln_gamma(x, T=298.15)
```
- `x` 的顺序 = `model.names` = 溶剂（按给定顺序）+ 离子（按给定顺序），和为 1，电中性；
- 分子用对称参考态（纯液体），离子用非对称参考态（水中无限稀释），都是摩尔分数尺度。

## 选项（创建模型时设置）

| 选项 | 默认 | 作用 | 记录 |
|---|---|---|---|
| `born` | True | 混合溶剂中加 Born 项；单一溶剂时本来就是 0，自动跳过 | 决策 D-2 |
| `volume_rule` | `'chen_song_2004'` | 混合溶剂密度：论文式 62；`'ideal'` = 理想摩尔体积加和（IDAES 的做法） | D-3、I-7 |
| `molality_rule` | `'chen_song_2004'` | 混合溶剂中 γ± 换到质量摩尔浓度尺度：论文式 71；`'consistent'` 多加 ln(M_s/M_W) | I-9 |
| `reference_solvent` | `'Water'` | 离子参考态所在的溶剂 | |
| `alpha_default` | 0.2 | 没给的对的 α | |
| `warn_missing` | True | 溶剂–盐对缺参数时警告 | |

默认值全部按论文，保证能复现 Chen & Song (2004)。

## 和 step 1–3 的差别

- step 1 用固定水密度 0.997 g/cm³，包里统一用 Kell (1975)，25 °C 时为 0.997045。所以纯水 25 °C 的结果和 step 1 差约 2e-5（相对），和 step 2、step 3 完全一致。
- 单一溶剂时不再计算 Born 项（原来算出来也是 0），因此 SO4²⁻ 等没有 Born 半径的离子在纯水中可以用。
- 新增 `volume_rule`、`molality_rule` 两个选项，默认值等于原来的做法。

## 打包检查

在 `code` 文件夹运行 `python enrtl_tests\test_equivalence.py`（或 `python -m pytest enrtl_tests -q`），应为 5/5：
1. 混合溶剂、两种盐、三个温度，和 step 3 完全一致（差 0）；
2. 纯水、NaCl + Na2SO4、0–100 °C，和 step 2 一致（差 < 1e-15）；
3. 纯水 25 °C，和 step 1 差 1.7e-5（只来自水密度）；
4. 三个选项的行为正确；
5. 错误输入会报错（未知溶剂、缺水、阴离子写在前、盐不电中性、x 不电中性）。

`examples\example_enrtl.py` 的输出和 `interface.md` 里记录的期望值逐位一致（NaCl 随温度 0.6308…0.6258；KCl 在水–甲醇中 0.7690…14.6072）。
