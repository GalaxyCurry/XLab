# CT影像常见伪影及校正方案
**文档版本**：V2.1   
**更新日期**：2026年05月09日  
**适用范围**：锥形束CT（CBCT）、扇形束CT、螺旋CT影像的伪影分析与校正方案归档  
**术语说明**：首次出现的专业缩写均标注全称，全文统一采用放射影像行业标准术语「校正」，对应英文Calibration/Correction

---

## 核心伪影信息速览表
| 伪影类型 | 核心成因 | 对影像的核心影响 | 首选校正方案 |
| :--- | :--- | :--- | :--- |
| 杯状伪影 | X射线多能谱硬化、散射光子干扰 | 破坏组织灰度均匀性，CT值定量精度下降 | 水模束硬化校正+散射校正 |
| 硬化伪影 | 高原子序数物质（骨/金属）引发的强非线性硬化 | 产生条状/暗带伪影，掩盖周边组织细节，干扰病灶诊断 | 骨硬化双材料分解校正+金属区域投影插值校正 |
| 环状伪影 | 探测器像元增益/响应不一致、坏点、平场校正偏差 | 降低空间分辨率，干扰均匀组织内微小病灶检出 | 探测器增益标定+极坐标环带检测校正 |
| 截断伪影 | 扫描物体超出探测器横向视野，投影数据不完整 | 图像边缘灰度偏移、轮廓失真、条状伪影 | 投影域平滑延拓填充+先验约束迭代重建 |
| 几何伪影 | 系统几何参数偏差（旋转中心偏移、探测器倾斜等） | 图像模糊、边缘重影、空间分辨率下降、几何失真 | 高精度几何标定+系统参数迭代优化 |

---

## 目录
1.  [杯状伪影（Cupping Artifact）](#1-杯状伪影cupping-artifact)
2.  [硬化伪影（Beam Hardening Artifact）](#2-硬化伪影beam-hardening-artifact)
3.  [环状伪影（Ring Artifact）](#3-环状伪影ring-artifact)
4.  [截断伪影（Truncation Artifact）](#4-截断伪影truncation-artifact)
5.  [几何伪影（Geometric Artifact）](#5-几何伪影geometric-artifact)

---

## 1. 杯状伪影（Cupping Artifact）
### 1.1 伪影定义与核心成因
杯状伪影是CT影像最基础的非线性伪影，核心源于**X射线连续能谱的光束硬化效应**与**散射光子干扰**：
- X射线为宽谱连续能谱，穿透均匀物质时，低能光子优先被光电效应吸收，射线有效能量随穿透深度升高（即光束硬化），导致衰减测量值与滤波反投影（FBP）重建的单能假设出现非线性偏差；
- 散射光子会进一步破坏投影数据的线性关系，加剧图像中心与边缘的灰度差，最终重建后呈现**中心灰度偏低、边缘偏高的杯口状凹陷**。

### 1.2 典型影像特征
均匀模体/组织影像中出现同心圆状的灰度凹陷，整体呈现"杯型"分布，无清晰边界，伴随整体CT值均匀性下降。

### 1.3 核心校正方案及原理
| 校正方案 | 核心实现原理 | 适用场景 |
| :--- | :--- | :--- |
| 水模束硬化校正 | 通过均匀水模扫描数据，拟合多能谱衰减非线性曲线，建立校正查找表（LUT），对临床投影数据逐像素校正，消除硬化带来的非线性偏差 | 全身CT、头部CT的常规基础校正，临床设备标配方案 |
| 散射校正 | 采用反散射栅硬件抑制、散射核卷积估计、蒙特卡洛模拟散射分离等方法，扣除投影中的散射光子成分，恢复投影数据的线性关系 | CBCT影像、大视野体部扫描，散射占比高的场景 |

### 1.4 校正效果验证示例
<details open>
<summary><b>▌ 点击展开/折叠示例图集</b></summary>
<p align="center">
  <b>▌ 杯状伪影原始数据示例</b><br>
  <img src="CA/CAExample.png" width="350px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="杯状伪影原始示例1" title="杯状伪影原始示例1" />
  <img src="CA/CAExample2.png" width="350px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="杯状伪影原始示例2" title="杯状伪影原始示例2" />
  <br><i>图1-1 杯状伪影原始影像示例</i>
</p>

<p align="center">
  <b>▌ 水模束硬化校正验证</b><br>
  <img src="CA/water_phantom.png" width="400px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 0;" alt="水模束硬化校正专用水模数据" title="水模束硬化校正专用水模数据" />
  <br><i>图1-2 束硬化校正专用均匀水模扫描数据</i>
  <br><br>
  <img src="CA/water_postlog_lineChart.png" width="450px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 0;" alt="水模数据postlog校正前后折线对比" title="水模数据postlog校正前后折线对比" />
  <br><i>图1-3 水模postlog数据校正前后线性度对比</i>
</p>

<p align="center">
  <b>▌ 散射校正效果对比</b><br>
  <img src="CA/grid_compare.png" width="400px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 0;" alt="散射校正网格模体效果对比" title="散射校正网格模体效果对比" />
  <br><i>图1-4 网格模体散射校正前后效果对比</i>
  <br><br>
  <img src="CA/rec_brain.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="脑部影像杯状伪影校正前" title="脑部影像杯状伪影校正前" />
  <img src="CA/rec_brain_rectify.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="脑部影像杯状伪影校正后" title="脑部影像杯状伪影校正后" />
  <br><i>图1-5 脑部影像杯状伪影校正前后对比（左：校正前，右：校正后）</i>
</p>
</details>

---

## 2. 硬化伪影（Beam Hardening Artifact）
### 2.1 伪影定义与核心成因
硬化伪影是杯状伪影的极端表现形式，由**高原子序数（高Z）物质**引发的强非线性光束硬化导致，分为两类：
- 骨硬化伪影：颅骨、脊柱、骨盆等高密度骨组织与软组织的衰减系数差异极大，引发局部强硬化，在骨组织边缘产生放射状条状伪影、暗带伪影；
- 金属硬化伪影：金属植入物、假牙、钢板、支架等异物的衰减系数远高于人体组织，几乎完全吸收低能光子，引发剧烈的硬化效应与投影数据饱和，产生严重的放射状条纹伪影，甚至掩盖周边组织。

### 2.2 典型影像特征
高Z物质周边出现放射状、条状、暗带状伪影，CT值出现严重偏差，金属伪影常伴随投影饱和导致的黑洞与亮线。

### 2.3 核心校正方案及原理
| 校正方案 | 核心实现原理 | 适用场景 |
| :--- | :--- | :--- |
| 骨硬化校正 | 采用软组织-骨双材料分解算法，分离投影数据中的骨与软组织成分，分别进行硬化校正；结合水模预校准的硬化LUT，修正骨组织带来的非线性衰减 | 头部CT、脊柱CT等含高密度骨组织的常规扫描 |
| 金属硬化校正 | 先通过阈值分割/深度学习识别金属区域，对金属投影进行插值补全，结合迭代重建算法约束伪影区域的图像平滑度，抑制条纹伪影 | 含金属植入物、牙科修复体、骨科钢板的CT扫描 |

### 2.4 校正效果验证示例
<details open>
<summary><b>▌ 点击展开/折叠示例图集</b></summary>
<p align="center">
  <b>▌ 硬化伪影原始数据示例</b><br>
  <img src="BHA/BHAExample.png" width="350px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="硬化伪影原始示例1" title="硬化伪影原始示例1" />
  <img src="BHA/BHAExample2.png" width="350px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="硬化伪影原始示例2" title="硬化伪影原始示例2" />
  <img src="BHA/BHAExample3.png" width="350px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="硬化伪影原始示例3" title="硬化伪影原始示例3" />
  <br><i>图2-1 骨/金属硬化伪影原始影像示例</i>
</p>

<p align="center">
  <b>▌ 校正效果对比验证</b><br>
  <img src="BHA/BHAExample.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="硬化伪影校正前原始图" title="硬化伪影校正前原始图" />
  <img src="BHA/rec_brain_skull_rectify.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="脑部颅骨硬化校正效果图" title="水模束硬化校正效果图" />
  <img src="BHA/rec_prefect.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="硬化伪影理想校正效果图" title="脑部颅骨硬化校正效果图" />
  <br><i>图2-2 硬化伪影校正流程效果对比（左：校正前，中：水模束硬化校正后，右：颅骨硬化校正效果）</i>
</p>
</details>

---

## 3. 环状伪影（Ring Artifact）
### 3.1 伪影定义与核心成因
环状伪影是CBCT/平板探测器CT的典型伪影，核心源于**探测器像元的响应不一致**：
- 探测器各像元的增益、暗电流、响应线性度存在偏差，平场校正未完全补偿；
- 探测器存在坏点、坏线，或闪烁体存在不均匀性；
- 旋转扫描过程中，响应偏差的像元在极坐标下形成以旋转中心为圆心的同心圆环。

### 3.2 典型影像特征
影像中出现以旋转中心为圆心的、连续/断续的同心圆环，均匀组织区域尤为明显，环的粗细与异常像元的数量对应。

### 3.3 核心校正方案及原理
1.  **探测器前置标定校正**：通过暗场、平场扫描完成探测器增益与暗电流标定，修正像元响应偏差，从源头抑制环状伪影，是基础方案；
2.  **投影域校正**：对正弦图（Sinogram）进行行方向的多项式拟合、中值滤波，消除像元响应带来的行方向固定偏差；
3.  **重建域校正**：将影像转换至极坐标，对环带方向进行中值滤波/高斯滤波，检测并修正环带异常区域，再转换回笛卡尔坐标，是临床后处理常用方案。

### 3.4 校正效果验证示例
<details open>
<summary><b>▌ 点击展开/折叠示例图集</b></summary>
<p align="center">
  <img src="RA/RAExample.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="环状伪影原始示例1" title="环状伪影原始示例1" />
  <img src="RA/RAExample2.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="环状伪影原始示例2" title="环状伪影原始示例2" />
  <br><i>图3-1 环状伪影原始影像示例</i>
  <br><br>
  <img src="RA/RAExample_rectify.png" width="450px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 0;" alt="环状伪影校正效果图" title="环状伪影校正效果图" />
  <br><i>图3-2 环状伪影校正后影像效果</i>
</p>
</details>

---

## 4. 截断伪影（Truncation Artifact）
### 4.1 伪影定义与核心成因
截断伪影又称视野外伪影，核心源于**投影数据的横向截断**：当扫描物体的横向尺寸超出探测器的有效视野（FOV），投影数据的左右两端被截断，导致FBP重建所需的投影数据不完整，违反了傅里叶切片定理的完整性要求。

### 4.2 典型影像特征
图像边缘出现严重的灰度偏移、明暗相间的条状伪影、物体轮廓失真，靠近截断边缘的区域CT值偏差尤为显著，严重时会向图像中心扩散。

### 4.3 核心校正方案及原理
1.  **投影域填充延拓**：对截断的投影数据进行对称填充、平滑延拓、基于人体轮廓的先验延拓，补全截断区域的投影数据，是最常用的快速校正方案；
2.  **迭代重建约束**：在迭代重建过程中，加入视野外区域的先验约束（如平滑度约束、CT值范围约束），抑制截断带来的伪影；
3.  **过扫描模式**：通过机架旋转角度补偿，获取完整的投影数据，从硬件层面避免截断，适用于新型CT设备。

### 4.4 校正效果验证示例
<details open>
<summary><b>▌ 点击展开/折叠示例图集</b></summary>
<p align="center">
  <b>▌ 截断伪影原始数据示例</b><br>
  <img src="TA/TAExample.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="截断伪影原始示例1" title="截断伪影原始示例1" />
  <img src="TA/TAExample2.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="截断伪影原始示例2" title="截断伪影原始示例2" />
  <br><i>图4-1 截断伪影原始影像示例</i>
</p>

<p align="center">
  <b>▌ 填充校正预处理效果</b><br>
  <img src="TA/sgm_padding.png" width="450px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 0;" alt="SGM填充预处理效果图" title="SGM填充预处理效果图" />
  <br><i>图4-2 正弦图SGM填充延拓预处理效果</i>
</p>

<p align="center">
  <b>▌ 重建校正效果对比</b><br>
  <img src="TA/padding_recon.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="填充后重建效果图" title="填充后重建效果图" />
  <img src="TA/recon_crop.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="重建后裁剪还原效果图" title="重建后裁剪还原效果图" />
  <br><i>图4-3 填充校正重建效果（左：填充后重建，右：重建后裁剪还原）</i>
  <br><br>
  <img src="TA/padding_compare.png" width="450px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 0;" alt="截断伪影填充校正效果对比" title="截断伪影填充校正效果对比" />
  <br><i>图4-4 不同填充算法的截断伪影校正效果对比</i>
</p>
</details>

---

## 5. 几何伪影（Geometric Artifact）
### 5.1 伪影定义与核心成因
几何伪影源于**CT系统的实际几何参数与重建算法的理想模型不匹配**，核心影响参数包括：射线源到探测器距离（SID）、射线源到旋转中心距离（SOD）、旋转中心偏移、探测器倾斜/偏转、机架旋转非匀速、抖动等。参数偏差会导致投影数据的空间位置匹配错误，重建后出现几何失真与伪影。

### 5.2 典型影像特征
图像整体模糊、空间分辨率下降、物体边缘重影、双轮廓、几何尺寸失真，严重时出现条状伪影，全FOV范围内均有表现。

### 5.3 核心校正方案及原理
1.  **高精度几何标定**：采用专用几何标定模体（如针孔模体、格栅模体），通过扫描数据求解系统的6个自由度几何参数，建立精准的系统几何模型，是核心校正方案；
2.  **旋转中心校正**：通过模体扫描或临床数据，求解旋转中心的横向/纵向偏移，修正重建算法的旋转中心参数，是基础必做校正；
3.  **迭代参数优化**：基于图像质量评价指标，对几何参数进行迭代优化，最小化几何偏差带来的投影匹配误差，实现高精度校正。

### 5.4 校正效果验证示例
<details open>
<summary><b>▌ 点击展开/折叠示例图集</b></summary>
<p align="center">
  <img src="GA/GAC_outcome.png" width="450px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 0;" alt="几何伪影校正最终效果图" title="几何伪影校正最终效果图" />
  <br><i>图5-1 几何标定校正前后影像效果对比</i>
  <br><br>
  <img src="GA/coordinate_system.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="CT系统坐标系定义" title="CT系统坐标系定义" />
  <img src="GA/geo_calibration_workflow.png" width="380px" style="border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 8px 4px;" alt="几何标定校正工作流" title="几何标定校正工作流" />
  <br><i>图5-2 几何校正系统坐标系与标定工作流（左：坐标系定义，右：标定流程）</i>
</p>
</details>

---

