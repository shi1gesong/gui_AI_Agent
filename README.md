# gui_AI_Agent：基于多模态大模型的桌面 GUI 智能体

用一句中文指令操作 Windows 桌面：“打开计算器，然后给张三发送消息：今晚7点开会，最后关闭计算器”。
智能体截图看屏幕（OCR / 视觉语言模型），把指令拆成目标和子任务，用鼠标键盘逐步执行，每一步检查是否真的生效，出错时按错误类型自动恢复。
参考 UI-TARS、Claude Computer Use、ScreenAgent 的“多模态感知 + 大模型规划 + 桌面控制”路线，8 周完成。

![系统架构](report/week8_assets/fig_arch.png)

## 主要结果

| 指标 | 结果 |
|---|---|
| Windows 真机 20 任务（L1/L2/L3 三档难度，各 3 次） | v2.0 **60/60 = 100%**，平均 9.1 秒；v1.0 19/20 |
| 模拟桌面 1440 次评测（6 种显示配置 × 干扰环境） | v1.0 82.5% → v2.0 **99.2%**，误报成功 12 → **0** |
| 故障注入 1980 次（22 种故障：弹窗、慢加载、丢点击、OCR 抖动、抢焦点、LLM 宕机…） | v1.0 73% → v2.0 **96%**，可恢复故障 **100%** |
| 7 种分辨率 / 缩放（1280×720 ~ 3840×2160，75% ~ 200%），真实 EasyOCR | 识别率全部 7/7，端到端 56/56 |
| 感知耗时（EasyOCR CPU） | 全屏 5.2 秒 → 前台窗口 1.5 秒 → 画面不变 0.04 秒 |
| Qwen2-VL-2B LoRA 微调（ScreenAgent） | 首动作正确率 8.5% → **44.7%**，格式合格率 100% |
| 测试用例 | 8 周累计 **2410 个**（mock / Xvfb 虚拟屏幕 / Windows 真机 / 真实 LLM / 真实 OCR / GPU） |

![关键指标](report/week8_assets/fig_evolution.png)

完整说明见 **[《深度技术报告》](report/week8_深度技术报告.md)**；使用方法见 **[使用手册](docs/使用手册.md)**。

## 快速开始

```bat
conda activate gui-agent-win
cd %USERPROFILE%\Desktop\gui_AI_Agent
pip install -r requirements_win.txt
python -m agent.cli --plan-only "打开计算器，然后给张三发送消息：好的，最后关闭计算器"   :: 只看任务拆解
python -m agent.cli --no-llm "给张三发送消息：明天开会"                              :: 真正执行（期间不要动鼠标）
python -m agent.monitor                                                            :: 另开窗口实时查看执行状态
python -m demo.run_demo --no-llm                                                   :: 自动录制带字幕的演示视频
```

连上本地 Ollama（`ollama pull qwen3:8b`）后去掉 `--no-llm`，模板不认识的说法交给大模型理解。

## 项目结构

```
gui_AI_Agent/
├── perception/   感知：mss 截图、EasyOCR/PaddleOCR、DPI 坐标换算、前台窗口识别 + 缓存 + 增量识别、控件检测
├── control/      控制：鼠标键盘（中文走剪贴板）、程序启动 / 关闭 / 切换、窗口查询
├── agent/        智能体：混合规划、任务分解、决策（规则 / LLM / VLM）、grounding、执行、效果校验、
│                 错误分类与恢复、熔断降级、实时监控、命令行、5 + 6 + 20 个评测任务
├── finetune/     Qwen2-VL LoRA 微调：数据集构建、训练、推理、评测、HTTP 动作服务
├── demo/         第8周：演示视频录制（录屏 + 字幕 + 步骤面板 + 分镜稿）
├── apps/         模拟聊天程序（发消息类任务的客观检查目标）
├── data/         ScreenAgent / Mind2Web / WebArena 数据集处理
├── docs/         使用手册
├── tests/        2410 个测试用例、模拟桌面、故障注入、分辨率评测
└── report/       各周报告、测试结果、图表脚本
```

## 各周进度

| 周次 | 核心内容 | 详情 |
|---|---|---|
| 第1周 | 技术调研 + WSL2/Windows 双环境搭建 | [report/week1_README.md](report/week1_README.md)、[环境配置文档](环境配置文档.md) |
| 第2周 | 屏幕截图、OCR 识别、鼠标键盘控制模块 | [report/week2_README.md](report/week2_README.md) |
| 第3周 | 公开数据集处理、Planning-Acting-Reflecting Agent 框架 | [report/week3_README.md](report/week3_README.md) |
| 第2-3周补充 | 523 个测试用例 + 20 个缺陷修复 | [report/week2-3_测试报告.md](report/week2-3_测试报告.md) |
| 第4周 | 端到端 GUI 智能体 v1.0：闭环、CLI、5 个基础任务 | [report/week4_README.md](report/week4_README.md)、[测试报告](report/week4_基础任务测试报告.md) |
| 第5周 | Qwen2-VL-2B LoRA 微调、提示词对比、`--act vlm` 接入闭环 | [report/week5_README.md](report/week5_README.md)、[对比报告](report/week5_微调效果对比报告.md) |
| 第6周 | 系统 v2.0：复杂任务分解、错误分类 + 自动重试、效果校验、感知加速、实时监控 | [report/week6_README.md](report/week6_README.md)、[鲁棒性测试报告](report/week6_鲁棒性测试报告.md) |
| 第7周 | 20 任务测试集、1440 次模拟评测、分辨率 / 缩放实验、与 UI-TARS / Claude Computer Use 对比 | [report/week7_README.md](report/week7_README.md)、[系统全面评估报告](report/week7_系统全面评估报告.md) |
| 第8周 | 深度技术报告、演示视频录制工具、代码注释与使用手册 | [report/week8_README.md](report/week8_README.md)、[深度技术报告](report/week8_深度技术报告.md) |

## 技术栈

- **感知**：mss、EasyOCR / PaddleOCR、OpenCV
- **控制**：pyautogui、pyperclip、pygetwindow
- **规划与决策**：LangChain、Ollama（qwen3:8b）、Qwen2-VL-2B + LoRA（PEFT、Transformers）
- **评测与可视化**：pytest、Xvfb、Matplotlib
- **演示**：OpenCV 录屏 + Pillow 字幕合成，SRT 可导入剪映 / 必剪
