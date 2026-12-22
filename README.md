# Project 4：图文编码与检索（复现说明）

用**纯 NumPy** 复现 OpenCLIP ViT-B-32 的推理与目标函数，实现图文互搜：输入文字检索最匹配的图片（text-to-image），或输入图片检索最匹配的文字说明（image-to-text）。

> 代码仓库（GitHub）：`https://github.com/wuyanzhang51/project4`

---

## 1. 环境

- Python 3.9+
- 仅需 NumPy、Pillow（无需 GPU、无需联网）
- 完整权重 `openclip.npz`（图像 + 文本参数，约 585 MB）**未随本仓库提交**（超过 GitHub 100 MB 限制），获取方法见 [GET_WEIGHTS.md](GET_WEIGHTS.md)

## 2. 一键复现

在本 README 所在目录依次运行：

```bash
# 安装依赖（若尚未安装）
python -m pip install -r requirements.txt

# 完整检查：教师 FP32 参考比对 + 10 个精选案例
python -B test.py --check

# 文搜图：返回最佳图片路径
python -B test.py --text "a panda"

# 图搜文：返回最佳 caption 与 headline
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"

# 交互模式（输入 q 退出）
python -B test.py --interactive
```

可从其他目录用脚本的相对路径启动：模型与演示数据按脚本位置查找，查询图片及 `--output` 路径按当前工作目录解释。

## 3. Web 演示（图文检索网页）

除命令行外，项目附带一个本地网页版演示（仅用 Python 标准库实现，无需安装 Flask）：

```bash
# 启动网页服务（默认 http://127.0.0.1:8765；若端口不可用会自动顺延）
python -B web_app.py

# 启动后自动打开浏览器
python -B web_app.py --open

# 指定端口
python -B web_app.py --port 9000
```

页面功能（与参考演示一致）：

- **英文文字**：输入英文描述（如 `a panda`）或点击示例标签，返回最相似的图片与已有英文 caption。
- **上传图片**：拖拽或选择 PNG / JPG 图片（最大 8 MB），返回最匹配的图库 caption 与对应图片。
- 结果按余弦相似度从高到低排列，显示排名、分数、caption、来源主题与原文链接。
- 支持 `http://127.0.0.1:8765/?q=a%20panda` 直接检索某个查询，方便演示。
- 右上角“停止服务”可结束本地服务，也可在终端按 `Ctrl+C`。

说明：网页以 `demo_data/` 的 10 张图片 + 10 条 caption 作为候选库；模型与图库特征在启动时计算一次（约 6 秒），单次查询约 0.3 秒。上传图片在本地处理，查询结束后释放临时文件。

## 4. 预期结果

`python -B test.py --check` 应输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01~05 PASS   I2T-01~05 PASS
Passed 10/10 curated examples
```

- 图像、文本特征与教师 FP32 参考逐元素一致（`np.testing.assert_allclose`，rtol=5e-4，atol=5e-5）
- 对称对比损失约 `1.29e-05`，有限且非负
- 10/10 精选案例首位命中正确

**最佳结果（可复现）：**

| 方向 | 查询 | 命中 | 相似度 |
| --- | --- | --- | --- |
| 文搜图 | `a panda` | 成都大熊猫繁育研究基地照片 | 0.7133（次名 0.5523） |
| 图搜文 | 上述熊猫照片 | "A panda relaxing at the Chengdu Research Base of Giant Panda Breeding." | 0.8053（次名 0.5853） |

> 10 个精选案例仅用于代码核对，不代表完整数据集上的准确率。

## 5. 实现说明

- **图像塔（TODO-01~06）**：复用已通过 P1 检查的 `image_encoder.py`，`helpers.py` 与 P4 随附版本 SHA-256 一致，接口兼容。输入 `[B,3,224,224]` → 输出单位化 `[B,512]`。
- **文本塔（TODO-07）**：`text_encoder.py` 中 12 层因果 Transformer → post-norm → 首个 EOT（49407）位置池化 → `text_projection` 投影 → 单位化 `[B,512]`。
- **相似度（TODO-08）**：`clip.py` 中 `images @ texts.T` 得 `[N,M]` 余弦相似度矩阵。
- **对比损失（TODO-09）**：`logits` 与 `logits.T` 两个方向各做数值稳定的行 softmax 交叉熵（正样本在对角线），再取平均。

代码保留了每个空位旁的原始 Step 注释，并补充了中文说明，便于对照检查。

## 6. 文件结构

| 文件 | 说明 |
| --- | --- |
| `image_encoder.py` | 图像编码器（复用 P1 已完成版；原始填空版备份为 `image_encoder.py.学生版原始`） |
| `text_encoder.py` | 文本编码器（TODO-07 已完成） |
| `clip.py` | 相似度与对比损失（TODO-08/09 已完成） |
| `helpers.py` | 给定数值辅助代码（未改动） |
| `preprocess_image.py` / `preprocess_text.py` | 预处理（未改动） |
| `test.py` | 检查与检索入口（未改动） |
| `web_app.py` | 本地网页版图文检索服务（标准库实现） |
| `web/` | 网页前端：`index.html`、`style.css`、`app.js` |
| `openclip.npz` | 完整图像 + 文本权重（约 585 MB，未随仓库提交，见 GET_WEIGHTS.md） |
| `demo_data/` | 10 个精选案例的图片、参考特征与元数据 |
| `requirements.txt` | NumPy、Pillow |
| `data.csv` | 原始 20,000 条记录（仅保留来源，不含全部图片） |

## 7. 注意事项

- 保留整个目录结构，将 `openclip.npz`（按 [GET_WEIGHTS.md](GET_WEIGHTS.md) 获取）与六个原始模块及 `helpers.py` 置于同一目录，`demo_data/` 不可拆走。
- 不要用 P1 的仅图像权重替换 `openclip.npz`（后者同时含图像与文本参数）。
- `README.课程原始.md` 为课程发放的原始说明，供对照。
