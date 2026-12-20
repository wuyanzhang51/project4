# GitHub 上传清单

在 GitHub 网页 `project4` 仓库的 "Add files" 页面，按下面清单操作。

## 直接拖进去的文件 / 文件夹（根目录）

- `README.md` — 项目说明（已更新）
- `GET_WEIGHTS.md` — 权重获取说明
- `UPLOAD_CHECKLIST.md` — 本清单（可选，传上去也无妨）
- `.gitignore` — 忽略规则
- `requirements.txt`
- `CHECKS.json`
- `SOURCE-MANIFEST.json`
- 6 个 Python 模块：
  - `image_encoder.py`
  - `text_encoder.py`
  - `clip.py`
  - `helpers.py`
  - `preprocess_image.py`
  - `preprocess_text.py`
- `test.py`
- `data.csv`（22.8 MB，可传)
- `demo_data/` — **整个文件夹直接拖**（含 cases.json、reference.npz、data.csv、images/ 10 张图、restore_sources/、README.md、rebuild.py）

## 不要上传

- `openclip.npz`（584.6 MB）— 超过 GitHub 单文件 100 MB 限制，网页上传会被拒绝。权重获取方法见 `GET_WEIGHTS.md`。
- `README.课程原始.md` — 课程原始说明，可留本地，不必传。
- `image_encoder.py.学生版原始` — 填空版备份，可留本地，不必传。
- `__pycache__/` — Python 缓存，不要传。

## 两行填写内容

**第一行（Commit message / "Add files via upload" 那行）：**

```
Upload Project 4: NumPy CLIP image-text retrieval (TODO-07~09 completed)
```

**第二行（Extended description，可选）：**

```
Completed text encoder (causal Transformer + EOT pooling), similarity and symmetric contrastive loss. Image encoder reused from P1. Includes README, weight-download guide and demo data; check passes 10/10 cases.
```

> 说明：第一行是必填的提交说明，第二行可留空；填上更利于他人理解。

## 提交后

确认仓库首页能看到 `README.md` 正常渲染。若要让别人运行，需按 `GET_WEIGHTS.md` 自行获取 `openclip.npz`。
