# 如何获取模型权重 openclip.npz

本仓库**不包含** `openclip.npz`（约 585 MB），因为它超过 GitHub 单文件 100 MB 的上传限制。请通过以下任一方式获取后，放到本仓库根目录（与 `test.py` 同级）再运行。

## 方式一：从课程发放的项目包复制（推荐）

课程提供的 `project4-学生版.zip` 内含 `openclip.npz`。解压后把该文件复制到本仓库根目录即可。

## 方式二：用 git-lfs / 网盘（若老师提供了链接）

如果课程在 GitHub Releases、网盘或 LFS 上提供了权重，下载后放到本仓库根目录。

## 校验

放好后运行：

```bash
python -B test.py --check
```

若权重文件缺失或路径不对，程序会报文件找不到的错误；若能输出 `PASS: image/text embeddings agree with teacher FP32 reference`，说明权重就位。

> 注意：不能用 P1 的仅图像权重文件替代，本项目的 `openclip.npz` 同时包含图像与文本参数。
